//! Appraisal and emotion inside the factor graph, as in Sigma's appraisal work, with the
//! emotion computed from the appraisal variables by the appraisal rules of OCC as EMA
//! computationalizes them (Gratch & Marsella 2004, "A domain-independent framework for modeling
//! emotion", Table 3).
//!
//! **Appraisal variables.** Each cycle is appraised on graded measures (see
//! [`Appraisal`](crate::mind::Appraisal)): the desirability `d` in `[-1, 1]` of what happened
//! since the last cycle (goal progress plus reward), how unexpected it was (`u`, surprise), the
//! coping potential (`c`, control: confidence in the selected way forward), whether the decision
//! is stuck (`s`: an impasse left unresolved) and familiarity. They are soft evidence on the
//! internal predicates `@Desirable` (bad, neutral, good), `@Surprised`, `@InControl`, `@Stuck`
//! and `@Familiar`, each measure read as the probability that its predicate holds:
//! `P(@Surprised) = u`, `P(@InControl) = c`, `P(@Stuck) = s`, and `P(@Desirable = good) =
//! max(d, 0)`, `P(bad) = max(-d, 0)`, `P(neutral) = 1 - |d|`.
//!
//! **Intensities** ([`emotion_intensities`]). An appraised event with desirability `D` and
//! likelihood `L` elicits joy (`D > 0`) or distress (`D < 0`) once it has happened (`L = 1`),
//! hope or fear while it is only a prospect (`L < 1`), each as intense as `|D * L|`; an
//! unexpected event elicits surprise as intense as it was unexpected. A cycle appraises three
//! events:
//!
//! * what happened, which has happened: joy `max(d, 0)`, distress `max(-d, 0)`;
//! * the goal ahead: reaching it is desirable (`D = 1`), as likely as the agent's coping
//!   potential makes it while it has a way forward, so hope is `c * (1 - s)`; failing it is
//!   undesirable (`D = -1`), as likely as the agent is stuck without control, so fear is
//!   `s * (1 - c)`;
//! * the unexpected: surprise `u`.
//!
//! Neutral is felt to the degree nothing else is: `1 -` the largest other intensity. The
//! likelihood of the goal is approximated by the coping potential, since the cycle does not
//! compute the probability of reaching the goal itself; that is the one proxy in the model.
//!
//! **The emotion** felt is the most intense. In the graph, one conditional
//! `P(@Emotion | @Desirable, @Surprised, @Stuck, @InControl)` holds, for each combination of
//! the appraisal predicates' values, the emotions of greatest intensity there, sharing the
//! probability evenly when several tie (the limit of a logit choice as its precision grows).
//! No emotion outranks another by a fixed order: which one is felt depends on how strong each
//! appraisal is. The reported emotion is the most probable value of `@Emotion` by sum-product
//! over the part of the graph connected to it, and its distribution is
//! [`Appraisal::emotions`](crate::mind::Appraisal::emotions). With the measures alone as
//! evidence, that orders emotions as their intensities do (joy over surprise exactly when
//! `d > u`, hope over joy exactly when `c > d` with nothing stuck).
//!
//! **Knowledge bears on affect.** The part of the graph connected to `@Emotion` holds the
//! conditional *and* every skill over an appraisal predicate, with working memory as evidence.
//! A skill that says a threat is surprising makes the agent surprised when it sees one, even
//! when the measured surprise alone would not. The appraisal predicates stay in the graph
//! through the next cycle, and they are the only internal predicates a skill may use, so
//! behaviour can depend on affect through ordinary conditionals (a surprised agent
//! investigates, a stuck one asks for help).

use crate::graph_memory::Builder;
use crate::mind::{Appraisal, Emotion};
use crate::{Inference, PatternKind, PredicateRole, PredicateSchema, SigmaEngine};

pub const DESIRABLE: &str = "@Desirable";
pub const SURPRISED: &str = "@Surprised";
pub const IN_CONTROL: &str = "@InControl";
pub const STUCK: &str = "@Stuck";
pub const FAMILIAR: &str = "@Familiar";
pub const EMOTION: &str = "@Emotion";
pub(crate) const APPRAISAL_SKILL: &str = "@appraisal";

/// The emotions in `@Emotion`'s value order.
pub const EMOTIONS: [Emotion; 6] =
    [Emotion::Neutral, Emotion::Joy, Emotion::Distress, Emotion::Surprise, Emotion::Hope, Emotion::Fear];

/// The appraisal predicates (all `Context`), with their domain sizes.
const PREDICATES: [(&str, usize); 6] =
    [(DESIRABLE, 3), (SURPRISED, 2), (IN_CONTROL, 2), (STUCK, 2), (FAMILIAR, 2), (EMOTION, 6)];

/// The schema of an appraisal predicate, the internal predicates skills may use.
pub fn appraisal_schema(name: &str) -> Option<PredicateSchema> {
    PREDICATES.iter().find(|p| p.0 == name).map(|&(n, d)| PredicateSchema {
        name: n.into(),
        domain_size: d,
        role: PredicateRole::Context,
    })
}

/// The intensity of each emotion of [`EMOTIONS`] (in that order) that graded appraisal
/// variables elicit: desirability of what happened in `[-1, 1]`, surprise, being stuck and
/// control in `[0, 1]` (see the module docs). Values out of range are clamped, and one that
/// is not a number counts as 0.
pub fn emotion_intensities(desirability: f32, surprise: f32, stuck: f32, control: f32) -> [f32; 6] {
    let unit = |x: f32| if x.is_finite() { x.clamp(0.0, 1.0) } else { 0.0 };
    let d = if desirability.is_finite() { desirability.clamp(-1.0, 1.0) } else { 0.0 };
    let (u, s, c) = (unit(surprise), unit(stuck), unit(control));
    // What happened (likelihood 1), the goal ahead (desirable, as likely as coping makes it),
    // failing it (undesirable, as likely as being stuck without control), the unexpected.
    let (joy, distress, hope, fear) = (d.max(0.0), (-d).max(0.0), c * (1.0 - s), s * (1.0 - c));
    let elicited = joy.max(distress).max(u).max(hope).max(fear);
    [1.0 - elicited, joy, distress, u, hope, fear]
}

/// Soft evidence for `@Desirable` (bad, neutral, good) from desirability in `[-1, 1]`: the
/// probability of good is the desirability above 0, of bad the undesirability below it.
fn desirable_prior(d: f32) -> Vec<f32> {
    let d = if d.is_finite() { d.clamp(-1.0, 1.0) } else { 0.0 };
    vec![(-d).max(0.0), 1.0 - d.abs(), d.max(0.0)]
}

fn binary(p: f32) -> Vec<f32> {
    let p = if p.is_finite() { p.clamp(0.0, 1.0) } else { 0.0 };
    vec![1.0 - p, p]
}

impl SigmaEngine {
    fn appraisal_vars(&mut self) -> Option<Vec<usize>> {
        PREDICATES.iter().map(|&(n, _)| self.register_predicate(&appraisal_schema(n)?).ok()).collect()
    }

    /// Puts an appraisal into the graph as soft evidence on the appraisal predicates. Control
    /// and being stuck are set only with `stuck` (after a decision); otherwise they keep the
    /// last decision's.
    pub(crate) fn set_appraisal_priors(&mut self, a: &Appraisal, stuck: Option<bool>) {
        let Some(v) = self.appraisal_vars() else { return };
        self.appraisal_priors.insert(v[0], desirable_prior(a.desirability));
        self.appraisal_priors.insert(v[1], binary(a.surprise));
        self.appraisal_priors.insert(v[4], binary(a.familiarity));
        if let Some(stuck) = stuck {
            self.appraisal_priors.insert(v[2], binary(a.control));
            self.appraisal_priors.insert(v[3], binary(f32::from(u8::from(stuck))));
        }
    }

    /// Appraises the cycle in the graph: the measures become soft evidence on the appraisal
    /// predicates (kept for the next cycle), and the emotion is the most probable value of
    /// `@Emotion` given everything connected to it in the graph (see the module docs).
    pub(crate) fn appraise(&mut self, mut a: Appraisal, stuck: bool) -> Appraisal {
        self.set_appraisal_priors(&a, Some(stuck));
        let Some(vars) = self.appraisal_vars() else { return a };
        let emotion = vars[5];
        // The part of the graph connected to `@Emotion`: the appraisal factor and every skill
        // (or chunk) over an appraisal predicate, and whatever those reach.
        let component = self.component_mask(emotion);
        let mut factors: Vec<crate::FactorNode> =
            self.factors.iter().zip(&component).filter(|(_, &m)| m).map(|(f, _)| f.clone()).collect();
        if !factors.iter().any(|f| f.skill.skill_name == APPRAISAL_SKILL) {
            // Not in the graph yet (no cycle has rebuilt the memory factors).
            factors.extend(self.appraisal_factor().factors);
        }
        let g = SigmaEngine {
            vars: self.vars.clone(),
            index: self.index.clone(),
            factors,
            percepts: self.percepts.clone(),
            exact: self.exact.clone(),
            multi: self.multi.clone(),
            options: self.options.clone(),
            replace: self.replace.clone(),
            vector: self.vector.clone(),
            appraisal_priors: self.appraisal_priors.clone(),
            tabulate_continuous: self.tabulate_continuous,
            inference: Inference::SumProduct,
            ..SigmaEngine::default()
        };
        let belief = g.infer(|_| None).swap_remove(emotion);
        let z: f32 = belief.iter().copied().filter(|x| x.is_finite()).sum();
        if belief.len() == EMOTIONS.len() && z > 0.0 {
            for (e, &p) in a.emotions.iter_mut().zip(&belief) {
                *e = if p.is_finite() { p / z } else { 0.0 };
            }
        } else {
            // No usable belief: the intensities of the measures themselves, normalized.
            let i = emotion_intensities(a.desirability, a.surprise, f32::from(u8::from(stuck)), a.control);
            let z: f32 = i.iter().sum();
            a.emotions = i.map(|x| x / z.max(f32::MIN_POSITIVE));
        }
        let best = a.emotions.iter().copied().fold(0.0f32, f32::max);
        a.emotion = EMOTIONS[a.emotions.iter().position(|&x| x == best).unwrap_or(0)];
        a
    }

    /// The conditional from appraisals to `@Emotion`: at each combination of the appraisal
    /// predicates' values (desirability -1, 0 or 1, the others 0 or 1), the emotions of greatest
    /// [`emotion_intensities`] there, sharing the probability evenly when they tie.
    pub(crate) fn appraisal_factor(&mut self) -> Builder {
        let mut b = Builder::new(APPRAISAL_SKILL);
        let Some(v) = self.appraisal_vars() else { return b };
        let mut values = Vec::with_capacity(3 * 2 * 2 * 2 * 6);
        for d in [-1.0, 0.0, 1.0] {
            for s in [0.0, 1.0] {
                for st in [0.0, 1.0] {
                    for c in [0.0, 1.0] {
                        let i = emotion_intensities(d, s, st, c);
                        let top = i.iter().copied().fold(0.0, f32::max);
                        let felt = i.iter().filter(|&&x| x == top).count() as f32;
                        values.extend(i.iter().map(|&x| if x == top { 1.0 / felt } else { 0.0 }));
                    }
                }
            }
        }
        let kinds = vec![PatternKind::Condact; 5];
        b.add(vec![v[0], v[1], v[3], v[2], v[5]], kinds, &[3, 2, 2, 2, 6], values, Some(4));
        b
    }
}
