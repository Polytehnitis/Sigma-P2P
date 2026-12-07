//! Richer language: what people say that is not a plain sentence.
//!
//! * **Idioms** are read for what they mean ("my grandfather kicked the bucket" is "my
//!   grandfather died", "I'm feeling under the weather" is "I'm feeling sick"), with the verb
//!   kept in the tense it was said in, and owners carried over ("you're pulling my leg" is "you
//!   are joking with me"). Discourse markers that add nothing ("to be honest", "by the way",
//!   "you know,") and hedges ("I'm kind of tired") are dropped. See [`literal`].
//! * **Long sentences** are read as the plain sentences they are made of ([`parts`]): asides
//!   between commas ("Anna, my sister, …", "Anna, who lives in Rome, …"), relative clauses
//!   ("the man who lives next door bought a car"), several subjects ("Bob and Alice went …")
//!   and several verbs sharing one subject ("Mary went to Paris and visited the Louvre").
//!   What was said whole is still said back whole.
//! * **Ambiguity**: a pronoun that could stand for two people or things named in the same
//!   sentence ("Bob told Tom that he had won") is asked about rather than guessed
//!   ([`super::Conversation::ambiguous_pronoun`]). Names and family words tell "he" from "she"
//!   ([`gender`]), so "Mary told Tom that she had won" needs no question.

use super::*;

/// Idioms and what they mean. In a pattern, `~verb` is that verb in any form, `*poss` an
/// owner ("my", "Bob's") and `*one` a person ("me", "Bob"). In a meaning, `~verb` is said in
/// the form the idiom's verb was said in, `*obj` is the owner said as an object ("my" -> "me"),
/// and `*one` is the person as said. An empty meaning drops the words (discourse markers),
/// where they stand apart from the sentence (at its start or between commas).
const IDIOMS: &[(&str, &str)] = &[
    // How one feels.
    ("under the weather", "sick"),
    ("over the moon", "very happy"),
    ("on cloud nine", "very happy"),
    ("on top of the world", "very happy"),
    ("in seventh heaven", "very happy"),
    ("tickled pink", "very pleased"),
    ("down in the dumps", "sad"),
    ("in the dumps", "sad"),
    ("~feel blue", "~feel sad"),
    ("in a bad mood", "upset"),
    ("in a good mood", "happy"),
    ("out of sorts", "upset"),
    ("fed up", "annoyed"),
    ("sick and tired", "tired"),
    ("worn out", "exhausted"),
    ("dog tired", "exhausted"),
    ("dead tired", "exhausted"),
    ("on edge", "nervous"),
    ("on pins and needles", "nervous"),
    ("scared stiff", "very scared"),
    ("scared to death", "very scared"),
    ("bored to death", "very bored"),
    ("bored to tears", "very bored"),
    ("green with envy", "jealous"),
    ("hot under the collar", "angry"),
    ("at the end of *poss rope", "desperate"),
    ("full of beans", "energetic"),
    ("head over heels in love with", "in love with"),
    ("head over heels", "in love"),
    ("~be all ears", "~be listening"),
    // What something is like.
    ("a piece of cake", "easy"),
    ("piece of cake", "easy"),
    ("a walk in the park", "easy"),
    ("in hot water", "in trouble"),
    ("in the doghouse", "in trouble"),
    ("raining cats and dogs", "raining heavily"),
    ("~cost an arm and a leg", "~cost a lot of money"),
    ("~break the bank", "~cost a lot of money"),
    // What someone did.
    ("~kick the bucket", "~die"),
    ("~bite the dust", "~die"),
    ("~pass away", "~die"),
    ("~spill the beans", "~reveal the secret"),
    ("~let the cat out of the bag", "~reveal the secret"),
    ("~hit the sack", "~go to bed"),
    ("~hit the hay", "~go to bed"),
    ("~hit the road", "~leave"),
    ("~hit the books", "~study"),
    ("~call it a day", "~stop working"),
    ("~burn the midnight oil", "~work late"),
    ("~sleep like a log", "~sleep deeply"),
    ("~pull *poss leg", "~joke with *obj"),
    ("~twist *poss arm", "~persuade *obj"),
    ("~get on *poss nerves", "~annoy *obj"),
    ("~drive *one up the wall", "~annoy *one"),
    ("~drive *one crazy", "~annoy *one"),
    ("~drive *one nuts", "~annoy *one"),
    ("~give *one a hand", "~help *one"),
    ("~lend *one a hand", "~help *one"),
    ("~keep an eye on", "~watch"),
    ("~get cold feet", "~become nervous"),
    ("~see eye to eye", "~agree"),
    ("~hang out with", "~spend time with"),
    ("~hang out", "~spend time together"),
    ("~break the ice", "~start the conversation"),
    ("~beat around the bush", "~avoid the subject"),
    ("~get the hang of", "~learn"),
    ("~pick up the tab", "~pay"),
    ("~foot the bill", "~pay"),
    ("~go the extra mile", "~work extra hard"),
    ("~ring a bell", "~sound familiar"),
    ("~make ends meet", "~pay the bills"),
    ("~tie the knot", "~marry"),
    ("~pop the question", "~propose"),
    ("~take a rain check", "~postpone"),
    ("~sit on the fence", "~stay undecided"),
    ("~miss the boat", "~miss the chance"),
    ("~face the music", "~accept the consequences"),
    ("~hit the nail on the head", "~get it exactly right"),
    ("~have a blast", "~have a great time"),
    ("~have a ball", "~have a great time"),
    ("~lose *poss temper", "~become angry"),
    ("~blow off steam", "~relax"),
    ("~let off steam", "~relax"),
    ("~take it easy", "~relax"),
    ("~chill out", "~relax"),
    ("~get the ball rolling", "~start"),
    ("~call the shots", "~make the decisions"),
    ("~jump the gun", "~act too early"),
    ("~throw in the towel", "~give up"),
    ("~cry over spilt milk", "~worry about the past"),
    ("~cut corners", "~work carelessly"),
    ("~catch up with", "~meet"),
    ("~run into", "~meet"),
    ("~bump into", "~meet"),
    // When and how often.
    ("once in a blue moon", "rarely"),
    ("out of the blue", "unexpectedly"),
    ("in the nick of time", "just in time"),
    ("at the drop of a hat", "immediately"),
    ("every now and then", "sometimes"),
    ("every now and again", "sometimes"),
    ("every once in a while", "sometimes"),
    ("now and then", "sometimes"),
    ("from time to time", "sometimes"),
    ("in no time", "quickly"),
    ("around the clock", "constantly"),
    ("for ages", "for a long time"),
    // Words that only frame what is said.
    ("to be honest", ""),
    ("to tell the truth", ""),
    ("to be fair", ""),
    ("by the way", ""),
    ("at the end of the day", ""),
    ("as a matter of fact", ""),
    ("in fact", ""),
    ("in a nutshell", ""),
    ("long story short", ""),
    ("for what it is worth", ""),
    ("believe it or not", ""),
    ("if you ask me", ""),
    ("all in all", ""),
    ("frankly", ""),
    ("you know", ""),
    ("i mean", ""),
    ("you see", ""),
    ("guess what", ""),
];

/// Object forms of the owners a `*poss` slot takes.
const OBJECT_OF: &[(&str, &str)] =
    &[("my", "me"), ("your", "you"), ("his", "him"), ("her", "her"), ("its", "it"), ("our", "us"), ("their", "them")];

/// The `-ing` form of a verb (first word of a phrase): "die" -> "dying", "get" -> "getting".
fn ing_form(base: &str) -> String {
    let (first, rest) = base.split_once(' ').map_or((base, ""), |(a, b)| (a, b));
    let b = first.as_bytes();
    let vowel = |c: u8| b"aeiou".contains(&c);
    let inflected = if let Some(stem) = first.strip_suffix("ie") {
        format!("{stem}ying")
    } else if first.ends_with('e') && !first.ends_with("ee") && first != "be" {
        format!("{}ing", &first[..first.len() - 1])
    } else if b.len() >= 3
        && b.len() <= 4
        && !vowel(b[b.len() - 1])
        && !b"wxy".contains(&b[b.len() - 1])
        && vowel(b[b.len() - 2])
        && !vowel(b[b.len() - 3])
    {
        format!("{first}{}ing", &first[first.len() - 1..])
    } else {
        format!("{first}ing")
    };
    if rest.is_empty() {
        inflected
    } else {
        format!("{inflected} {rest}")
    }
}

/// The participle of a verb (first word of a phrase): "give" -> "given".
fn participle(base: &str) -> String {
    let (first, rest) = base.split_once(' ').map_or((base, ""), |(a, b)| (a, b));
    let inflected = match IRREGULAR.iter().find(|(b, _, _)| *b == first) {
        Some((_, _, pp)) => pp.to_string(),
        None => past_tense(first),
    };
    if rest.is_empty() {
        inflected
    } else {
        format!("{inflected} {rest}")
    }
}

/// `new` (a verb phrase in its base form) said in the form `form` of the verb `base` was.
fn inflect(new: &str, form: &str, base: &str) -> String {
    if form == base {
        return new.to_string();
    }
    if base == "be" {
        // "is all ears" -> "is listening".
        return match new.split_once(' ') {
            Some(("be", rest)) => format!("{form} {rest}"),
            _ => new.to_string(),
        };
    }
    if form.ends_with("ing") && !base.ends_with("ing") {
        return ing_form(new);
    }
    if IRREGULAR.iter().any(|(b, p, pp)| *b == base && *pp == form && *p != form) {
        return participle(new);
    }
    if past_or_participle(form) {
        return past_tense(new);
    }
    if form.ends_with('s') {
        return third_person(new);
    }
    new.to_string()
}

/// One idiom found at a place in the words.
struct Hit {
    end: usize,
    verb: Option<(String, String)>,
    slot: Vec<Tok>,
}

fn match_at(t: &[Tok], i: usize, pattern: &[&str]) -> Option<Hit> {
    let mut k = i;
    let mut hit = Hit { end: i, verb: None, slot: Vec::new() };
    for p in pattern {
        let x = t.get(k)?;
        let w = x.low.as_str();
        if let Some(v) = p.strip_prefix('~') {
            if w != v && verb_base(w).as_deref() != Some(v) {
                return None;
            }
            hit.verb = Some((w.to_string(), v.to_string()));
            k += 1;
        } else if *p == "*poss" {
            if possessive(w).is_some() {
                hit.slot = vec![x.clone()];
                k += 1;
            } else if x.cap && t.get(k + 1).is_some_and(|n| n.low == "'s") {
                hit.slot = t[k..k + 2].to_vec();
                k += 2;
            } else {
                return None;
            }
        } else if *p == "*one" {
            if is(&["me", "you", "him", "her", "us", "them", "it"], w) || (x.cap && !closed(w)) {
                hit.slot = vec![x.clone()];
                k += 1;
            } else {
                return None;
            }
        } else if w == *p {
            k += 1;
        } else {
            return None;
        }
    }
    hit.end = k;
    Some(hit)
}

/// The words a meaning is said in, for one hit.
fn meaning_words(meaning: &str, hit: &Hit) -> Vec<Tok> {
    let mut out: Vec<Tok> = Vec::new();
    for m in meaning.split_whitespace() {
        if let Some(v) = m.strip_prefix('~') {
            let said = match &hit.verb {
                Some((form, base)) => inflect(v, form, base),
                None => v.to_string(),
            };
            out.extend(said.split_whitespace().map(Tok::new));
        } else if m == "*obj" {
            match hit.slot.as_slice() {
                [one] => {
                    let o = OBJECT_OF.iter().find(|(p, _)| *p == one.low).map_or(one.text.as_str(), |(_, o)| *o);
                    out.push(Tok::new(o));
                }
                [name, ..] => out.push(name.clone()),
                [] => {}
            }
        } else if m == "*one" || m == "*poss" {
            out.extend(hit.slot.iter().cloned());
        } else {
            out.push(Tok::new(m));
        }
    }
    out
}

/// The utterance with its idioms said in plain words, and its discourse markers and hedges
/// dropped. `None` when there were none.
pub(super) fn literal(text: &str) -> Option<String> {
    let trimmed = text.trim();
    let end: String = trimmed.chars().rev().take_while(|c| matches!(c, '?' | '.' | '!')).collect();
    let t = tokenize(trimmed.trim_end_matches(['?', '.', '!']));
    if t.is_empty() {
        return None;
    }
    let mut idioms: Vec<(Vec<&str>, &str)> = IDIOMS.iter().map(|(p, m)| (p.split(' ').collect(), *m)).collect();
    idioms.sort_by_key(|(p, _)| std::cmp::Reverse(p.len()));
    let mut out: Vec<Tok> = Vec::new();
    let mut changed = false;
    let mut i = 0;
    'words: while i < t.len() {
        for (pattern, meaning) in &idioms {
            let Some(hit) = match_at(&t, i, pattern) else { continue };
            if meaning.is_empty() {
                // A marker only where it stands apart: "To be honest, …", "…, you know, …".
                let before = out.last().is_none_or(|x| x.text == ",");
                let after = t.get(hit.end).is_none_or(|x| x.text == ",");
                if !before || !after || hit.end == t.len() && out.is_empty() {
                    continue;
                }
                i = hit.end;
                if t.get(i).is_some_and(|x| x.text == ",") {
                    i += 1;
                }
                changed = true;
                continue 'words;
            }
            out.extend(meaning_words(meaning, &hit));
            i = hit.end;
            changed = true;
            continue 'words;
        }
        // "I'm kind of tired": a hedge, not a kind.
        let w = t[i].low.as_str();
        if (w == "kind" || w == "sort")
            && t.get(i + 1).is_some_and(|x| x.low == "of")
            && !out.last().is_some_and(|x| is(DETS, &x.low) || possessive(&x.low).is_some() || x.low == "what")
            && t.get(i + 2)
                .is_some_and(|x| wordnet().lemma(&x.low, Pos::Adjective).is_some() || can_be_verb(&x.low) && !x.cap)
        {
            i += 2;
            changed = true;
            continue;
        }
        out.push(t[i].clone());
        i += 1;
    }
    if !changed {
        return None;
    }
    while out.first().is_some_and(|x| x.text == ",") {
        out.remove(0);
    }
    while out.last().is_some_and(|x| x.text == ",") {
        out.pop();
    }
    if out.is_empty() {
        return None;
    }
    let mut s = join(&out);
    if t[0].cap {
        s = capitalize(&s);
    }
    Some(s + &end)
}

// ---------------------------------------------------------------------------------------
// He or she

const FEMALE: &[&str] = &[
    "mary",
    "anna",
    "ann",
    "anne",
    "alice",
    "carol",
    "sarah",
    "sara",
    "emma",
    "olivia",
    "sophia",
    "sofia",
    "maria",
    "elena",
    "helen",
    "kate",
    "laura",
    "lisa",
    "julia",
    "jane",
    "linda",
    "susan",
    "karen",
    "nancy",
    "emily",
    "jessica",
    "amy",
    "rachel",
    "rebecca",
    "hannah",
    "grace",
    "chloe",
    "zoe",
    "lucy",
    "sophie",
    "eva",
    "eve",
    "eleni",
    "katerina",
    "georgia",
    "dimitra",
    "ioanna",
    "christina",
    "nicole",
    "natalie",
    "alexandra",
    "victoria",
    "diana",
    "monica",
    "rose",
    "ella",
    "mia",
    "ava",
    "lily",
    "isabella",
    "charlotte",
    "amelia",
    "jennifer",
    "patricia",
    "barbara",
    "elizabeth",
    "margaret",
    "joanna",
    "irene",
    "fiona",
    "clara",
    "nora",
    "martha",
    "beth",
    "jenny",
    "megan",
    "lauren",
    "samantha",
    "stephanie",
    "michelle",
    "angela",
    "melissa",
    "heather",
    "amanda",
    "tina",
    "paula",
    "wendy",
    "daphne",
    "penelope",
    "athena",
    "marie",
    "claire",
    "lena",
    "ingrid",
    "olga",
    "natasha",
    "priya",
    "fatima",
    "aisha",
    "mei",
    "ana",
    "carmen",
    "lucia",
    "giulia",
    "francesca",
    "chiara",
];
const MALE: &[&str] = &[
    "bob",
    "tom",
    "john",
    "james",
    "michael",
    "david",
    "peter",
    "paul",
    "mark",
    "george",
    "nick",
    "nikos",
    "giorgos",
    "kostas",
    "yannis",
    "dimitris",
    "stylianos",
    "stelios",
    "andrew",
    "steve",
    "steven",
    "richard",
    "robert",
    "william",
    "bill",
    "joseph",
    "joe",
    "charles",
    "thomas",
    "daniel",
    "matthew",
    "anthony",
    "donald",
    "kevin",
    "brian",
    "edward",
    "jason",
    "jeff",
    "ryan",
    "gary",
    "eric",
    "frank",
    "jack",
    "harry",
    "henry",
    "oliver",
    "noah",
    "liam",
    "ethan",
    "lucas",
    "leo",
    "ben",
    "adam",
    "luke",
    "simon",
    "fred",
    "tim",
    "ted",
    "carl",
    "hans",
    "ivan",
    "carlos",
    "juan",
    "pedro",
    "luis",
    "marco",
    "mario",
    "pablo",
    "ahmed",
    "omar",
    "mohammed",
    "hugo",
    "felix",
    "oscar",
    "victor",
    "patrick",
    "sean",
    "kyle",
    "scott",
    "greg",
    "larry",
    "jerry",
    "dennis",
    "walter",
    "arthur",
    "albert",
    "roger",
    "bruce",
    "philip",
    "martin",
    "alan",
    "ian",
    "colin",
    "kurt",
    "giovanni",
    "luca",
    "pierre",
    "karl",
    "lars",
    "sven",
    "dmitri",
    "sergei",
    "raj",
    "hiroshi",
    "kenji",
];
const FEMALE_WORDS: &[&str] = &[
    "sister",
    "mother",
    "mom",
    "mum",
    "wife",
    "daughter",
    "aunt",
    "niece",
    "girlfriend",
    "grandmother",
    "grandma",
    "granddaughter",
    "girl",
    "woman",
    "lady",
    "queen",
    "princess",
    "bride",
    "waitress",
    "actress",
    "stepmother",
];
const MALE_WORDS: &[&str] = &[
    "brother",
    "father",
    "dad",
    "husband",
    "son",
    "uncle",
    "nephew",
    "boyfriend",
    "grandfather",
    "grandpa",
    "grandson",
    "boy",
    "man",
    "guy",
    "king",
    "prince",
    "groom",
    "waiter",
    "stepfather",
    "gentleman",
];

/// How Sigma knows whether a person is "he" or "she".
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Known {
    /// Said: a word that means it ("my sister", "the waiter"), or the user saying which person
    /// they meant by "he" or "she".
    Said,
    /// Guessed: from a first name ("Mary"), or from a pronoun Sigma resolved itself. Names are
    /// shared across genders and a resolution can be wrong, so a guess never decides who a
    /// pronoun stands for on its own: where it would, Sigma asks.
    Guessed,
}

/// "he" or "she" for a person, and how sure that is: a family word for the person ("my
/// sister", or "my sister Anna", where the name is the head) is said; a first name is a guess.
/// What someone owns says nothing about them ("my mother's doctor" is not "she").
pub(super) fn gender(head: &str, mods: &[String], named: bool) -> Option<(&'static str, Known)> {
    if is(FEMALE_WORDS, head) {
        return Some(("she", Known::Said));
    }
    if is(MALE_WORDS, head) {
        return Some(("he", Known::Said));
    }
    if !named {
        return None;
    }
    // "my sister Anna": the word before the name says who she is.
    if mods.iter().any(|m| is(FEMALE_WORDS, m)) {
        return Some(("she", Known::Said));
    }
    if mods.iter().any(|m| is(MALE_WORDS, m)) {
        return Some(("he", Known::Said));
    }
    let first = head.split(' ').next().unwrap_or(head);
    if is(FEMALE, first) {
        return Some(("she", Known::Guessed));
    }
    if is(MALE, first) {
        return Some(("he", Known::Guessed));
    }
    None
}

/// The gender a pronoun says its person is.
pub(super) fn pronoun_gender(pronoun: &str) -> Option<&'static str> {
    match pronoun {
        "he" | "him" | "his" | "himself" => Some("he"),
        "she" | "her" | "hers" | "herself" => Some("she"),
        _ => None,
    }
}

// ---------------------------------------------------------------------------------------
// Long sentences

/// One plain sentence a longer one is made of.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Part {
    /// The plain sentence, read and told.
    pub text: String,
    /// How a clause of it is said back, where the whole said it better: (start of the plain
    /// clause, start of what was said) - "Bob went" for "Bob and Alice went".
    pub swaps: Vec<(String, String)>,
    /// Said back as the sentence it came from ("the man who lives next door bought a car"
    /// for "the man bought a car").
    pub shown: Option<String>,
    /// People named together as one subject ("Bob and Alice"): what "they" stands for.
    pub group: Option<String>,
}

impl Part {
    fn of(t: &[Tok]) -> Self {
        Part { text: join(t), swaps: Vec::new(), shown: None, group: None }
    }
}

/// Sentences whose shape is a rule's or a routine's: the told reader's and the app's, never
/// taken apart.
fn rule_shaped(t: &[Tok]) -> bool {
    t.first().is_some_and(|x| {
        is(
            &[
                "if",
                "when",
                "whenever",
                "every",
                "all",
                "each",
                "any",
                "no",
                "whoever",
                "anyone",
                "everyone",
                "everybody",
                "nobody",
                "unless",
                "once",
            ],
            &x.low,
        )
    }) || t.windows(2).any(|w| w[0].text == "," && w[1].low == "then")
}

fn is_aux(w: &str) -> bool {
    is(BE, w) || is(HAVE, w) || is(DO, w) || is(MODALS, w)
}

/// Where a noun phrase ending at `end` starts: the longest one that ends exactly there.
fn antecedent(t: &[Tok], end: usize) -> Option<usize> {
    let r = Reader { t };
    for k in end.saturating_sub(8)..end {
        let boundary = k == 0 || {
            let p = t[k - 1].low.as_str();
            p == "," || closed(p) || can_be_verb(p) && !t[k - 1].cap
        };
        if !boundary || !r.np_start(k) {
            continue;
        }
        let subject = k == 0 || t[k - 1].text == ",";
        if let Some((p, e)) = r.np(k, subject) {
            if e == end && !p.pronoun && !p.head.starts_with('@') {
                return Some(k);
            }
        }
    }
    None
}

/// "a man" -> "the man": how a relative clause refers back to what it is about.
fn definite_toks(t: &[Tok]) -> Vec<Tok> {
    let mut out = t.to_vec();
    if out.first().is_some_and(|x| is(&["a", "an", "some"], &x.low)) {
        out[0] = Tok::new(if out[0].cap { "The" } else { "the" });
    }
    out
}

/// The plain sentence a relative clause says about `ante`: "who lives in Rome" -> "Anna lives
/// in Rome"; "that I bought" -> "I bought the car".
fn relative(ante: &[Tok], rest: &[Tok]) -> Option<Vec<Tok>> {
    let first = rest.first()?;
    let ante = definite_toks(ante);
    let r = Reader { t: rest };
    let verb_first = is_aux(&first.low)
        || is(NEG, &first.low)
        || can_be_verb(&first.low) && !first.cap && {
            // "who lives …" (a verb), not "that the boss …" (a subject).
            r.np(0, true).is_none_or(|(_, e)| e == 0 || marked_verb(&first.low))
        };
    if verb_first {
        let mut out = ante;
        out.extend_from_slice(rest);
        return Some(out);
    }
    if !clause_ahead(rest) {
        return None;
    }
    // "(that) I bought last year": the thing goes after the verb.
    let (_, mut v) = r.np(0, true)?;
    while v < rest.len() && (is_aux(&rest[v].low) || is(NEG, &rest[v].low) || is(FILLER, &rest[v].low)) {
        v += 1;
    }
    if v >= rest.len() || !can_be_verb(&rest[v].low) {
        return None;
    }
    let mut out: Vec<Tok> = rest[..=v].to_vec();
    out.extend(ante);
    out.extend_from_slice(&rest[v + 1..]);
    Some(out)
}

/// An aside between commas, taken out: `(the sentence without it, what it says)`.
fn split_aside(t: &[Tok]) -> Option<(Vec<Tok>, Vec<Tok>)> {
    for c1 in 1..t.len() {
        if t[c1].text != "," {
            continue;
        }
        let c2 = t[c1 + 1..].iter().position(|x| x.text == ",").map_or(t.len(), |p| c1 + 1 + p);
        let seg = &t[c1 + 1..c2];
        if seg.is_empty() {
            continue;
        }
        let Some(start) = antecedent(t, c1) else { continue };
        let ante = &t[start..c1];
        let after: &[Tok] = if c2 < t.len() { &t[c2 + 1..] } else { &[] };
        let mut main: Vec<Tok> = t[..c1].to_vec();
        main.extend_from_slice(after);
        // "(the one who lives in Oslo)": a relative clause after a word for the same thing.
        let one = seg.len() > 3
            && is(&["the", "a"], &seg[0].low)
            && is(&["one", "person", "guy", "man", "woman"], &seg[1].low)
            && is(&["who", "that", "which"], &seg[2].low);
        let aside = match seg[0].low.as_str() {
            _ if one => relative(ante, &seg[3..]),
            "who" | "which" => relative(ante, &seg[1..]),
            "whose" if seg.len() > 1 => {
                let mut out = ante.to_vec();
                out.push(Tok::new("'s"));
                out.extend_from_slice(&seg[1..]);
                Some(out)
            }
            "where" if seg.len() > 1 => {
                let mut out = seg[1..].to_vec();
                out.push(Tok::new("in"));
                out.extend(definite_toks(ante));
                Some(out)
            }
            _ => apposition(t, start, c1, seg, after),
        };
        let Some(aside) = aside else { continue };
        if !clause_ahead(&main) || read_statement(&join(&aside)).is_empty() {
            continue;
        }
        return Some((main, aside));
    }
    None
}

/// "Anna, my sister, lives in Rome": "Anna is my sister".
fn apposition(t: &[Tok], start: usize, c1: usize, seg: &[Tok], after: &[Tok]) -> Option<Vec<Tok>> {
    let r = Reader { t: seg };
    let (p, e) = r.np(0, false)?;
    if e != seg.len() || p.pronoun || p.adjective {
        return None;
    }
    let ante = &t[start..c1];
    let named = ante.iter().any(|x| x.cap) && !closed(&ante[0].low) || possessive(&ante[0].low).is_some();
    let described = is(DETS, &seg[0].low) || possessive(&seg[0].low).is_some();
    if !named || !described {
        return None;
    }
    // Mid-sentence, the sentence goes on with its verb; else the aside ends it.
    let goes_on = after.first().is_some_and(|x| is_aux(&x.low) || is(NEG, &x.low) || can_be_verb(&x.low) && !x.cap);
    if !after.is_empty() && !goes_on {
        return None;
    }
    // At the end, the aside is about the last thing named: not after a list.
    if after.is_empty() && t[..start].iter().any(|x| x.text == ",") {
        return None;
    }
    let (ap, _) = Reader { t: ante }.np(0, true)?;
    let mut out = ante.to_vec();
    out.push(Tok::new(if ap.plural { "are" } else { "is" }));
    out.extend_from_slice(seg);
    Some(out)
}

/// The main verb after a relative clause that starts at `s`: "the man who lives next door
/// [bought] a car".
fn main_verb_after(t: &[Tok], s: usize) -> Option<usize> {
    let r = Reader { t };
    let mut v = s;
    // An object relative's own subject: "the book that I read [was] boring".
    if !is_aux(r.low(v)) && !can_be_verb(r.low(v)) || r.np_start_strict(v) {
        v = r.np(v, true)?.1;
    }
    while v < t.len() && (is_aux(&t[v].low) || is(NEG, &t[v].low)) {
        v += 1;
    }
    if v < t.len() && can_be_verb(&t[v].low) {
        v += 1;
    }
    (v..t.len()).find(|&j| {
        let w = t[j].low.as_str();
        let prev = t[j - 1].low.as_str();
        (is_aux(w) || marked_verb(w) && !t[j].cap)
            && !is(DETS, prev)
            && possessive(prev).is_none()
            && !is(PREPS, prev)
            && t[j - 1].text != ","
    })
}

/// A relative clause without commas, taken out: `(the sentence without it, what it says)`.
fn split_relative(t: &[Tok]) -> Option<(Vec<Tok>, Vec<Tok>)> {
    for r in 1..t.len() {
        let w = t[r].low.as_str();
        if !is(&["who", "which", "that"], w) {
            continue;
        }
        let prev = &t[r - 1];
        if closed(&prev.low) || !(prev.cap || wordnet().lemma(&prev.low, Pos::Noun).is_some() || !known(&prev.low)) {
            continue;
        }
        let next = r + 1;
        if next >= t.len() {
            continue;
        }
        let Some(start) = antecedent(t, r) else { continue };
        let fronted = t[..start].iter().all(|x| is(FILLER, &x.low) || x.text == ",");
        // "that" also says what a thought is ("I told Bob that he won"): after the subject,
        // or with a verb right after it, it is a relative pronoun.
        if w == "that" && !fronted && !(is_aux(&t[next].low) || marked_verb(&t[next].low) && !t[next].cap) {
            continue;
        }
        let end = if fronted {
            match main_verb_after(t, next) {
                Some(j) => j,
                None => continue,
            }
        } else {
            t[next..].iter().position(|x| x.text == ",").map_or(t.len(), |p| next + p)
        };
        let Some(rel) = relative(&t[start..r], &t[next..end]) else { continue };
        let mut main: Vec<Tok> = t[..r].to_vec();
        main.extend_from_slice(&t[end..]);
        if !clause_ahead(&main) || read_statement(&join(&rel)).is_empty() {
            continue;
        }
        return Some((main, rel));
    }
    None
}

/// Whether `w` is a verb in the same form as `form`, for verbs sharing a subject ("went …
/// and visited …").
fn same_form(form: &str, w: &str, aux: bool) -> bool {
    let Some(base) = verb_base(w) else { return false };
    if closed(w) || is(BE, w) {
        return false;
    }
    let form_base = verb_base(form).unwrap_or_default();
    if aux {
        return base == w || w.ends_with("ing") && form.ends_with("ing");
    }
    if form != form_base && past_or_participle(form) {
        return base != w && past_or_participle(w);
    }
    if form != form_base && form.ends_with('s') {
        return base != w && w.ends_with('s');
    }
    base == w && wordnet().lemma(w, Pos::Noun).is_none_or(|_| wordnet().has(w, Pos::Verb))
}

/// Two verbs sharing one subject: "Mary went to Paris and visited the Louvre" -> ("Mary went
/// to Paris", "Mary visited the Louvre").
fn split_verbs(t: &[Tok]) -> Option<(Vec<Tok>, Vec<Tok>)> {
    let r = Reader { t };
    let mut s = 0;
    while s < t.len() && (is(FILLER, &t[s].low) || t[s].text == ",") {
        s += 1;
    }
    let (_, e) = r.np(s, true)?;
    let mut j = e;
    while j < t.len() && (is_aux(&t[j].low) || is(NEG, &t[j].low) || is(FILLER, &t[j].low)) {
        j += 1;
    }
    let form = t.get(j)?.low.clone();
    if !can_be_verb(&form) || t[j].cap {
        return None;
    }
    let aux = t[e..j].iter().any(|x| is_aux(&x.low));
    for k in j + 1..t.len() {
        let w = t[k].low.as_str();
        if !is(&["and", "but", ","], w) {
            continue;
        }
        let mut m = k + 1;
        while m < t.len() && (is(&["and", "then", "also", "later", "afterwards"], &t[m].low) || t[m].text == ",") {
            m += 1;
        }
        if m >= t.len() || clause_ahead(&t[m..]) || !same_form(&form, &t[m].low, aux) || t[m].cap {
            continue;
        }
        // "I eat bread, butter and jam": a list of things, not of doings.
        if w == "," && !is(&["and", "then"], &t[k + 1].low) && !marked_verb(&t[m].low) {
            continue;
        }
        let mut second: Vec<Tok> = t[s..e].to_vec();
        second.extend(t[e..j].iter().filter(|x| is_aux(&x.low) || is(NEG, &x.low)).cloned());
        second.extend_from_slice(&t[m..]);
        return Some((t[..k].to_vec(), second));
    }
    None
}

/// The verb `w` agreeing with a subject of one: "are" -> "is", "live" -> "lives".
fn agree(w: &Tok, user: bool) -> Tok {
    let low = w.low.as_str();
    let said = if user {
        match low {
            "are" => "am".to_string(),
            "were" => "was".to_string(),
            _ => return w.clone(),
        }
    } else {
        match low {
            "are" => "is".to_string(),
            "were" => "was".to_string(),
            "have" => "has".to_string(),
            "do" => "does".to_string(),
            _ if !is_aux(low) && verb_base(low).as_deref() == Some(low) => third_person(low),
            _ => return w.clone(),
        }
    };
    Tok::new(&said)
}

/// People named together as one subject: "Bob and Alice went …" -> one sentence each.
fn split_subjects(t: &[Tok]) -> Option<Vec<Part>> {
    let r = Reader { t };
    let mut i = 0;
    while i < t.len() && (is(FILLER, &t[i].low) || t[i].text == ",") {
        i += 1;
    }
    let lead = i;
    let mut subjects: Vec<(usize, usize, Phrase)> = Vec::new();
    let mut joined = false;
    loop {
        let (p, e) = r.np(i, true)?;
        if p.pronoun && p.head != "@user" {
            return None;
        }
        subjects.push((i, e, p));
        match (r.low(e), r.low(e + 1)) {
            (",", "and") => {
                joined = true;
                i = e + 2;
            }
            (",", _) => i = e + 1,
            ("and", _) => {
                joined = true;
                i = e + 1;
            }
            _ => break,
        }
        if subjects.len() > 6 {
            return None;
        }
    }
    let verb = subjects.last()?.1;
    if subjects.len() < 2 || !joined || !clause_ahead(&t[subjects.last()?.0..]) {
        return None;
    }
    let group_toks = &t[lead..verb];
    let group = join(group_toks);
    let rest = &t[verb..];
    let mut parts = Vec::new();
    for (s, e, p) in &subjects {
        let user = p.head == "@user";
        let subject = &t[*s..*e];
        let mut words: Vec<Tok> = subject.to_vec();
        let mut swaps = Vec::new();
        let first = agree(&rest[0], user);
        swaps.push((join(&[subject, std::slice::from_ref(&first)].concat()), join(&[group_toks, &rest[..1]].concat())));
        words.push(first);
        // "… and then they had dinner": they are the same people.
        let mut k = 1;
        while k < rest.len() {
            let x = &rest[k];
            let after_link =
                link_of(&rest[k - 1].low).is_some() || is(FILLER, &rest[k - 1].low) || rest[k - 1].text == ",";
            if after_link && is(&["they", "their"], &x.low) {
                if x.low == "their" {
                    words.extend_from_slice(subject);
                    words.push(Tok::new("'s"));
                } else if let Some(v) = rest.get(k + 1) {
                    let v2 = agree(v, user);
                    swaps.push((
                        join(&[subject, std::slice::from_ref(&v2)].concat()),
                        join(&[group_toks, std::slice::from_ref(v)].concat()),
                    ));
                    words.extend_from_slice(subject);
                    words.push(v2);
                    k += 2;
                    continue;
                } else {
                    words.extend_from_slice(subject);
                }
                k += 1;
                continue;
            }
            words.push(x.clone());
            k += 1;
        }
        let mut part = Part::of(&words);
        part.swaps = swaps;
        part.group = Some(group.clone());
        parts.push(part);
    }
    Some(parts)
}

/// The plain sentences a statement is made of. One part, the statement as said, when it is
/// plain already, or shaped like a rule.
pub(super) fn parts(text: &str) -> Vec<Part> {
    let whole = || vec![Part { text: text.trim().to_string(), swaps: Vec::new(), shown: None, group: None }];
    let body = text.trim().trim_end_matches(['.', '!']);
    if body.ends_with('?') {
        return whole();
    }
    let t = tokenize(body);
    if t.len() < 4 || rule_shaped(&t) {
        return whole();
    }
    // Asides between commas, then relative clauses, then verbs sharing a subject; each a
    // sentence of its own.
    let mut pieces: Vec<(Vec<Tok>, Option<String>)> = vec![(t.clone(), None)];
    let mut changed = false;
    for step in 0..3 {
        let mut next = Vec::new();
        for (piece, shown) in pieces {
            let mut piece = piece;
            let mut shown = shown;
            let mut out = Vec::new();
            for _ in 0..6 {
                let split = match step {
                    0 => split_aside(&piece),
                    1 => split_relative(&piece).map(|(m, r)| {
                        shown.get_or_insert_with(|| join(&piece));
                        (m, r)
                    }),
                    _ => split_verbs(&piece),
                };
                let Some((main, aside)) = split else { break };
                changed = true;
                if step == 2 {
                    // The first verb's sentence, then on with the rest.
                    out.push((main, shown.take()));
                    piece = aside;
                } else {
                    out.push((aside, None));
                    piece = main;
                }
            }
            if step == 2 {
                out.push((piece, shown));
            } else {
                out.insert(0, (piece, shown));
            }
            next.extend(out);
        }
        pieces = next;
    }
    let mut out: Vec<Part> = Vec::new();
    for (piece, shown) in pieces {
        match split_subjects(&piece) {
            Some(ps) => {
                changed = true;
                out.extend(ps.into_iter().map(|mut p| {
                    if p.shown.is_none() {
                        p.shown = shown.clone();
                    }
                    p
                }));
            }
            None => {
                let mut p = Part::of(&piece);
                p.shown = shown;
                out.push(p);
            }
        }
    }
    if !changed || out.iter().any(|p| read_statement(&p.text).is_empty()) {
        return whole();
    }
    out
}

/// A statement's clauses, read from the plain sentences it is made of (see [`parts`]).
pub fn read_rich(text: &str) -> Vec<Clause> {
    let ps = parts(text);
    if let [p] = ps.as_slice() {
        return read_statement(&p.text);
    }
    let mut out = Vec::new();
    for p in &ps {
        let mut cs = read_statement(&p.text);
        for c in cs.iter_mut() {
            if let Some((from, to)) = p.swaps.iter().find(|(from, _)| c.text.contains(from.as_str())) {
                c.text = c.text.replacen(from.as_str(), to, 1);
            }
        }
        if let (Some(shown), Some(c)) = (&p.shown, cs.first_mut()) {
            c.text = shown.clone();
        }
        out.extend(cs);
    }
    out
}

// ---------------------------------------------------------------------------------------
// Who "he" is

/// A pronoun Sigma could not settle: the sentence, where the pronoun is in its words, and
/// what it could stand for.
#[derive(Clone, Debug, PartialEq)]
pub struct Ambiguity {
    pub pronoun: String,
    pub at: usize,
    pub options: Vec<String>,
    pub heads: Vec<String>,
}

const PRONOUN_FORMS: &[&str] = &["he", "him", "his", "she", "her", "it", "its", "they", "them", "their"];
/// Words that start a clause of their own inside a sentence.
const CLAUSE_START: &[&str] = &[
    "that", "because", "and", "but", "so", "when", "while", "although", "though", "if", "since", "after", "before",
    "until", ",", "whereas", "as",
];
/// Clauses that give a reason: what the pronoun stands for is a matter of what is likely, not
/// of grammar ("the trophy didn't fit in the suitcase because it was too small").
const REASON: &[&str] = &["because", "so", "although", "though", "since", "as"];

/// Whether a pronoun can stand for what was named. Only a gender that was said rules a
/// person out; a guessed one does not (see [`Known`]).
fn fits(pronoun: &str, m: &Mention) -> bool {
    match pronoun_gender(pronoun) {
        Some(g) => m.person && !m.plural && !matches!(m.gender, Some((x, Known::Said)) if x != g),
        None if is(&["it", "its", "itself"], pronoun) => !m.person && !m.plural,
        None => m.plural,
    }
}

/// Whether a guess says a person is not who a pronoun stands for ("Mary" for "he").
fn guessed_otherwise(pronoun: &str, m: &Mention) -> bool {
    pronoun_gender(pronoun).is_some_and(|g| matches!(m.gender, Some((x, Known::Guessed)) if x != g))
}

/// "It is raining", "it's late": an "it" that stands for nothing.
pub(super) fn expletive(t: &[Tok], k: usize) -> bool {
    let next = t.get(k + 1).map_or("", |n| n.low.as_str());
    t[k].low == "it"
        && (is(BE, next) || next == "seems" || next == "looks")
        && t.get(k + 2).is_some_and(|n| {
            let n = n.low.as_str();
            n.ends_with("ing") && !is(DETS, n)
                || is(
                    &[
                        "late",
                        "early",
                        "cold",
                        "hot",
                        "warm",
                        "sunny",
                        "dark",
                        "time",
                        "true",
                        "possible",
                        "likely",
                        "fine",
                        "ok",
                        "okay",
                        "nice",
                        "important",
                        "hard",
                        "easy",
                    ],
                    n,
                )
        })
}

impl Conversation {
    /// A pronoun in a statement that two things named before it in the same sentence fit
    /// equally well: "Bob told Tom that he had won" (Bob or Tom?). Grammar settles the rest:
    /// a subject is preferred to an object, and both to what comes after a preposition; "him"
    /// is never its own clause's subject. In a clause that gives a reason, likelihood rather than
    /// grammar decides, so any two that fit are asked about.
    pub fn ambiguous_pronoun(&self, text: &str) -> Option<Ambiguity> {
        let t = tokenize(text.trim().trim_end_matches(['.', '!']));
        if t.len() < 4 || rule_shaped(&t) {
            return None;
        }
        let r = Reader { t: &t };
        // (what it is, rank: 0 subject, 1 object, 2 after a preposition, where it starts)
        let mut named: Vec<(Mention, u8, usize)> = Vec::new();
        let mut clause_start = 0;
        let mut after_verb = false;
        let mut after_prep = false;
        let mut i = 0;
        while i < t.len() {
            let w = t[i].low.as_str();
            if is(PRONOUN_FORMS, w) && i > 0 && !expletive(&t, i) {
                let owner = w == "her" && r.np_continues(i + 1) || is(&["his", "its", "their"], w);
                let object = !owner && (is(&["him", "them", "her"], w) || w == "it" && after_verb);
                let mut fit: Vec<(Mention, u8, usize)> = Vec::new();
                for n in &named {
                    // "Tom said Bob saw him": not Bob.
                    let own_subject = object && n.1 == 0 && n.2 >= clause_start;
                    let n = (self.with_known_gender(&n.0), n.1, n.2);
                    if fits(w, &n.0) && !own_subject && !fit.iter().any(|f| f.0.head == n.0.head) {
                        fit.push(n);
                    }
                }
                // Grammar's order; a guess only puts the one it favors first in the question.
                fit.sort_by_key(|n| (n.1, guessed_otherwise(w, &n.0)));
                let reason = clause_start > 0 && is(REASON, &t[clause_start - 1].low);
                // Where a guessed gender is what would tell them apart ("Mary told Tom that
                // she had won"), the guess does not decide: ask.
                let guess_decides = fit.len() >= 2 && fit.iter().any(|n| guessed_otherwise(w, &n.0));
                if fit.len() >= 2 && (fit[1].1 <= 1 || reason || guess_decides) {
                    let fit: Vec<_> = fit.into_iter().take(3).collect();
                    return Some(Ambiguity {
                        pronoun: t[i].text.to_lowercase(),
                        at: i,
                        options: fit.iter().map(|n| n.0.text.clone()).collect(),
                        heads: fit.iter().map(|n| n.0.head.clone()).collect(),
                    });
                }
                after_verb = false;
                after_prep = false;
                i += 1;
                continue;
            }
            if is(CLAUSE_START, w) && !(w == "that" && r.np_continues(i + 1)) {
                clause_start = i + 1;
                after_verb = false;
                after_prep = false;
                i += 1;
                continue;
            }
            if is(PREPS, w) {
                after_prep = true;
                i += 1;
                continue;
            }
            let lead = t[clause_start..i].iter().all(|x| is(FILLER, &x.low));
            // "did not fit": the verb, not a thing.
            let verb_here = i > 0 && (is_aux(&t[i - 1].low) || is(NEG, &t[i - 1].low)) && can_be_verb(w) && !t[i].cap;
            if r.np_start(i) && !is(FILLER, w) && !verb_here {
                if let Some((p, e)) = r.np(i, lead) {
                    if e > i {
                        let rank = if after_prep {
                            2
                        } else if lead {
                            0
                        } else if after_verb {
                            1
                        } else {
                            2
                        };
                        if !is(TIME_NOUNS, &p.head) {
                            if let Some(m) = self.mention_of(&p) {
                                named.push((m, rank, i));
                            }
                        }
                        // "Bob and Alice": "they" may be both.
                        if r.low(e) == "and" {
                            if let Some((q, e2)) = r.np(e + 1, lead) {
                                if !q.pronoun && self.mention_of(&q).is_some_and(|m| m.person) && !p.pronoun {
                                    let text = join(&t[i..e2]);
                                    let head = text.to_lowercase();
                                    named.push((
                                        Mention { text, head, person: true, plural: true, gender: None },
                                        rank,
                                        i,
                                    ));
                                }
                            }
                        }
                        after_prep = false;
                        i = e;
                        continue;
                    }
                }
            }
            if is_aux(w) || can_be_verb(w) && !t[i].cap {
                after_verb = true;
                after_prep = false;
            }
            i += 1;
        }
        None
    }

    /// The statement (or question) an ambiguous one becomes once the user says which they
    /// meant ("Bob", "the first one", "I meant the suitcase", "yes"), and which option that
    /// was. `None` when the reply does not pick one.
    pub(super) fn settle(&self, sentence: &str, a: &Ambiguity, reply: &str) -> Option<(String, usize)> {
        let words = words_of(reply);
        let has = |w: &str| words.iter().any(|x| x == w);
        let pick = if a.options.len() == 1 && (has("yes") || has("yeah") || has("yep") || has("right")) {
            // 'Do you mean Mary by "he"?' - "yes".
            Some(0)
        } else if has("first") || has("former") {
            Some(0)
        } else if has("second") || has("latter") || has("last") {
            Some(if has("second") { 1 } else { a.options.len() - 1 })
        } else if has("third") && a.options.len() > 2 {
            Some(2)
        } else {
            let matching: Vec<usize> = (0..a.options.len())
                .filter(|&k| {
                    let head = &a.heads[k];
                    head.split(' ').all(&has) || words_of(&a.options[k]).iter().all(|w| has(w))
                })
                .collect();
            match matching.as_slice() {
                [k] => Some(*k),
                // "Bob and Tom" and "Bob": the longer one named.
                [_, ..] => matching.iter().copied().max_by_key(|&k| a.heads[k].len()),
                [] => None,
            }
        }?;
        let option = a.options.get(pick)?;
        let question = sentence.trim_end().ends_with('?');
        let t = tokenize(sentence.trim().trim_end_matches(['.', '!', '?']));
        let x = t.get(a.at)?;
        let owner = x.low == "her" && (Reader { t: &t }).np_continues(a.at + 1) || is(&["his", "its", "their"], &x.low);
        let mut out: Vec<Tok> = t[..a.at].to_vec();
        out.extend(tokenize(option));
        if owner {
            out.push(Tok::new("'s"));
        }
        // "… that he was happy" -> "… that Bob was happy"; "they were" for one stays "were".
        out.extend_from_slice(&t[a.at + 1..]);
        let said = sentence_of(&out);
        Some((if question { format!("{}?", said.trim_end_matches('.')) } else { said }, pick))
    }

    /// A mention with what the conversation has learned of its gender since: what was said
    /// wins over a guess.
    pub(super) fn with_known_gender(&self, m: &Mention) -> Mention {
        let learned = self.genders.get(&m.head).copied();
        let gender = match (learned, m.gender) {
            (Some(l @ (_, Known::Said)), _) => Some(l),
            (_, Some(g @ (_, Known::Said))) => Some(g),
            (Some(l), _) => Some(l),
            (None, g) => g,
        };
        Mention { gender, ..m.clone() }
    }

    /// Who a pronoun said in a new sentence stands for ("Mary met Tom. He was happy."): the
    /// most recent one it fits, unless a guessed gender says that one is not it; then Sigma
    /// asks (the ones the guess favors first) instead of choosing.
    pub(super) fn referent(&self, pronoun: &str) -> Reference {
        if pronoun_gender(pronoun).is_none() {
            let m = match pronoun {
                "it" | "its" | "itself" => self.focus.iter().find(|m| !m.person && !m.plural),
                "they" | "them" | "their" | "theirs" | "themselves" => {
                    self.focus.iter().find(|m| m.plural).or_else(|| self.focus.front())
                }
                _ => None,
            };
            return m.map_or(Reference::Nobody, |m| Reference::One(m.clone()));
        }
        let fit: Vec<Mention> =
            self.focus.iter().map(|m| self.with_known_gender(m)).filter(|m| fits(pronoun, m)).collect();
        let Some(top) = fit.first() else { return Reference::Nobody };
        if !guessed_otherwise(pronoun, top) {
            return Reference::One(top.clone());
        }
        let mut options: Vec<Mention> =
            fit.iter().filter(|m| !guessed_otherwise(pronoun, m)).take(2).cloned().collect();
        options.push(top.clone());
        Reference::Ask(options)
    }

    /// How Sigma asks which one the user meant.
    pub(super) fn clarifying_question(a: &Ambiguity) -> String {
        let options: Vec<String> = a.options.iter().map(|o| flip_perspective(o)).collect();
        if let [only] = options.as_slice() {
            return format!("Do you mean {only} by \"{}\"?", a.pronoun);
        }
        let who = if is(&["it", "its"], a.pronoun.as_str()) { "What" } else { "Who" };
        format!("{who} do you mean by \"{}\": {}?", a.pronoun, join_or(&options))
    }
}

/// Who a pronoun stands for.
pub(super) enum Reference {
    Nobody,
    One(Mention),
    /// Not sure: these, the most likely first.
    Ask(Vec<Mention>),
}

/// Words said as a sentence.
fn sentence_of(t: &[Tok]) -> String {
    sentence(&join(t))
}
