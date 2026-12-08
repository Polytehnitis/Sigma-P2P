//! Ranked semantic retrieval and deliberate storage, as in Soar's semantic memory.
//!
//! When several long-term identifiers match a cue, Soar retrieves the most *active* one. Its
//! activation has two parts, and both are kept here per knowledge base:
//!
//! * **Base-level activation** (recency and frequency): every retrieval and every storage of an
//!   identifier is an access, and its activation is `ln Σ (now − t_j + 1)^−d` over its accesses,
//!   with decay `d` ([`BASE_DECAY`], Soar's default 0.5). An identifier used often and lately
//!   wins over one used once, long ago.
//! * **Spreading activation** (context): the identifiers retrieved most recently
//!   ([`SPREAD_SOURCES`]) spread [`SPREAD_WEIGHT`] to the identifiers they link to (an attribute
//!   whose value is another identifier, in either direction), split by fan.
//!
//! The activation enters retrieval as a prior over `<prefix>Retrieved`: the message-passing
//! posterior of each identifier is weighted by `exp(activation)`. The cue still decides which
//! identifiers match; activation only orders the matches. [`SigmaEngine::ask`] reads the
//! activations without changing them; [`SigmaEngine::retrieve`] is a deliberate retrieval that
//! counts as an access.
//!
//! **Deliberate storage** ([`SigmaEngine::store_fact`], Soar's `^smem.command.store`) adds a fact
//! to an installed knowledge base and recompiles it, so the fact is in the graph at once and
//! retrieval stays message passing. [`crate::FactorStore::save_fact`] keeps it, and syncs it to the
//! user's paired devices; [`crate::FactorStore::restore_facts`] applies stored facts at start.

use crate::knowledge::{KnowledgeBase, Retrieval};
use crate::{NodeIdentity, SigmaEngine};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, VecDeque};

/// Base-level decay `d` (Soar's default).
pub const BASE_DECAY: f32 = 0.5;
/// Activation spread from each recent retrieval, split among the identifiers it links to.
pub const SPREAD_WEIGHT: f32 = 1.0;
/// How many of the latest retrievals spread activation.
pub const SPREAD_SOURCES: usize = 3;
/// Accesses remembered per identifier (the oldest are dropped; they matter least).
pub const MAX_ACCESSES: usize = 64;
/// Activation of an identifier never accessed.
pub const UNUSED: f32 = -10.0;

/// Activation bookkeeping of the installed knowledge bases.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Activation {
    /// Accesses so far (the clock of base-level activation).
    pub clock: u64,
    /// (knowledge base, identifier) -> access times, oldest first.
    pub accesses: BTreeMap<(String, String), VecDeque<u64>>,
    /// The latest retrievals, newest last: (knowledge base, identifier).
    pub recent: VecDeque<(String, String)>,
}

impl Activation {
    /// Records an access of `node` in `kb`.
    pub fn access(&mut self, kb: &str, node: &str) {
        self.clock += 1;
        let times = self.accesses.entry((kb.into(), node.into())).or_default();
        if times.len() == MAX_ACCESSES {
            times.pop_front();
        }
        times.push_back(self.clock);
    }

    /// Base-level activation of `node` in `kb`.
    pub fn base_level(&self, kb: &str, node: &str) -> f32 {
        let Some(times) = self.accesses.get(&(kb.to_string(), node.to_string())) else { return UNUSED };
        // An access stamped after the clock (activation restored from a damaged store) counts
        // as one made now, rather than underflowing the age.
        let sum: f32 = times.iter().map(|&t| ((self.clock.saturating_sub(t) + 1) as f32).powf(-BASE_DECAY)).sum();
        if sum > 0.0 {
            sum.ln()
        } else {
            UNUSED
        }
    }

    /// Activation that recent retrievals spread to `node` of `kb`.
    pub fn spread(&self, kb: &KnowledgeBase, node: &str) -> f32 {
        self.recent
            .iter()
            .rev()
            .take(SPREAD_SOURCES)
            .filter(|(k, _)| *k == kb.name)
            .map(|(_, source)| {
                let links = links(kb, source);
                if links.iter().any(|l| l == node) {
                    SPREAD_WEIGHT / links.len() as f32
                } else {
                    0.0
                }
            })
            .sum()
    }

    /// Total activation: base level plus spread.
    pub fn of(&self, kb: &KnowledgeBase, node: &str) -> f32 {
        self.base_level(&kb.name, node) + self.spread(kb, node)
    }
}

/// The identifiers `node` links to: values of its attributes that are identifiers, and
/// identifiers with `node` as a value.
fn links(kb: &KnowledgeBase, node: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    if let Some(attrs) = kb.graph.get(node) {
        out.extend(attrs.values().flatten().filter(|v| kb.graph.contains_key(*v) && *v != node).cloned());
    }
    for (other, attrs) in &kb.graph {
        if other != node && attrs.values().any(|vs| vs.contains(node)) {
            out.push(other.clone());
        }
    }
    out.sort();
    out.dedup();
    out
}

impl SigmaEngine {
    /// The activation of identifier `node` in knowledge base `kb` (see the module docs).
    pub fn activation_of(&self, kb: &str, node: &str) -> Option<f32> {
        let kb = self.knowledge.iter().find(|k| k.name == kb)?;
        kb.graph.contains_key(node).then(|| self.activation.of(kb, node))
    }

    /// A deliberate retrieval: [`ask`](Self::ask), and the retrieved identifier counts as an
    /// access (base level) and becomes a source of spreading activation.
    pub fn retrieve(&mut self, kb: &str, cue: &[(String, String)]) -> Option<Retrieval> {
        let r = self.ask(kb, cue)?;
        self.activation.access(kb, &r.node);
        self.activation.recent.push_back((kb.to_string(), r.node.clone()));
        while self.activation.recent.len() > SPREAD_SOURCES {
            self.activation.recent.pop_front();
        }
        Some(r)
    }

    /// Deliberate storage: adds `node ^attribute value` to knowledge base `kb` and recompiles
    /// it (signed by `author`), so the fact takes part in retrieval at once. Storing counts as
    /// an access of `node`. Returns whether the fact was new.
    pub fn store_fact(
        &mut self,
        kb: &str,
        node: &str,
        attribute: &str,
        value: &str,
        author: &NodeIdentity,
    ) -> Result<bool, String> {
        self.change_fact(kb, node, attribute, value, true, author)
    }

    /// Removes `node ^attribute value` from knowledge base `kb` (an identifier left with no
    /// attributes is removed too). Returns whether the fact was there.
    pub fn remove_fact(
        &mut self,
        kb: &str,
        node: &str,
        attribute: &str,
        value: &str,
        author: &NodeIdentity,
    ) -> Result<bool, String> {
        self.change_fact(kb, node, attribute, value, false, author)
    }

    fn change_fact(
        &mut self,
        kb: &str,
        node: &str,
        attribute: &str,
        value: &str,
        add: bool,
        author: &NodeIdentity,
    ) -> Result<bool, String> {
        let old = self.knowledge.iter().find(|k| k.name == kb).cloned().ok_or("no such knowledge base")?;
        let clean = |t: &str| t.trim().replace(['(', ')', ','], "_");
        let (node, attribute, value) = (clean(node), clean(attribute), clean(value));
        if node.is_empty() || attribute.is_empty() || value.is_empty() {
            return Err("empty fact".into());
        }
        let mut graph = old.graph.clone();
        let changed = if add {
            graph.entry(node.clone()).or_default().entry(attribute).or_default().insert(value)
        } else {
            let attrs = graph.get_mut(&node);
            let removed = attrs.and_then(|a| {
                let vs = a.get_mut(&attribute)?;
                let r = vs.remove(&value);
                if vs.is_empty() {
                    a.remove(&attribute);
                }
                Some(r)
            });
            if graph.get(&node).is_some_and(|a| a.is_empty()) {
                graph.remove(&node);
            }
            removed.unwrap_or(false)
        };
        if add {
            self.activation.access(kb, &node);
        }
        if !changed {
            return Ok(false);
        }
        let mut fresh = KnowledgeBase::from_graph(&old.name, &old.prefix, graph)?;
        fresh.english = old.english;
        self.reinstall_knowledge(fresh, &old, author)?;
        Ok(true)
    }

    /// Recompiles a knowledge base whose atoms may have changed domain (a new identifier or a
    /// new value). Atoms that no other skill uses take their new schema.
    fn reinstall_knowledge(
        &mut self,
        kb: KnowledgeBase,
        old: &KnowledgeBase,
        author: &NodeIdentity,
    ) -> Result<(), String> {
        let name = format!("knowledge:{}", kb.name);
        let grounding = kb.skill(author).grounding().map_err(String::from)?;
        let removed = self.skill(&name).cloned();
        self.remove_skill(&name);
        let mut changed = Vec::new();
        for p in &grounding.atoms {
            let Some(&v) = self.index.get(&p.name) else { continue };
            if self.vars[v].schema == *p {
                continue;
            }
            if self.factors.iter().any(|f| !f.memory && f.vars.contains(&v)) {
                if let Some(s) = removed {
                    self.compile_skill((*s).clone()).ok();
                }
                return Err(format!("{} is used by another skill", p.name));
            }
            changed.push((v, self.vars[v].schema.clone()));
            self.vars[v].schema = p.clone();
            self.vars[v].evidence = None;
            self.percepts.remove(&v);
            self.multi.remove(&v);
        }
        // Memory factors were built over the old domains.
        self.factors.retain(|f| !f.memory);
        match self.install_knowledge(kb, author) {
            Ok(()) => {
                self.rebuild_memory_factors();
                Ok(())
            }
            Err(e) => {
                for (v, schema) in changed {
                    self.vars[v].schema = schema;
                }
                self.install_knowledge(old.clone(), author).ok();
                self.rebuild_memory_factors();
                Err(e.into())
            }
        }
    }
}
