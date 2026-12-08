//! Common-sense knowledge at scale, from [ConceptNet 5.7](https://conceptnet.io/), without a
//! language model.
//!
//! ConceptNet is a graph of everyday knowledge: a knife is used for cutting, a dog can bark,
//! keys are found in a pocket, rain causes wet ground, you need flour to bake a cake. Its
//! English part has about 800,000 such assertions over 30 relations once the vague ones
//! (`RelatedTo`) and the word-form ones (`FormOf`, `DerivedFrom`) are left out. That is far
//! more than the factor graph can hold, so it is kept on disk and read by index:
//!
//! * **An optional download.** Nothing is shipped in the repository or the app. On the user's
//!   consent, the app streams ConceptNet's official dump ([`CONCEPTNET_URL`], 498 MB of
//!   gzip) through [`import_conceptnet`], which keeps the English assertions of the relations
//!   in [`Rel`] whose weight reaches [`Limits::min_weight`] and writes them to a compact
//!   [redb](https://docs.rs/redb) file ([`FILE_NAME`], about 60 MB). The dump is checked
//!   against its pinned size and BLAKE3 digest before the new file replaces the old one.
//! * **Bounded memory.** Concepts are interned as numbers, edges are 9-byte keys in two
//!   B-trees (forwards and backwards), and the file is read through redb's page cache, whose
//!   size is [`Limits::cache_bytes`] (16 MB by default). Nothing else is held in memory, so a
//!   phone can carry it. An import holds the kept edges in memory while it sorts them (16 bytes
//!   each, at most [`Limits::max_edges`]).
//! * **Reasoning.** Properties are inherited along `IsA`: "can a poodle bark?" is answered from
//!   a poodle being a dog and a dog being able to bark, and the answer says so
//!   ([`Store::inherited`]). Things the user told Sigma about take part ("Rex is a dog." then
//!   "can Rex bark?"), and told rules match through ConceptNet's `IsA` as well as WordNet's
//!   hypernyms (see [`crate::told`]).
//! * **Answering.** [`SigmaEngine::answer_commonsense`] reads everyday questions: what a thing
//!   is used for and what to use for a task, where things are found, what something can do,
//!   whether it has a property or is a kind of something, what it is made of and its parts,
//!   causes and effects, what is needed to do something and how, why people do things, what
//!   creatures want, opposites and other words. It is asked after Sigma's own and imported
//!   knowledge and before the web.
//!
//! ConceptNet is © the Commonsense Computing Initiative and contributors, under the Creative
//! Commons Attribution-ShareAlike 4.0 license ([`ATTRIBUTION`]). Sigma's code stays under its
//! own license because the data is never part of it: each device downloads its own copy, and
//! the file is not synced to paired devices or offered to peers.

use crate::language::normalize;
use crate::wordnet::{wordnet, Pos};
use crate::SigmaEngine;
use redb::{Database, ReadableTable, TableDefinition};
use std::collections::{HashMap, HashSet, VecDeque};
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};

/// ConceptNet 5.7's assertions, as published by its authors.
pub const CONCEPTNET_URL: &str =
    "https://conceptnet.s3.amazonaws.com/downloads/2019/edges/conceptnet-assertions-5.7.0.csv.gz";
/// Size of [`CONCEPTNET_URL`] in bytes.
pub const CONCEPTNET_BYTES: u64 = 497_963_447;
/// BLAKE3 digest of [`CONCEPTNET_URL`] (hex).
pub const CONCEPTNET_BLAKE3: &str = "23781e57c5542605b7fb1d111bcfbc488410b66963666d6a9f3a7ae8ef382701";
/// The store's file name, in the app's storage folder.
pub const FILE_NAME: &str = "commonsense.redb";
/// What the user is told about where the knowledge comes from.
pub const ATTRIBUTION: &str = "Common-sense knowledge from ConceptNet 5.7 (conceptnet.io), © the Commonsense \
     Computing Initiative and contributors, under the Creative Commons Attribution-ShareAlike 4.0 license \
     (creativecommons.org/licenses/by-sa/4.0).";
/// How answers name their source.
pub const SOURCE: &str = "ConceptNet";

/// Most ancestors visited when a property is inherited along `IsA`.
const MAX_ANCESTORS: usize = 64;
/// How deep `IsA` is followed.
const MAX_DEPTH: usize = 3;
/// Parents followed from each concept, strongest first.
const PARENTS_PER_STEP: usize = 6;
/// Most edges read for one concept and relation.
const MAX_SCAN: usize = 4000;
/// Items listed in an answer.
const LIST: usize = 5;
/// Weight from which an `IsA` link is trusted for inheritance and for the told rules.
const TRUSTED: f32 = 2.0;

// ---------------------------------------------------------------------------------------
// Relations

macro_rules! relations {
    ($($name:ident = $n:literal),* $(,)?) => {
        /// The ConceptNet relations Sigma keeps.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
        #[repr(u8)]
        pub enum Rel { $($name = $n),* }

        impl Rel {
            pub const ALL: &'static [Rel] = &[$(Rel::$name),*];

            /// Its name in ConceptNet (`/r/<name>`).
            pub fn name(self) -> &'static str {
                match self { $(Rel::$name => stringify!($name)),* }
            }

            pub fn from_u8(n: u8) -> Option<Rel> {
                match n { $($n => Some(Rel::$name),)* _ => None }
            }
        }
    };
}

relations! {
    IsA = 0, Synonym = 1, Antonym = 2, SimilarTo = 3, UsedFor = 4, CapableOf = 5, NotCapableOf = 6,
    AtLocation = 7, LocatedNear = 8, HasProperty = 9, NotHasProperty = 10, PartOf = 11, HasA = 12,
    MadeOf = 13, Causes = 14, CausesDesire = 15, HasSubevent = 16, HasFirstSubevent = 17,
    HasLastSubevent = 18, HasPrerequisite = 19, MotivatedByGoal = 20, Desires = 21, NotDesires = 22,
    ReceivesAction = 23, DefinedAs = 24, CreatedBy = 25, MannerOf = 26, Entails = 27, SymbolOf = 28,
}

impl Rel {
    /// The relation of a ConceptNet relation URI (`/r/UsedFor`); `InstanceOf` is kept as `IsA`.
    pub fn from_uri(uri: &str) -> Option<Rel> {
        let name = uri.strip_prefix("/r/")?;
        if name == "InstanceOf" {
            return Some(Rel::IsA);
        }
        Rel::ALL.iter().copied().find(|r| r.name() == name)
    }
}

// ---------------------------------------------------------------------------------------
// Importing

/// Bounds on an import and on the store's memory.
#[derive(Clone, Debug)]
pub struct Limits {
    /// Assertions weaker than this are left out (ConceptNet's weights are 1 for one source,
    /// more when several agree, less for uncertain ones).
    pub min_weight: f32,
    /// Most assertions kept; the strongest are kept when there are more.
    pub max_edges: usize,
    /// Longest concept name kept, in bytes.
    pub max_concept_len: usize,
    /// redb page cache while the store is read.
    pub cache_bytes: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self { min_weight: 1.0, max_edges: 2_000_000, max_concept_len: 60, cache_bytes: 16 << 20 }
    }
}

/// How far an import has come.
#[derive(Clone, Debug, Default)]
pub struct Progress {
    /// Bytes of the (compressed) source read.
    pub bytes: u64,
    /// Assertions read, of every language.
    pub lines: u64,
    /// Assertions kept so far.
    pub kept: u64,
    /// True once reading is done and the store is being written.
    pub writing: bool,
}

/// What an import made.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImportReport {
    pub concepts: u64,
    pub edges: u64,
    /// The source's BLAKE3 digest (hex), over the bytes as read (compressed).
    pub digest: String,
    /// Bytes of the source read.
    pub source_bytes: u64,
}

const NAMES: TableDefinition<u32, &str> = TableDefinition::new("names");
const IDS: TableDefinition<&str, u32> = TableDefinition::new("ids");
const FORWARD: TableDefinition<(u32, u8, u32), f32> = TableDefinition::new("forward");
const BACKWARD: TableDefinition<(u32, u8, u32), f32> = TableDefinition::new("backward");
const META: TableDefinition<&str, &str> = TableDefinition::new("meta");
/// `head|tail`: the WordNet senses an assertion is about, for those that have them. Stores
/// imported before senses were kept have no such table, and every assertion is about any sense.
const SENSES: TableDefinition<(u32, u8, u32), &str> = TableDefinition::new("senses");

/// Counts and hashes what is read through it.
struct Tap<R> {
    inner: R,
    bytes: std::rc::Rc<std::cell::Cell<u64>>,
    hasher: blake3::Hasher,
}

impl<R: Read> Read for Tap<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.bytes.set(self.bytes.get() + n as u64);
        self.hasher.update(&buf[..n]);
        Ok(n)
    }
}

/// The English concept of a ConceptNet concept URI: `/c/en/ice_cream/n/wn/food` -> "ice cream".
pub fn concept_name(uri: &str) -> Option<String> {
    let rest = uri.strip_prefix("/c/en/")?;
    let term = rest.split('/').next()?;
    if term.is_empty() {
        return None;
    }
    let name = term.replace('_', " ");
    let name = name.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase();
    (!name.is_empty()).then_some(name)
}

/// The WordNet sense of a ConceptNet concept URI, when it names one: `/c/en/bank/n/wn/group`
/// -> "group" (the money bank), `/c/en/bank/n/wn/object` -> "object" (the river bank).
pub fn concept_sense(uri: &str) -> Option<&str> {
    let mut parts = uri.strip_prefix("/c/en/")?.split('/').skip(1);
    let (_pos, wn, sense) = (parts.next()?, parts.next()?, parts.next()?);
    (wn == "wn" && !sense.is_empty()).then_some(sense)
}

/// The senses of one assertion's two concepts, merged over every line that states it: a side
/// stated in two different senses is ambiguous ([`AMBIGUOUS`]), one never given a sense is
/// `None`.
type Senses = (Option<String>, Option<String>);
const AMBIGUOUS: &str = "*";

fn merge_sense(have: &mut Option<String>, new: Option<&str>) {
    match (have.as_deref(), new) {
        (_, None) => {}
        (None, Some(n)) => *have = Some(n.to_string()),
        (Some(h), Some(n)) if h != n => *have = Some(AMBIGUOUS.to_string()),
        _ => {}
    }
}

/// The `"weight": …` of an assertion's JSON, without parsing the rest.
fn weight_of(json: &str) -> f32 {
    json.find("\"weight\":")
        .and_then(|i| {
            let rest = json[i + 9..].trim_start();
            let end = rest.find([',', '}']).unwrap_or(rest.len());
            rest[..end].trim().parse().ok()
        })
        .unwrap_or(1.0)
}

/// Reads ConceptNet's assertions CSV (tab-separated: URI, relation, start, end, JSON), gzipped
/// when `gzipped`, and writes the English assertions of the relations in [`Rel`] to a new
/// store at `dest` (replacing what is there). `progress` is called every 100,000 lines and
/// stops the import when it returns false. When `expect` gives a size and a BLAKE3 digest, a
/// source that does not match them is refused and nothing is written.
pub fn import_conceptnet(
    reader: impl Read,
    gzipped: bool,
    dest: &Path,
    limits: &Limits,
    expect: Option<(u64, &str)>,
    progress: &mut dyn FnMut(&Progress) -> bool,
) -> Result<ImportReport, String> {
    let read = std::rc::Rc::new(std::cell::Cell::new(0u64));
    let mut tap = Tap { inner: reader, bytes: read.clone(), hasher: blake3::Hasher::new() };
    let mut ids: HashMap<String, u32> = HashMap::new();
    let mut names: Vec<String> = Vec::new();
    let mut edges: Vec<(u32, u8, u32, f32)> = Vec::new();
    // Which sense of each word an assertion is about, when WordNet says (the same word in two
    // senses is one concept here: "bank" the river's and the money's).
    let mut senses: HashMap<(u32, u8, u32), Senses> = HashMap::new();
    let mut p = Progress::default();
    {
        let source: Box<dyn Read + '_> =
            if gzipped { Box::new(flate2::read::MultiGzDecoder::new(&mut tap)) } else { Box::new(&mut tap) };
        let mut lines = BufReader::with_capacity(1 << 20, source);
        let mut line = String::new();
        let mut intern = |name: String, ids: &mut HashMap<String, u32>| -> u32 {
            if let Some(&id) = ids.get(&name) {
                return id;
            }
            let id = names.len() as u32;
            names.push(name.clone());
            ids.insert(name, id);
            id
        };
        loop {
            line.clear();
            match lines.read_line(&mut line) {
                Ok(0) => break,
                Ok(_) => {}
                // A line that is not UTF-8 is skipped; a broken stream ends the import.
                Err(e) if e.kind() == std::io::ErrorKind::InvalidData => continue,
                Err(e) => return Err(format!("reading ConceptNet: {e}")),
            }
            p.lines += 1;
            if p.lines.is_multiple_of(100_000) {
                p.bytes = read.get();
                if !progress(&p) {
                    return Err("cancelled".into());
                }
            }
            let mut f = line.trim_end_matches(['\n', '\r']).split('\t');
            let (Some(_), Some(rel), Some(start), Some(end), Some(json)) =
                (f.next(), f.next(), f.next(), f.next(), f.next())
            else {
                continue;
            };
            if !start.starts_with("/c/en/") || !end.starts_with("/c/en/") {
                continue;
            }
            let Some(rel) = Rel::from_uri(rel) else { continue };
            let w = weight_of(json);
            if w < limits.min_weight {
                continue;
            }
            let (Some(a), Some(b)) = (concept_name(start), concept_name(end)) else { continue };
            if a == b || a.len() > limits.max_concept_len || b.len() > limits.max_concept_len {
                continue;
            }
            let (a, b) = (intern(a, &mut ids), intern(b, &mut ids));
            edges.push((a, rel as u8, b, w));
            let (sa, sb) = (concept_sense(start), concept_sense(end));
            if sa.is_some() || sb.is_some() {
                let e = senses.entry((a, rel as u8, b)).or_default();
                merge_sense(&mut e.0, sa);
                merge_sense(&mut e.1, sb);
            }
            p.kept += 1;
        }
    }
    let digest = tap.hasher.finalize().to_hex().to_string();
    if let Some((size, hex)) = expect {
        if read.get() != size || digest != hex {
            return Err(format!(
                "the download does not match ConceptNet 5.7 ({} bytes, digest {digest}); nothing was changed",
                read.get()
            ));
        }
    }
    p.bytes = read.get();
    p.writing = true;
    progress(&p);
    // The same assertion from several sources or senses: the strongest weight.
    edges.sort_by(|x, y| (x.0, x.1, x.2).cmp(&(y.0, y.1, y.2)).then(y.3.total_cmp(&x.3)));
    edges.dedup_by(|x, y| (x.0, x.1, x.2) == (y.0, y.1, y.2));
    if edges.len() > limits.max_edges {
        edges.sort_by(|x, y| y.3.total_cmp(&x.3));
        edges.truncate(limits.max_edges);
        edges.sort_by_key(|e| (e.0, e.1, e.2));
    }
    write_store_with_senses(dest, &names, &edges, &senses, &[("source", "ConceptNet 5.7"), ("digest", &digest)])?;
    let used: HashSet<u32> = edges.iter().flat_map(|e| [e.0, e.2]).collect();
    Ok(ImportReport { concepts: used.len() as u64, edges: edges.len() as u64, digest, source_bytes: read.get() })
}

/// Writes a store from interned names and sorted, deduplicated edges. Concepts no edge uses
/// are left out. The file is written beside `dest` and renamed over it once complete.
pub fn write_store(
    dest: &Path,
    names: &[String],
    edges: &[(u32, u8, u32, f32)],
    meta: &[(&str, &str)],
) -> Result<(), String> {
    write_store_with_senses(dest, names, edges, &HashMap::new(), meta)
}

/// [`write_store`], with the WordNet senses of the assertions that have them (see
/// [`concept_sense`]), so inheritance follows one sense of a word ([`Store::ancestors`]).
fn write_store_with_senses(
    dest: &Path,
    names: &[String],
    edges: &[(u32, u8, u32, f32)],
    senses: &HashMap<(u32, u8, u32), Senses>,
    meta: &[(&str, &str)],
) -> Result<(), String> {
    let part = part_path(dest);
    let _ = std::fs::remove_file(&part);
    let e = |e: &dyn std::fmt::Display| format!("writing the common-sense store: {e}");
    {
        let db = Database::create(&part).map_err(|x| e(&x))?;
        let tx = db.begin_write().map_err(|x| e(&x))?;
        {
            // Renumbered densely, in name order, so ids are stable for a given content.
            let mut used: Vec<u32> = edges.iter().flat_map(|e| [e.0, e.2]).collect();
            used.sort_unstable();
            used.dedup();
            used.sort_by(|a, b| names[*a as usize].cmp(&names[*b as usize]));
            let mut renumber: HashMap<u32, u32> = HashMap::with_capacity(used.len());
            let mut n = tx.open_table(NAMES).map_err(|x| e(&x))?;
            let mut i = tx.open_table(IDS).map_err(|x| e(&x))?;
            for (new, old) in used.iter().enumerate() {
                let name = names[*old as usize].as_str();
                n.insert(new as u32, name).map_err(|x| e(&x))?;
                i.insert(name, new as u32).map_err(|x| e(&x))?;
                renumber.insert(*old, new as u32);
            }
            let mut fw = tx.open_table(FORWARD).map_err(|x| e(&x))?;
            let mut bw = tx.open_table(BACKWARD).map_err(|x| e(&x))?;
            let mut sn = tx.open_table(SENSES).map_err(|x| e(&x))?;
            for &(oa, r, ob, w) in edges {
                let (a, b) = (renumber[&oa], renumber[&ob]);
                fw.insert((a, r, b), w).map_err(|x| e(&x))?;
                bw.insert((b, r, a), w).map_err(|x| e(&x))?;
                if let Some((sa, sb)) = senses.get(&(oa, r, ob)) {
                    let both = format!("{}|{}", sa.as_deref().unwrap_or(""), sb.as_deref().unwrap_or(""));
                    sn.insert((a, r, b), both.as_str()).map_err(|x| e(&x))?;
                }
            }
            let mut m = tx.open_table(META).map_err(|x| e(&x))?;
            for (k, v) in meta {
                m.insert(*k, *v).map_err(|x| e(&x))?;
            }
            let (concepts, count) = (used.len().to_string(), edges.len().to_string());
            m.insert("concepts", concepts.as_str()).map_err(|x| e(&x))?;
            m.insert("edges", count.as_str()).map_err(|x| e(&x))?;
        }
        tx.commit().map_err(|x| e(&x))?;
        let mut db = db;
        let _ = db.compact();
    }
    replace_file(&part, dest).map_err(|x| e(&x))
}

/// Where a store is written before it replaces `dest`.
pub fn part_path(dest: &Path) -> PathBuf {
    let mut s = dest.as_os_str().to_owned();
    s.push(".part");
    PathBuf::from(s)
}

fn replace_file(from: &Path, to: &Path) -> std::io::Result<()> {
    // Windows will not rename over an existing file.
    if to.exists() {
        std::fs::remove_file(to)?;
    }
    std::fs::rename(from, to)
}

/// Builds a store from `(head, relation, tail, weight)` assertions (tests and small sets).
pub fn store_from_triples(dest: &Path, triples: &[(&str, Rel, &str, f32)]) -> Result<(), String> {
    let mut ids: HashMap<String, u32> = HashMap::new();
    let mut names: Vec<String> = Vec::new();
    let mut id = |s: &str| -> u32 {
        *ids.entry(s.to_string()).or_insert_with(|| {
            names.push(s.to_string());
            names.len() as u32 - 1
        })
    };
    let mut edges: Vec<(u32, u8, u32, f32)> = triples.iter().map(|(a, r, b, w)| (id(a), *r as u8, id(b), *w)).collect();
    edges.sort_by(|x, y| (x.0, x.1, x.2).cmp(&(y.0, y.1, y.2)).then(y.3.total_cmp(&x.3)));
    edges.dedup_by(|x, y| (x.0, x.1, x.2) == (y.0, y.1, y.2));
    write_store(dest, &names, &edges, &[("source", "triples")])
}

// ---------------------------------------------------------------------------------------
// The store

/// A common-sense store on disk, read through a bounded page cache.
pub struct Store {
    db: Database,
    path: PathBuf,
    concepts: u64,
    edges: u64,
    source: String,
}

impl std::fmt::Debug for Store {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Store").field("path", &self.path).field("edges", &self.edges).finish()
    }
}

impl Store {
    /// Opens a store written by [`import_conceptnet`] or [`write_store`].
    pub fn open(path: &Path, cache_bytes: usize) -> Result<Store, String> {
        let db = redb::Builder::new()
            .set_cache_size(cache_bytes)
            .open(path)
            .map_err(|e| format!("opening {}: {e}", path.display()))?;
        let (mut concepts, mut edges, mut source) = (0, 0, String::new());
        {
            let tx = db.begin_read().map_err(|e| e.to_string())?;
            let meta =
                tx.open_table(META).map_err(|e| format!("{}: not a common-sense store ({e})", path.display()))?;
            if let Some(v) = meta.get("concepts").map_err(|e| e.to_string())? {
                concepts = v.value().parse().unwrap_or(0);
            }
            if let Some(v) = meta.get("edges").map_err(|e| e.to_string())? {
                edges = v.value().parse().unwrap_or(0);
            }
            if let Some(v) = meta.get("source").map_err(|e| e.to_string())? {
                source = v.value().to_string();
            }
        }
        Ok(Store { db, path: path.to_path_buf(), concepts, edges, source })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn concepts(&self) -> u64 {
        self.concepts
    }

    pub fn edges(&self) -> u64 {
        self.edges
    }

    /// Where the knowledge came from ("ConceptNet 5.7").
    pub fn source(&self) -> &str {
        &self.source
    }

    /// The id of a concept, by its exact name.
    pub fn id(&self, name: &str) -> Option<u32> {
        let tx = self.db.begin_read().ok()?;
        let t = tx.open_table(IDS).ok()?;
        t.get(name).ok()?.map(|v| v.value())
    }

    pub fn has(&self, name: &str) -> bool {
        self.id(name).is_some()
    }

    fn name(t: &impl ReadableTable<u32, &'static str>, id: u32) -> Option<String> {
        t.get(id).ok()?.map(|v| v.value().to_string())
    }

    fn scan(&self, table: TableDefinition<(u32, u8, u32), f32>, name: &str, rel: Rel) -> Vec<(String, f32)> {
        let Some(id) = self.id(name) else { return Vec::new() };
        let Ok(tx) = self.db.begin_read() else { return Vec::new() };
        let (Ok(t), Ok(n)) = (tx.open_table(table), tx.open_table(NAMES)) else { return Vec::new() };
        let Ok(range) = t.range((id, rel as u8, 0)..=(id, rel as u8, u32::MAX)) else { return Vec::new() };
        let mut out: Vec<(u32, f32)> =
            range.take(MAX_SCAN).filter_map(|r| r.ok()).map(|(k, v)| (k.value().2, v.value())).collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        out.into_iter().filter_map(|(id, w)| Some((Self::name(&n, id)?, w))).collect()
    }

    /// What `name` is related to by `rel`, strongest first (`knife` UsedFor -> cutting, …).
    pub fn outgoing(&self, name: &str, rel: Rel) -> Vec<(String, f32)> {
        self.scan(FORWARD, name, rel)
    }

    /// What is related to `name` by `rel`, strongest first (UsedFor `cutting` -> knife, …).
    pub fn incoming(&self, name: &str, rel: Rel) -> Vec<(String, f32)> {
        self.scan(BACKWARD, name, rel)
    }

    /// The weight of one assertion.
    pub fn weight(&self, a: &str, rel: Rel, b: &str) -> Option<f32> {
        let (a, b) = (self.id(a)?, self.id(b)?);
        let tx = self.db.begin_read().ok()?;
        let t = tx.open_table(FORWARD).ok()?;
        t.get((a, rel as u8, b)).ok()?.map(|v| v.value())
    }

    /// A concept's trusted parents, strongest first.
    pub fn parents(&self, name: &str) -> Vec<String> {
        self.outgoing(name, Rel::IsA)
            .into_iter()
            .filter(|(_, w)| *w >= TRUSTED)
            .take(PARENTS_PER_STEP)
            .map(|(p, _)| p)
            .collect()
    }

    /// The WordNet senses one assertion is about (`head`, `tail`): `None` for a side stated
    /// in no sense, or in more than one.
    pub fn senses(&self, a: &str, rel: Rel, b: &str) -> (Option<String>, Option<String>) {
        let lookup = || -> Option<String> {
            let (a, b) = (self.id(a)?, self.id(b)?);
            let tx = self.db.begin_read().ok()?;
            let t = tx.open_table(SENSES).ok()?;
            t.get((a, rel as u8, b)).ok()?.map(|v| v.value().to_string())
        };
        let Some(both) = lookup() else { return (None, None) };
        let (sa, sb) = both.split_once('|').unwrap_or((both.as_str(), ""));
        let side = |s: &str| (!s.is_empty() && s != AMBIGUOUS).then(|| s.to_string());
        (side(sa), side(sb))
    }

    /// Whether an assertion about `name` fits the sense `name` was reached in: always when
    /// either is unknown.
    fn fits_sense(&self, name: &str, rel: Rel, target: &str, reached: Option<&str>) -> bool {
        match (reached, self.senses(name, rel, target).0) {
            (Some(r), Some(own)) => r == own,
            _ => true,
        }
    }

    /// The ancestors of a concept along trusted `IsA` links, nearest first, each with the
    /// concept it was reached from (at most [`MAX_DEPTH`] links, [`MAX_ANCESTORS`] concepts).
    pub fn ancestors(&self, name: &str) -> Vec<(String, String)> {
        self.ancestors_in_sense(name).into_iter().map(|(a, from, _)| (a, from)).collect()
    }

    /// [`Self::ancestors`], each with the WordNet sense it was reached in when the links say.
    /// A chain stays in one sense of each word: "a riverbank is a bank" is about the river's
    /// bank, so the money bank's parents ("a bank is a financial institution") are not the
    /// riverbank's.
    fn ancestors_in_sense(&self, name: &str) -> Vec<(String, String, Option<String>)> {
        let mut out: Vec<(String, String, Option<String>)> = Vec::new();
        let mut seen: HashSet<String> = HashSet::from([name.to_string()]);
        let mut queue: VecDeque<(String, usize, Option<String>)> = VecDeque::from([(name.to_string(), 0, None)]);
        while let Some((c, depth, sense)) = queue.pop_front() {
            if depth >= MAX_DEPTH {
                continue;
            }
            for p in self.parents(&c) {
                if out.len() >= MAX_ANCESTORS {
                    return out;
                }
                let (from_sense, to_sense) = self.senses(&c, Rel::IsA, &p);
                if let (Some(s), Some(f)) = (&sense, &from_sense) {
                    if s != f {
                        continue; // a link about another sense of the word
                    }
                }
                if seen.insert(p.clone()) {
                    out.push((p.clone(), c.clone(), to_sense.clone()));
                    queue.push_back((p, depth + 1, to_sense));
                }
            }
        }
        out
    }

    /// The chain from `name` up to `ancestor` (`poodle`, `dog`), or None.
    fn chain(&self, name: &str, ancestor: &str, found: &[(String, String)]) -> Option<Vec<String>> {
        if name == ancestor {
            return Some(vec![name.to_string()]);
        }
        let from: HashMap<&str, &str> = found.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
        let mut chain = vec![ancestor.to_string()];
        let mut at = *from.get(ancestor)?;
        while at != name {
            chain.push(at.to_string());
            at = from.get(at)?;
        }
        chain.push(name.to_string());
        chain.reverse();
        Some(chain)
    }

    /// Whether `name` is a kind of `class`, with the chain that shows it.
    pub fn is_a(&self, name: &str, class: &str) -> Option<Vec<String>> {
        if name == class {
            return None;
        }
        // A direct link of any weight counts; longer chains only over trusted links.
        if self.weight(name, Rel::IsA, class).is_some() {
            return Some(vec![name.to_string(), class.to_string()]);
        }
        self.chain(name, class, &self.ancestors(name))
    }

    /// Whether `name rel target` holds for `name` or, failing that, for one of its ancestors
    /// (a poodle can bark because a dog can). Returns the chain from `name` to the concept it
    /// holds for (just `[name]` when it holds directly).
    pub fn inherited(&self, name: &str, rel: Rel, target: &str) -> Option<Vec<String>> {
        if self.weight(name, rel, target).is_some() {
            return Some(vec![name.to_string()]);
        }
        let found = self.ancestors_in_sense(name);
        let holder = found.iter().find(|(a, _, sense)| {
            self.weight(a, rel, target).is_some() && self.fits_sense(a, rel, target, sense.as_deref())
        })?;
        let links: Vec<(String, String)> = found.iter().map(|(a, from, _)| (a.clone(), from.clone())).collect();
        self.chain(name, &holder.0, &links)
    }

    /// Whether `name rel target` holds or its negation `neg` does, decided by the nearest
    /// concept that says either: a fact about a poodle overrides one about dogs, and a fact
    /// about dogs one about animals (the most specific wins, as defaults with exceptions do).
    /// Returns `true` with the chain to the concept that says it holds, `false` with the chain
    /// to the one that says it does not; at equal distance the negation wins.
    pub fn inherited_either(&self, name: &str, rel: Rel, neg: Rel, target: &str) -> Option<(bool, Vec<String>)> {
        match (self.inherited(name, rel, target), self.inherited(name, neg, target)) {
            (Some(yes), Some(no)) if yes.len() < no.len() => Some((true, yes)),
            (_, Some(no)) => Some((false, no)),
            (Some(yes), None) => Some((true, yes)),
            (None, None) => None,
        }
    }

    /// What `name` has by `rel`, its own first and then its ancestors' (each with the concept
    /// it holds for), without repeats; at most `limit`.
    pub fn out_inherited(&self, name: &str, rel: Rel, limit: usize) -> Vec<(String, String)> {
        let mut out: Vec<(String, String)> = Vec::new();
        let push = |from: &str, list: Vec<(String, f32)>, out: &mut Vec<(String, String)>| {
            for (t, _) in list {
                if out.len() < limit && t != name && !out.iter().any(|(x, _)| *x == t) {
                    out.push((t, from.to_string()));
                }
            }
        };
        push(name, self.outgoing(name, rel), &mut out);
        if out.len() < limit {
            for (a, _) in self.ancestors(name).into_iter().take(PARENTS_PER_STEP) {
                push(&a, self.outgoing(&a, rel), &mut out);
                if out.len() >= limit {
                    break;
                }
            }
        }
        out
    }

    /// The concept a phrase names, trying its base forms ("dogs" -> dog, "cutting paper" ->
    /// cut paper). Leading articles are dropped.
    pub fn resolve(&self, phrase: &str) -> Option<String> {
        candidates(phrase).into_iter().find(|c| self.has(c))
    }

    /// Every concept a phrase may name, most likely first.
    pub fn resolve_all(&self, phrase: &str) -> Vec<String> {
        candidates(phrase).into_iter().filter(|c| self.has(c)).collect()
    }
}

/// Spellings of a phrase to look up, most likely first: as said, the head noun singular
/// ("kitchen knives" -> kitchen knife, first when it was plural), the verb's base form
/// ("cutting paper" -> cut paper) or its "-ing" form ("cut paper" -> cutting paper), and
/// without articles inside ("bake a cake" -> bake cake).
fn candidates(phrase: &str) -> Vec<String> {
    let mut words: Vec<&str> = phrase.split_whitespace().collect();
    while words.len() > 1 && DETERMINERS.contains(&words[0]) {
        words.remove(0);
    }
    if words.is_empty() {
        return Vec::new();
    }
    let wn = wordnet();
    let mut out: Vec<String> = Vec::new();
    let mut push = |s: String| {
        if !s.is_empty() && !out.contains(&s) {
            out.push(s);
        }
    };
    let with = |i: usize, w: &str| -> String {
        let mut v: Vec<String> = words.iter().map(|s| s.to_string()).collect();
        v[i] = w.to_string();
        v.join(" ")
    };
    let last = words.len() - 1;
    let singular: Vec<String> = wn
        .base_forms(words[last], Pos::Noun)
        .into_iter()
        .filter(|b| b != words[last])
        .map(|b| with(last, &b))
        .collect();
    if plural(words[last]) {
        singular.iter().cloned().for_each(&mut push);
    }
    push(words.join(" "));
    singular.into_iter().for_each(&mut push);
    let bare: Vec<&str> = words
        .iter()
        .copied()
        .enumerate()
        .filter(|(i, w)| *i == 0 || !DETERMINERS.contains(w))
        .map(|(_, w)| w)
        .collect();
    let verbs: Vec<String> = wn.base_forms(words[0], Pos::Verb);
    for v in &verbs {
        push(with(0, v));
    }
    if bare.len() < words.len() {
        push(bare.join(" "));
        for v in &verbs {
            let mut b: Vec<String> = bare.iter().map(|s| s.to_string()).collect();
            b[0] = v.clone();
            push(b.join(" "));
        }
    }
    // "-ing" forms of the verb, which ConceptNet often uses for activities.
    for v in verbs.iter().chain(std::iter::once(&words[0].to_string())) {
        if words.len() > 1 || wn.has(v, Pos::Verb) {
            let g = gerund(v);
            push(with(0, &g));
            if bare.len() < words.len() {
                let mut b: Vec<String> = bare.iter().map(|s| s.to_string()).collect();
                b[0] = g;
                push(b.join(" "));
            }
        }
    }
    if words.len() == 1 {
        for base in wn.base_forms(words[0], Pos::Adjective) {
            push(base);
        }
    }
    // A plain "-s" the lexicon does not know ("emails").
    if let Some(s) = words[last].strip_suffix('s').filter(|s| s.len() > 2) {
        push(with(last, s));
    }
    out
}

/// The "-ing" form of a verb: "cut" -> cutting, "bake" -> baking, "play" -> playing.
fn gerund(v: &str) -> String {
    if v.ends_with("ing") && v.len() > 4 {
        return v.to_string();
    }
    if let Some(stem) = v.strip_suffix("ie") {
        return format!("{stem}ying");
    }
    if v.ends_with('e') && !v.ends_with("ee") && !v.ends_with("ye") && v.len() > 2 {
        return format!("{}ing", &v[..v.len() - 1]);
    }
    let c: Vec<char> = v.chars().collect();
    let vowel = |c: char| "aeiou".contains(c);
    // One syllable ending consonant-vowel-consonant doubles its consonant: cut -> cutting.
    if c.len() >= 3 && c.len() <= 4 {
        let (a, b, d) = (c[c.len() - 3], c[c.len() - 2], c[c.len() - 1]);
        if !vowel(a) && vowel(b) && !vowel(d) && !"wxy".contains(d) && c.iter().filter(|x| vowel(**x)).count() == 1 {
            return format!("{v}{d}ing");
        }
    }
    format!("{v}ing")
}

const DETERMINERS: &[&str] = &["a", "an", "the", "some", "any", "your", "my", "our", "their", "his", "her", "its"];
/// Determiners that make a thing specific: "is the door open?" is about one door.
const SPECIFIC: &[&str] = &["the", "this", "that", "these", "those", "my", "your", "our", "his", "her", "their", "its"];

// ---------------------------------------------------------------------------------------
// Questions

/// What a question asks of common sense.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ask {
    /// "what is a knife used for?"
    UsedFor,
    /// "what can I use to cut paper?"
    ToolFor,
    /// "where are keys usually found?"
    Where,
    /// "what can a dog do?"
    Abilities,
    /// "can a dog fly?" (X then Y)
    Can,
    /// "do cats like milk?", "do birds fly?"
    Does,
    /// "is ice cold?", "is a tomato a fruit?"
    Is,
    /// "what is bread made of?"
    MadeOf,
    /// "what are the parts of a car?"
    Parts,
    /// "what is a wheel part of?"
    PartOf,
    /// "what causes rain?"
    Causes,
    /// "what happens when you drop a glass?"
    Effects,
    /// "what do you need to bake a cake?"
    Need,
    /// "how do you make tea?"
    How,
    /// "why do people eat?"
    Why,
    /// "what do cats want?"
    Wants,
    /// "what is the opposite of hot?"
    Opposite,
    /// "what is another word for big?"
    Synonym,
    /// "what is a spatula?"
    What,
    /// "tell me about bees"
    About,
}

/// Question templates: words, `a|b` alternatives, `w?` optional words, and `X` / `Y` for the
/// phrases asked about.
const TEMPLATES: &[(&str, Ask)] = &[
    ("what is|are X used for", Ask::UsedFor),
    ("what is|are X good for", Ask::UsedFor),
    ("what is|are the use|uses|purpose of X", Ask::UsedFor),
    ("what can|could i|you|we|one|people do with X", Ask::UsedFor),
    ("what do|does i|you|we|one|people use X for", Ask::UsedFor),
    ("what can|could|should|do|does|would i|you|we|one|people use to|for Y", Ask::ToolFor),
    ("what is|are used to|for Y", Ask::ToolFor),
    ("what is|are good for Y", Ask::ToolFor),
    ("what do|does|would|will i|you|we|one|people need to|for Y", Ask::Need),
    ("what do|does|would|will i|you|we|one|people need in order to Y", Ask::Need),
    ("what is|are needed|required to|for Y", Ask::Need),
    ("what is|are X for", Ask::UsedFor),
    ("where is|are X usually|typically|normally|often|commonly? found|kept|located|stored|seen", Ask::Where),
    ("where would|do|can|might|could|will i|you|we|one|people find|keep|see|get|buy X", Ask::Where),
    ("where do|does X live|grow|belong", Ask::Where),
    ("where do|does X come from", Ask::Where),
    ("where is|are X usually|typically|normally|often|commonly", Ask::Where),
    ("where can|could X be found", Ask::Where),
    ("what can|could X do", Ask::Abilities),
    ("what is|are X able to do", Ask::Abilities),
    ("what is|are X made of|from", Ask::MadeOf),
    ("what do|does they|people|you make X from|of|with", Ask::MadeOf),
    ("what do|does they|people|you make X out of", Ask::MadeOf),
    ("what is|are the parts of X", Ask::Parts),
    ("what parts do|does X have", Ask::Parts),
    ("what do|does X have", Ask::Parts),
    ("what is|are X a part of", Ask::PartOf),
    ("what is|are X part of", Ask::PartOf),
    ("what causes|cause Y", Ask::Causes),
    ("what can|could|might|would|will cause Y", Ask::Causes),
    ("what happens when|if|after i|you|we|one|someone|people? Y", Ask::Effects),
    ("what will|would|could|can|might happen if|when i|you|we|one|someone|people? Y", Ask::Effects),
    ("what do|does X cause|do", Ask::Effects),
    ("what do|does X lead to", Ask::Effects),
    ("what are the effects|consequences|results of X", Ask::Effects),
    ("how do|does|can|would|should|could i|you|we|one|people Y", Ask::How),
    ("how to Y", Ask::How),
    ("what are the steps to|for Y", Ask::How),
    ("why do|does|would|might|should|did people|someone|anyone|somebody|you|we|one|i Y", Ask::Why),
    ("why would|might|should|do|does|did|will|can Y", Ask::Why),
    ("what do|does X want|like|desire|enjoy|love", Ask::Wants),
    ("what is the opposite|antonym of X", Ask::Opposite),
    ("what is|are the opposite|opposites|antonyms of X", Ask::Opposite),
    ("what is|are another|other word|words for X", Ask::Synonym),
    ("what is|are a|some synonym|synonyms for|of X", Ask::Synonym),
    ("what word|words mean|means the same as X", Ask::Synonym),
    ("can|could X", Ask::Can),
    ("do|does X", Ask::Does),
    ("is|are X", Ask::Is),
    ("what is|are X", Ask::What),
    ("what does|do X mean", Ask::What),
    ("what is the meaning of X", Ask::What),
    ("define X", Ask::What),
    ("tell me about X", Ask::About),
    ("what do you know about X", Ask::About),
];

/// Matches `words` against a template; returns the captured phrase (`X` or `Y`).
fn match_template(template: &str, words: &[&str]) -> Option<String> {
    fn go<'a>(pat: &[&str], words: &[&'a str], cap: &mut Vec<&'a str>) -> bool {
        let Some((first, rest)) = pat.split_first() else { return words.is_empty() };
        if *first == "X" || *first == "Y" {
            // The phrase is at least one word; the shortest that lets the rest match.
            for n in 1..=words.len() {
                if go(rest, &words[n..], cap) {
                    cap.splice(0..0, words[..n].iter().copied());
                    return true;
                }
            }
            return false;
        }
        let (alts, optional) = match first.strip_suffix('?') {
            Some(a) => (a, true),
            None => (*first, false),
        };
        if let Some(w) = words.first() {
            if alts.split('|').any(|a| a == *w) && go(rest, &words[1..], cap) {
                return true;
            }
        }
        optional && go(rest, words, cap)
    }
    let pat: Vec<&str> = template.split(' ').collect();
    let mut cap = Vec::new();
    go(&pat, words, &mut cap).then(|| cap.join(" "))
}

/// The question's words: normalized, without "sigma", "please", "usually" at the end and
/// "in general".
fn question_words(text: &str) -> Vec<String> {
    let n = normalize(text);
    let mut w: Vec<String> = n.split(' ').filter(|w| !w.is_empty()).map(String::from).collect();
    while w.first().is_some_and(|x| ["sigma", "hey", "please", "so", "and", "ok", "okay"].contains(&x.as_str())) {
        w.remove(0);
    }
    while w
        .last()
        .is_some_and(|x| ["please", "sigma", "usually", "normally", "generally", "typically"].contains(&x.as_str()))
    {
        w.pop();
    }
    if w.len() >= 2 && w[w.len() - 2] == "in" && w[w.len() - 1] == "general" {
        w.truncate(w.len() - 2);
    }
    w
}

fn with_article(w: &str) -> String {
    if w.starts_with(['a', 'e', 'i', 'o', 'u']) {
        format!("an {w}")
    } else {
        format!("a {w}")
    }
}

fn capitalize(w: &str) -> String {
    let mut c = w.chars();
    c.next().map(|f| f.to_uppercase().chain(c).collect()).unwrap_or_default()
}

fn list(items: &[String], conj: &str) -> String {
    match items.split_last() {
        Some((last, [])) => last.clone(),
        Some((last, init)) => format!("{} {conj} {last}", init.join(", ")),
        None => String::new(),
    }
}

fn names(found: &[(String, f32)], skip: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut keys: Vec<String> = Vec::new();
    for (n, _) in found {
        // "seats" and "seat", "floods" and "flood" say the same.
        let key = lemma_key(n);
        if n != skip && !keys.contains(&key) {
            out.push(n.clone());
            keys.push(key);
        }
        if out.len() >= LIST {
            break;
        }
    }
    out
}

fn cite(s: String) -> String {
    format!("{s} (from {SOURCE})")
}

/// A phrase with its last word singular, to tell repeats apart.
fn lemma_key(phrase: &str) -> String {
    let mut words: Vec<String> = phrase.split(' ').map(String::from).collect();
    if let Some(last) = words.last_mut() {
        if let Some(b) = wordnet().base_forms(last, Pos::Noun).into_iter().last() {
            *last = b;
        } else if let Some(s) = last.strip_suffix('s').filter(|s| s.len() > 2 && !s.ends_with('s')) {
            *last = s.to_string();
        }
    }
    words.join(" ")
}

/// Whether a word is a plural noun ("seats", "mice").
fn plural(w: &str) -> bool {
    let wn = wordnet();
    let bases = wn.base_forms(w, Pos::Noun);
    let other = bases.iter().any(|b| b != w);
    if w.len() > 3 && w.ends_with('s') && !w.ends_with("ss") && !w.ends_with("us") && !w.ends_with("is") {
        return other || !wn.has(w, Pos::Noun);
    }
    other && !wn.has(w, Pos::Noun)
}

/// How a thing is said in a list: with an article when it is a single countable-looking noun
/// phrase ("a pocket"), as it is otherwise ("seats", "dough", "cutting food").
fn thing(w: &str) -> String {
    let words: Vec<&str> = w.split(' ').collect();
    let last = words[words.len() - 1];
    let wn = wordnet();
    const PREPS: &[&str] = &["at", "in", "on", "of", "to", "for", "with", "by", "from", "into", "under"];
    let verbal = |x: &str| wn.has(x, Pos::Verb) && !wn.has(x, Pos::Noun) || x.ends_with("ing");
    let noun_phrase = words.len() <= 3 && (wn.has(last, Pos::Noun) || !wn.has(last, Pos::Verb)) && !verbal(words[0]);
    if !noun_phrase || plural(last) || DETERMINERS.contains(&words[0]) || PREPS.contains(&words[0]) {
        w.to_string()
    } else {
        with_article(w)
    }
}

/// The subject of an answer, singular: "a cat" when the question said "a cat" or "cats",
/// otherwise the word as said ("ice", "bread", "rain").
fn subj(phrase: &str, concept: &str) -> String {
    let words: Vec<&str> = phrase.split(' ').collect();
    let first = words.first().copied().unwrap_or("");
    let last = words.last().copied().unwrap_or("");
    if ["a", "an"].contains(&first) || plural(last) || concept != phrase.trim_start_matches("the ") {
        with_article(concept)
    } else {
        concept.to_string()
    }
}

/// "a poodle is a dog, which is an animal".
fn say_chain(chain: &[String]) -> String {
    let steps: Vec<String> = chain[1..].iter().map(|c| thing(c)).collect();
    format!("{} is {}", with_article(&chain[0]), steps.join(", which is "))
}

impl SigmaEngine {
    /// The installed common-sense store, if the user downloaded one.
    pub fn commonsense(&self) -> Option<&std::sync::Arc<Store>> {
        self.commonsense.as_ref()
    }

    /// Installs (or with `None` removes) the common-sense store. Told rules are matched again
    /// with its `IsA` links (see [`crate::told`]).
    pub fn set_commonsense(&mut self, store: Option<std::sync::Arc<Store>>) {
        self.commonsense = store.clone();
        self.told.set_background(store);
    }

    /// The concepts a told name stands for ("Rex is a dog." -> rex -> dog), or the concept the
    /// phrase itself names.
    fn cs_subjects(&self, cs: &Store, phrase: &str) -> Vec<(String, Option<String>)> {
        // A thing the user told about is what they mean ("Rex" the dog, not the word "rex").
        let name: String = phrase.split(' ').filter(|w| !DETERMINERS.contains(w)).collect::<Vec<_>>().join(" ");
        let told: Vec<(String, Option<String>)> = match self.told.display_of(&name) {
            Some(said) => self
                .told
                .kinds_of(&name)
                .into_iter()
                .filter(|k| *k != name)
                .filter_map(|k| cs.resolve(&k))
                .map(|c| (c, Some(said.clone())))
                .collect(),
            None => Vec::new(),
        };
        if !told.is_empty() {
            return told;
        }
        cs.resolve_all(phrase).into_iter().map(|c| (c, None)).collect()
    }

    /// Answers an everyday question from the common-sense store, or `None` when none is
    /// installed, the question is not one this reads, or the store knows nothing about it.
    /// See [`crate::commonsense`].
    pub fn answer_commonsense(&self, text: &str) -> Option<String> {
        let cs = self.commonsense.as_deref()?;
        let words = question_words(text);
        let w: Vec<&str> = words.iter().map(String::as_str).collect();
        if w.is_empty() {
            return None;
        }
        TEMPLATES.iter().find_map(|(t, ask)| {
            let phrase = match_template(t, &w)?;
            self.cs_answer(cs, *ask, &phrase)
        })
    }

    fn cs_answer(&self, cs: &Store, ask: Ask, phrase: &str) -> Option<String> {
        match ask {
            Ask::Can | Ask::Does | Ask::Is | Ask::Abilities | Ask::Wants | Ask::About | Ask::ToolFor => {
                self.cs_answer_for(cs, ask, phrase, None)
            }
            // The first spelling the store knows something about ("bake a cake", "bake cake").
            _ => cs.resolve_all(phrase).iter().find_map(|c| self.cs_answer_for(cs, ask, phrase, Some(c))),
        }
    }

    fn cs_answer_for(&self, cs: &Store, ask: Ask, phrase: &str, pick: Option<&str>) -> Option<String> {
        let first = phrase.split(' ').next().unwrap_or("");
        // "Where are my keys?", "is the door open?": about the user's own things.
        let personal = ["my", "our", "mine"].contains(&first);
        match ask {
            Ask::UsedFor => {
                let c = pick?.to_string();
                let uses = names(&cs.outgoing(&c, Rel::UsedFor), &c);
                let uses = if uses.is_empty() {
                    cs.out_inherited(&c, Rel::UsedFor, LIST).into_iter().map(|(u, _)| u).collect()
                } else {
                    uses
                };
                (!uses.is_empty())
                    .then(|| cite(format!("{} is used for {}.", capitalize(&subj(phrase, &c)), list(&uses, "and"))))
            }
            Ask::ToolFor => {
                let tasks = cs.resolve_all(phrase);
                let mut found: Vec<(String, f32)> = Vec::new();
                for t in &tasks {
                    found.extend(cs.incoming(t, Rel::UsedFor));
                }
                if found.is_empty() {
                    for t in &tasks {
                        found.extend(cs.incoming(t, Rel::CapableOf));
                    }
                }
                // "cut paper": also what is used for cutting at all.
                let verb = phrase.split(' ').next().unwrap_or("");
                if found.len() < LIST && verb != phrase {
                    let mut more: Vec<(String, f32)> = Vec::new();
                    for t in cs.resolve_all(verb) {
                        more.extend(cs.incoming(&t, Rel::UsedFor));
                    }
                    more.sort_by(|a, b| b.1.total_cmp(&a.1));
                    found.extend(more);
                }
                let tools = names(&found, phrase);
                let tools: Vec<String> = tools.iter().map(|t| thing(t)).collect();
                (!tools.is_empty()).then(|| cite(format!("To {phrase}, you can use {}.", list(&tools, "or"))))
            }
            Ask::Where => {
                if personal {
                    return None;
                }
                let c = pick?.to_string();
                let mut places = names(&cs.outgoing(&c, Rel::AtLocation), &c);
                if places.is_empty() {
                    places = cs.out_inherited(&c, Rel::AtLocation, LIST).into_iter().map(|(p, _)| p).collect();
                }
                let places: Vec<String> = places.iter().map(|p| place(p)).collect();
                (!places.is_empty()).then(|| {
                    cite(format!("{} is usually found {}.", capitalize(&subj(phrase, &c)), list(&places, "or")))
                })
            }
            Ask::Abilities => {
                let subjects = self.cs_subjects(cs, phrase);
                let (c, told) = subjects.first()?;
                let can = cs.out_inherited(c, Rel::CapableOf, LIST);
                if can.is_empty() {
                    return None;
                }
                let acts: Vec<String> = can.iter().map(|(a, _)| a.clone()).collect();
                let who = told.clone().unwrap_or_else(|| subj(phrase, c));
                let because =
                    told.as_ref().map_or(String::new(), |t| format!(" ({} is {})", capitalize(t), with_article(c)));
                Some(cite(format!("{} can {}{because}.", capitalize(&who), list(&acts, "and"))))
            }
            Ask::Can | Ask::Does => self.cs_polar_verb(cs, ask, phrase),
            Ask::Is => {
                if personal || SPECIFIC.contains(&first) {
                    return None;
                }
                self.cs_polar_is(cs, phrase)
            }
            Ask::MadeOf => {
                let c = pick?.to_string();
                let of = names(&cs.outgoing(&c, Rel::MadeOf), &c);
                (!of.is_empty())
                    .then(|| cite(format!("{} is made of {}.", capitalize(&subj(phrase, &c)), list(&of, "and"))))
            }
            Ask::Parts => {
                let c = pick?.to_string();
                let mut parts = names(&cs.outgoing(&c, Rel::HasA), &c);
                for (p, _) in cs.incoming(&c, Rel::PartOf) {
                    if parts.len() < LIST && !parts.contains(&p) {
                        parts.push(p);
                    }
                }
                let parts: Vec<String> = parts.iter().map(|p| thing(p)).collect();
                (!parts.is_empty())
                    .then(|| cite(format!("{} has {}.", capitalize(&subj(phrase, &c)), list(&parts, "and"))))
            }
            Ask::PartOf => {
                let c = pick?.to_string();
                let wholes: Vec<String> = names(&cs.outgoing(&c, Rel::PartOf), &c).iter().map(|p| thing(p)).collect();
                (!wholes.is_empty())
                    .then(|| cite(format!("{} is part of {}.", capitalize(&subj(phrase, &c)), list(&wholes, "or"))))
            }
            Ask::Causes => {
                let c = pick?.to_string();
                let causes = names(&cs.incoming(&c, Rel::Causes), &c);
                (!causes.is_empty())
                    .then(|| cite(format!("{} can be caused by {}.", capitalize(&c), list(&causes, "or"))))
            }
            Ask::Effects => {
                let c = pick?.to_string();
                let mut effects = names(&cs.outgoing(&c, Rel::Causes), &c);
                if effects.is_empty() {
                    effects = names(&cs.outgoing(&c, Rel::HasSubevent), &c);
                }
                (!effects.is_empty()).then(|| {
                    cite(if phrase.contains(' ') && wordnet().has(phrase.split(' ').next().unwrap_or(""), Pos::Verb) {
                        format!("If you {phrase}, it can lead to {}.", list(&effects, "or"))
                    } else {
                        format!("{} can lead to {}.", capitalize(&subj(phrase, &c)), list(&effects, "or"))
                    })
                })
            }
            Ask::Need => {
                let c = pick?.to_string();
                let need = names(&cs.outgoing(&c, Rel::HasPrerequisite), &c);
                (!need.is_empty()).then(|| cite(format!("To {phrase}, you need: {}.", list(&need, "and"))))
            }
            Ask::How => {
                let c = pick?.to_string();
                let first = names(&cs.outgoing(&c, Rel::HasFirstSubevent), &c);
                let steps = names(&cs.outgoing(&c, Rel::HasSubevent), &c);
                let last = names(&cs.outgoing(&c, Rel::HasLastSubevent), &c);
                let need = names(&cs.outgoing(&c, Rel::HasPrerequisite), &c);
                let mut parts = Vec::new();
                if let Some(f) = first.first() {
                    parts.push(format!("First you {f}."));
                }
                let steps: Vec<String> =
                    steps.into_iter().filter(|s| !first.contains(s) && !last.contains(s)).collect();
                if !steps.is_empty() {
                    parts.push(format!("It involves {}.", list(&steps, "and")));
                }
                if let Some(l) = last.first() {
                    parts.push(format!("Last you {l}."));
                }
                if !need.is_empty() {
                    parts.push(format!("You need {}.", list(&need, "and")));
                }
                (!parts.is_empty()).then(|| cite(format!("To {phrase}: {}", parts.join(" "))))
            }
            Ask::Why => {
                let c = pick?.to_string();
                let goals = names(&cs.outgoing(&c, Rel::MotivatedByGoal), &c);
                let goals = if goals.is_empty() { names(&cs.incoming(&c, Rel::CausesDesire), &c) } else { goals };
                (!goals.is_empty()).then(|| cite(format!("Reasons people {phrase}: {}.", list(&goals, "or"))))
            }
            Ask::Wants => {
                let subjects = self.cs_subjects(cs, phrase);
                let (c, told) = subjects.first()?;
                let wants: Vec<String> = cs.out_inherited(c, Rel::Desires, LIST).into_iter().map(|(d, _)| d).collect();
                let who = told.clone().unwrap_or_else(|| subj(phrase, c));
                (!wants.is_empty()).then(|| cite(format!("Things {who} wants: {}.", list(&wants, "and"))))
            }
            Ask::Opposite => {
                let c = pick?.to_string();
                let mut opp = names(&cs.outgoing(&c, Rel::Antonym), &c);
                if opp.is_empty() {
                    opp = names(&cs.incoming(&c, Rel::Antonym), &c);
                }
                (!opp.is_empty()).then(|| cite(format!("The opposite of {c} is {}.", list(&opp, "or"))))
            }
            Ask::Synonym => {
                let c = pick?.to_string();
                let mut syn = names(&cs.outgoing(&c, Rel::Synonym), &c);
                if syn.is_empty() {
                    syn = names(&cs.outgoing(&c, Rel::SimilarTo), &c);
                }
                (!syn.is_empty()).then(|| cite(format!("Other words for {c}: {}.", list(&syn, "and"))))
            }
            Ask::What => {
                // Names ("what is Paris?") are for the web, which says more.
                if phrase.split(' ').any(|w| !DETERMINERS.contains(&w) && wordnet().is_name(w)) {
                    return None;
                }
                let c = pick?.to_string();
                let mut out = Vec::new();
                let defined = names(&cs.outgoing(&c, Rel::DefinedAs), &c);
                let kinds: Vec<String> =
                    names(&cs.outgoing(&c, Rel::IsA), &c).into_iter().take(3).map(|k| thing(&k)).collect();
                if let Some(d) = defined.first() {
                    out.push(format!("{} is {d}.", capitalize(&subj(phrase, &c))));
                } else if !kinds.is_empty() {
                    out.push(format!("{} is {}.", capitalize(&subj(phrase, &c)), list(&kinds, "and")));
                } else {
                    return None;
                }
                let uses = names(&cs.outgoing(&c, Rel::UsedFor), &c);
                if !uses.is_empty() {
                    out.push(format!("It is used for {}.", list(&uses[..uses.len().min(3)], "and")));
                }
                Some(cite(out.join(" ")))
            }
            Ask::About => {
                let subjects = self.cs_subjects(cs, phrase);
                let (c, _) = subjects.first()?;
                let mut out = Vec::new();
                let a = capitalize(&subj(phrase, c));
                let take = |rel: Rel| -> Vec<String> { names(&cs.outgoing(c, rel), c).into_iter().take(3).collect() };
                let kinds: Vec<String> = take(Rel::IsA).iter().map(|k| thing(k)).collect();
                if !kinds.is_empty() {
                    out.push(format!("{a} is {}.", list(&kinds, "and")));
                }
                let uses = take(Rel::UsedFor);
                if !uses.is_empty() {
                    out.push(format!("It is used for {}.", list(&uses, "and")));
                }
                let can = take(Rel::CapableOf);
                if !can.is_empty() {
                    out.push(format!("It can {}.", list(&can, "and")));
                }
                let props = take(Rel::HasProperty);
                if !props.is_empty() {
                    out.push(format!("It is {}.", list(&props, "and")));
                }
                let at: Vec<String> = take(Rel::AtLocation).iter().map(|p| place(p)).collect();
                if !at.is_empty() {
                    out.push(format!("It is found {}.", list(&at, "or")));
                }
                let has: Vec<String> = take(Rel::HasA).iter().map(|p| thing(p)).collect();
                if !has.is_empty() {
                    out.push(format!("It has {}.", list(&has, "and")));
                }
                (!out.is_empty()).then(|| cite(out.join(" ")))
            }
        }
    }

    /// "Can a poodle bark?", "do birds fly?", "do cats like milk?", "can Rex bark?".
    fn cs_polar_verb(&self, cs: &Store, ask: Ask, phrase: &str) -> Option<String> {
        let words: Vec<&str> = phrase.split(' ').collect();
        // The subject is the longest leading phrase that names a concept or a told thing.
        for split in (1..words.len()).rev() {
            let (subject, rest) = (words[..split].join(" "), words[split..].join(" "));
            let subjects = self.cs_subjects(cs, &subject);
            if subjects.is_empty() {
                continue;
            }
            let rest_words: Vec<&str> = rest.split(' ').collect();
            // "like X", "want X", "enjoy X": desires.
            let (rel, neg, act, like) = match rest_words.as_slice() {
                [v, obj @ ..] if !obj.is_empty() && ["like", "want", "enjoy", "love"].contains(v) => {
                    (Rel::Desires, Rel::NotDesires, obj.join(" "), *v)
                }
                _ => (Rel::CapableOf, Rel::NotCapableOf, rest.clone(), ""),
            };
            let acts = candidates(&act);
            for (c, told) in &subjects {
                let said = subject.clone();
                let because = |chain: &[String]| -> String {
                    let mut why = Vec::new();
                    if let Some(t) = told {
                        why.push(format!("{} is {}", capitalize(t), with_article(c)));
                    }
                    if chain.len() > 1 {
                        why.push(say_chain(chain));
                    }
                    why.into_iter().chain(std::iter::once(String::new())).collect::<Vec<_>>().join(", and ")
                };
                for a in &acts {
                    if !cs.has(a) {
                        continue;
                    }
                    let Some((holds, chain)) = cs.inherited_either(c, rel, neg, a) else { continue };
                    if !holds {
                        let holder = chain.last().unwrap();
                        let reason = because(&chain);
                        let verb = if rel == Rel::Desires { format!("does not {like}") } else { "cannot".into() };
                        return Some(cite(format!(
                            "No. {}",
                            capitalize(&format!("{reason}{} {verb} {a}.", with_article(holder)))
                        )));
                    }
                    {
                        let holder = chain.last().unwrap();
                        if told.is_none() && chain.len() == 1 {
                            return Some(cite(format!(
                                "Yes, {said} {}.",
                                if ask == Ask::Can { "can" } else { aux_for(&said) }
                            )));
                        }
                        let reason = because(&chain);
                        let verb = if rel == Rel::Desires { format!("{like}s") } else { "can".into() };
                        return Some(cite(format!(
                            "Yes. {}",
                            capitalize(&format!("{reason}{} {verb} {a}.", with_article(holder)))
                        )));
                    }
                }
            }
            // The store says nothing about this reading: a shorter subject may be the one meant
            // ("can a cat walk on a fence?" is about a cat, not a catwalk).
        }
        None
    }

    /// "Is a tomato a fruit?", "is ice cold?", "are lemons sour?".
    fn cs_polar_is(&self, cs: &Store, phrase: &str) -> Option<String> {
        let words: Vec<&str> = phrase.split(' ').collect();
        for split in (1..words.len()).rev() {
            let (subject, rest) = (words[..split].join(" "), words[split..].join(" "));
            let subjects = self.cs_subjects(cs, &subject);
            if subjects.is_empty() {
                continue;
            }
            let rest = rest.strip_prefix("a kind of ").or_else(|| rest.strip_prefix("a type of ")).unwrap_or(&rest);
            let rest = rest.strip_prefix("kind of ").or_else(|| rest.strip_prefix("type of ")).unwrap_or(rest);
            let target = candidates(rest);
            for (c, told) in &subjects {
                let lead =
                    told.as_ref().map_or(String::new(), |t| format!("{} is {}, and ", capitalize(t), with_article(c)));
                for t in &target {
                    if !cs.has(t) {
                        continue;
                    }
                    if let Some(chain) = cs.is_a(c, t) {
                        return Some(cite(if chain.len() == 2 && told.is_none() {
                            format!("Yes, {} is {}.", subj(&subject, c), thing(t))
                        } else if chain.len() == 2 {
                            format!("Yes. {}.", capitalize(&format!("{lead}{} is {}", with_article(c), thing(t))))
                        } else {
                            format!("Yes. {}.", capitalize(&format!("{lead}{}", say_chain(&chain))))
                        }));
                    }
                    if let Some((false, chain)) = cs.inherited_either(c, Rel::HasProperty, Rel::NotHasProperty, t) {
                        let holder = chain.last().unwrap();
                        let via = if chain.len() > 1 { format!("{}, and ", say_chain(&chain)) } else { String::new() };
                        return Some(cite(format!(
                            "No. {}.",
                            capitalize(&format!("{lead}{via}{} is not {t}", with_article(holder)))
                        )));
                    }
                    if let Some((true, chain)) = cs.inherited_either(c, Rel::HasProperty, Rel::NotHasProperty, t) {
                        let holder = chain.last().unwrap();
                        if chain.len() == 1 && told.is_none() {
                            return Some(cite(format!("Yes, {} is {t}.", subj(&subject, c))));
                        }
                        let via = if chain.len() > 1 { format!("{}, and ", say_chain(&chain)) } else { String::new() };
                        return Some(cite(format!(
                            "Yes. {}",
                            capitalize(&format!("{lead}{via}{} is {t}.", with_article(holder)))
                        )));
                    }
                    // An opposite property: "is ice hot?" -> ice is cold.
                    for (o, _) in cs.outgoing(t, Rel::Antonym).into_iter().chain(cs.incoming(t, Rel::Antonym)).take(8) {
                        if cs.weight(c, Rel::HasProperty, &o).is_some() {
                            return Some(cite(format!("No, {} is {o}.", subj(&subject, c))));
                        }
                    }
                }
            }
            // Nothing about this reading: try a shorter subject.
        }
        None
    }
}

/// "do" or "does" for a subject as said ("dogs" -> do, "a dog" -> does).
fn aux_for(subject: &str) -> &'static str {
    let last = subject.rsplit(' ').next().unwrap_or("");
    if subject.starts_with("a ") || subject.starts_with("an ") || !last.ends_with('s') {
        "does"
    } else {
        "do"
    }
}

/// How a location is said: "kitchen" -> "in a kitchen".
fn place(p: &str) -> String {
    const ON: &[&str] = &["table", "desk", "shelf", "floor", "wall", "roof", "counter", "bed", "ground", "beach"];
    const PREPS: &[&str] = &["at", "in", "on", "under", "near", "inside", "by", "behind"];
    if PREPS.contains(&p.split(' ').next().unwrap_or("")) {
        return p.to_string();
    }
    let prep = if ON.contains(&p) { "on" } else { "in" };
    format!("{prep} {}", thing(p))
}
