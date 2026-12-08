//! Sigma's backups: the actuator behind the `files.backup` and `files.undo_backup` actions
//! (see `sigma_core::files`).
//!
//! A [`BackupPlan`] names the folders (or single files) to back up and the folder to back them
//! up to. The plan stays on this device: it is the user's own paths, so it is never part of an
//! action name, a skill, an episode or synced state.
//!
//! [`back_up`] copies every source into `<destination>/Sigma Backup/<source name>/`:
//!
//! * **Incremental.** A file whose size and modification time match its copy is skipped. New
//!   files are copied; changed ones replace their copy. Copies keep the original's
//!   modification time, so the next run can tell them apart.
//! * **Nothing is lost.** The sources are only read. A copy that a changed file replaces is
//!   first moved to `Sigma Backup/.sigma/versions/<run>/`, and files deleted from a source are
//!   left in the backup. A copy is written to a `.sigma-partial` file and renamed into place,
//!   so an interrupted run never leaves a half-written copy under a real name.
//! * **Undoable.** Every run appends what it added and replaced to its journal,
//!   `Sigma Backup/.sigma/runs/<run>.log`, as it goes, so even an interrupted run can be
//!   reversed. [`undo_last_backup`] reverses the newest run not yet undone: it removes the
//!   copies the run added and moves the versions it replaced back. It touches nothing outside
//!   `Sigma Backup`.
//! * **Checked.** A copy that fails (a file another program has locked, say) is tried once
//!   more after a moment. Afterwards [`verify`] walks the sources again and checks that every
//!   file has an up-to-date copy, so a backup that missed something says so.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Component, Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// How long a failed copy waits before its second try.
const RETRY_PAUSE: Duration = Duration::from_millis(300);
/// The folder a backup goes into, inside the plan's destination.
pub const ROOT_DIR: &str = "Sigma Backup";
/// Sigma's own bookkeeping inside [`ROOT_DIR`]: journals and replaced versions.
const META_DIR: &str = ".sigma";
/// Suffix of a copy that is still being written.
const PARTIAL: &str = ".sigma-partial";
/// Modification times this close count as equal (FAT and exFAT keep two-second times).
const MTIME_SLACK: Duration = Duration::from_secs(2);

/// What to back up, and where to.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct BackupPlan {
    /// Folders or single files, each backed up under its own name.
    pub sources: Vec<PathBuf>,
    /// The folder (a drive, a NAS share…) that receives `Sigma Backup`.
    pub destination: PathBuf,
}

impl BackupPlan {
    /// Reads a plan saved by [`save`](Self::save). `Ok(None)`: there is none yet.
    pub fn load(path: &Path) -> Result<Option<Self>, String> {
        let text = match fs::read_to_string(path) {
            Ok(t) => t,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(format!("could not read the backup plan: {e}")),
        };
        let mut plan = BackupPlan::default();
        for line in text.lines() {
            match line.split_once('\t') {
                Some(("from", p)) => plan.sources.push(p.into()),
                Some(("to", p)) => plan.destination = p.into(),
                _ => {}
            }
        }
        Ok(Some(plan))
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        let mut text = String::new();
        for s in &self.sources {
            text += &format!("from\t{}\n", one_line(s)?);
        }
        text += &format!("to\t{}\n", one_line(&self.destination)?);
        let tmp = path.with_extension("tmp");
        fs::write(&tmp, text)
            .and_then(|_| fs::rename(&tmp, path))
            .map_err(|e| format!("could not save the backup plan: {e}"))
    }

    /// Checks the plan before it is saved or run, in words for the user.
    pub fn validate(&self) -> Result<(), String> {
        if self.sources.is_empty() {
            return Err("choose at least one folder to back up".into());
        }
        if self.destination.as_os_str().is_empty() {
            return Err("choose where to back up to".into());
        }
        for p in self.sources.iter().chain([&self.destination]) {
            if !p.is_absolute() {
                return Err(format!("{} is not a full path", p.display()));
            }
            one_line(p)?;
        }
        let root = self.destination.join(ROOT_DIR);
        for s in &self.sources {
            if s.starts_with(&root) {
                return Err(format!("{} is inside the backup itself", s.display()));
            }
        }
        Ok(())
    }

    /// The plan in plain words, for the confirmation prompt.
    pub fn describe(&self) -> String {
        let names: Vec<String> = self.sources.iter().map(|s| s.display().to_string()).collect();
        format!("back up {} to {}", names.join(", "), self.destination.join(ROOT_DIR).display())
    }
}

fn one_line(p: &Path) -> Result<&str, String> {
    p.to_str()
        .filter(|s| !s.contains(['\n', '\r', '\t']))
        .ok_or_else(|| format!("{} has characters a backup plan cannot hold", p.display()))
}

/// What one backup run did.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BackupSummary {
    pub run: String,
    /// New copies.
    pub added: usize,
    /// Copies that replaced an older version (kept under `.sigma/versions/<run>`).
    pub replaced: usize,
    /// Files whose copy was already up to date.
    pub unchanged: usize,
    /// Bytes copied.
    pub bytes: u64,
    /// Files or folders that could not be backed up, with why.
    pub failed: Vec<(PathBuf, String)>,
    pub root: PathBuf,
}

impl BackupSummary {
    /// One sentence for the user.
    pub fn message(&self) -> String {
        let mut m = if self.added + self.replaced == 0 {
            format!("Everything was already backed up ({} files) in {}", self.unchanged, self.root.display())
        } else {
            format!(
                "Backed up {} new and {} changed files ({}) to {}; {} were already up to date",
                self.added,
                self.replaced,
                human_bytes(self.bytes),
                self.root.display(),
                self.unchanged
            )
        };
        if let Some((p, why)) = self.failed.first() {
            m += &format!(". {} could not be backed up, for example {}: {why}", self.failed.len(), p.display());
        }
        m + "."
    }
}

fn human_bytes(b: u64) -> String {
    const UNITS: [&str; 5] = ["bytes", "KB", "MB", "GB", "TB"];
    let (mut v, mut u) = (b as f64, 0);
    while v >= 1024.0 && u + 1 < UNITS.len() {
        v /= 1024.0;
        u += 1;
    }
    if u == 0 {
        format!("{b} bytes")
    } else {
        format!("{v:.1} {}", UNITS[u])
    }
}

/// What [`undo_last_backup`] did.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct UndoSummary {
    pub run: String,
    /// Copies the run added, now removed.
    pub removed: usize,
    /// Older versions the run replaced, now back in place.
    pub restored: usize,
    pub failed: Vec<(PathBuf, String)>,
}

impl UndoSummary {
    pub fn message(&self) -> String {
        let mut m = format!(
            "Undid the backup: removed {} new copies and put back {} older versions",
            self.removed, self.restored
        );
        if let Some((p, why)) = self.failed.first() {
            m += &format!(". {} could not be undone, for example {}: {why}", self.failed.len(), p.display());
        }
        m + "."
    }
}

/// Runs `plan` (see the crate docs). Fails only when nothing could be backed up at all:
/// a bad plan, a missing destination, or no source there.
pub fn back_up(plan: &BackupPlan) -> Result<BackupSummary, String> {
    plan.validate()?;
    if !plan.destination.is_dir() {
        return Err(format!("{} is not there. Is the drive connected?", plan.destination.display()));
    }
    let root = plan.destination.join(ROOT_DIR);
    let canonical_root = {
        fs::create_dir_all(root.join(META_DIR).join("runs"))
            .map_err(|e| format!("could not create {}: {e}", root.display()))?;
        fs::canonicalize(&root).map_err(|e| format!("could not open {}: {e}", root.display()))?
    };
    let present: Vec<&PathBuf> = plan.sources.iter().filter(|s| s.exists()).collect();
    if present.is_empty() {
        return Err("none of the folders to back up are there".into());
    }
    let run = new_run_id(&root);
    let mut journal = Journal::create(&root, &run)?;
    let mut summary = BackupSummary { run: run.clone(), root: root.clone(), ..Default::default() };
    for s in &plan.sources {
        if !s.exists() {
            summary.failed.push((s.clone(), "it is not there".into()));
        }
    }
    let mut copier = Copier {
        root: &root,
        canonical_root: &canonical_root,
        run: &run,
        journal: &mut journal,
        summary: &mut summary,
    };
    for (label, source) in labels(&plan.sources).into_iter().zip(&plan.sources) {
        if source.exists() {
            copier.walk(source, &[label]);
        }
    }
    // Only a marker for people reading the journal: the copies are in place either way.
    let _ = journal.line("done");
    Ok(summary)
}

/// Checks the backup `summary` made of `plan`: every file in the sources (the ones that were
/// there) has a copy of the same size and modification time. Returns the files that do not,
/// with why, leaving out the ones `summary` already lists as failed.
pub fn verify(plan: &BackupPlan, summary: &BackupSummary) -> Vec<(PathBuf, String)> {
    let canonical_root = fs::canonicalize(&summary.root).ok();
    let mut problems = Vec::new();
    for (label, source) in labels(&plan.sources).into_iter().zip(&plan.sources) {
        if source.exists() {
            check_copies(source, &summary.root.join(&label), canonical_root.as_deref(), &mut problems);
        }
    }
    problems.retain(|(p, _)| !summary.failed.iter().any(|(f, _)| p.starts_with(f)));
    problems
}

fn check_copies(src: &Path, copy: &Path, canonical_root: Option<&Path>, problems: &mut Vec<(PathBuf, String)>) {
    let Ok(meta) = fs::symlink_metadata(src) else { return };
    if meta.file_type().is_symlink() {
        return;
    }
    if meta.is_dir() {
        if canonical_root.is_some_and(|r| fs::canonicalize(src).is_ok_and(|c| c.starts_with(r))) {
            return;
        }
        let Ok(entries) = fs::read_dir(src) else { return };
        for child in entries.filter_map(|e| e.ok().map(|e| e.path())) {
            let Some(name) = child.file_name().and_then(|n| n.to_str()) else { continue };
            if name.ends_with(PARTIAL) || name.contains(['\n', '\r']) {
                continue;
            }
            check_copies(&child, &copy.join(name), canonical_root, problems);
        }
    } else if meta.is_file() {
        match fs::metadata(copy) {
            Err(_) => problems.push((src.to_path_buf(), "it has no copy in the backup".into())),
            Ok(c) if c.len() != meta.len() || !same_time(c.modified().ok(), meta.modified().ok()) => {
                problems.push((src.to_path_buf(), "its copy differs (it may have changed during the backup)".into()))
            }
            Ok(_) => {}
        }
    }
}

/// A name for each source inside the backup: its own name, numbered when two share one.
fn labels(sources: &[PathBuf]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for s in sources {
        let base = s.file_name().and_then(|n| n.to_str()).map(str::to_string).unwrap_or_else(|| {
            // A drive root (`C:\`) or `/`: name it after the drive.
            let d: String = s.to_string_lossy().chars().filter(|c| c.is_alphanumeric()).collect();
            if d.is_empty() {
                "root".into()
            } else {
                d
            }
        });
        let mut label = base.clone();
        let mut n = 2;
        while out.iter().any(|l| l.eq_ignore_ascii_case(&label)) || label == META_DIR {
            label = format!("{base} ({n})");
            n += 1;
        }
        out.push(label);
    }
    out
}

fn new_run_id(root: &Path) -> String {
    let ms = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis());
    let mut id = format!("{ms:015}");
    let mut n = 1;
    while root.join(META_DIR).join("runs").join(format!("{id}.log")).exists() {
        id = format!("{ms:015}-{n}");
        n += 1;
    }
    id
}

/// Where a run's log sorts among the others: by its millisecond, then by the number a later run
/// in the same millisecond gets (`ms-1`, `ms-2`, …; see [`new_run_id`]). Sorting the names as
/// text put `ms-1` before `ms` (`-` comes before `.`) and `ms-10` before `ms-9`, so undo could
/// pick an older run than the newest.
fn run_order(log: &Path) -> (u128, u64, PathBuf) {
    let stem = log.file_stem().and_then(|s| s.to_str()).unwrap_or_default();
    let (ms, n) = stem.split_once('-').unwrap_or((stem, "0"));
    (ms.parse().unwrap_or(0), n.parse().unwrap_or(0), log.to_path_buf())
}

struct Copier<'a> {
    root: &'a Path,
    canonical_root: &'a Path,
    run: &'a str,
    journal: &'a mut Journal,
    summary: &'a mut BackupSummary,
}

impl Copier<'_> {
    fn fail(&mut self, p: &Path, why: impl ToString) {
        self.summary.failed.push((p.to_path_buf(), why.to_string()));
    }

    /// Backs up `src` as `rel` (path components inside the backup root).
    fn walk(&mut self, src: &Path, rel: &[String]) {
        let meta = match fs::symlink_metadata(src) {
            Ok(m) => m,
            Err(e) => return self.fail(src, e),
        };
        // Links are not followed: they could lead out of the folder or round in a loop.
        if meta.file_type().is_symlink() {
            return;
        }
        if meta.is_dir() {
            // A destination inside a source: the backup is not backed up into itself.
            if fs::canonicalize(src).is_ok_and(|c| c.starts_with(self.canonical_root)) {
                return;
            }
            let entries = match fs::read_dir(src) {
                Ok(e) => e,
                Err(e) => return self.fail(src, e),
            };
            let mut children: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|e| e.path())).collect();
            children.sort();
            for child in children {
                let Some(name) = child.file_name().and_then(|n| n.to_str()).filter(|n| !n.contains(['\n', '\r']))
                else {
                    self.fail(&child, "its name cannot be stored in the backup journal");
                    continue;
                };
                if name.ends_with(PARTIAL) {
                    continue;
                }
                let mut r = rel.to_vec();
                r.push(name.to_string());
                self.walk(&child, &r);
            }
        } else if meta.is_file() {
            if let Err(e) = self.copy_file(src, &meta, rel) {
                self.fail(src, e);
            }
        }
    }

    fn copy_file(&mut self, src: &Path, meta: &fs::Metadata, rel: &[String]) -> io::Result<()> {
        let target = join(self.root, rel);
        let existing = fs::metadata(&target).ok();
        if let Some(old) = &existing {
            if old.is_file() && old.len() == meta.len() && same_time(old.modified().ok(), meta.modified().ok()) {
                self.summary.unchanged += 1;
                return Ok(());
            }
            if !old.is_file() {
                return Err(io::Error::other("a folder with its name is in the way in the backup"));
            }
        }
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut partial = target.clone().into_os_string();
        partial.push(PARTIAL);
        let partial = PathBuf::from(partial);
        let copy_once = || {
            let bytes = fs::copy(src, &partial)?;
            if let Ok(t) = meta.modified() {
                File::options().write(true).open(&partial)?.set_modified(t)?;
            }
            Ok::<u64, io::Error>(bytes)
        };
        // A file another program has open can fail once and copy a moment later.
        let copied = copy_once().or_else(|_| {
            let _ = fs::remove_file(&partial);
            std::thread::sleep(RETRY_PAUSE);
            copy_once()
        });
        let bytes = match copied {
            Ok(b) => b,
            Err(e) => {
                let _ = fs::remove_file(&partial);
                return Err(e);
            }
        };
        let key = rel.join("/");
        if existing.is_some() {
            // Keep the older copy first: undo puts it back.
            let version = join(&self.root.join(META_DIR).join("versions").join(self.run), rel);
            if let Some(parent) = version.parent() {
                fs::create_dir_all(parent)?;
            }
            if let Err(e) = fs::rename(&target, &version) {
                let _ = fs::remove_file(&partial);
                return Err(e);
            }
            self.journal.line(&format!("replaced\t{key}")).map_err(io::Error::other)?;
            fs::rename(&partial, &target)?;
            self.summary.replaced += 1;
        } else {
            self.journal.line(&format!("added\t{key}")).map_err(io::Error::other)?;
            fs::rename(&partial, &target)?;
            self.summary.added += 1;
        }
        self.summary.bytes += bytes;
        Ok(())
    }
}

fn same_time(a: Option<SystemTime>, b: Option<SystemTime>) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => a.duration_since(b).or_else(|_| b.duration_since(a)).is_ok_and(|d| d <= MTIME_SLACK),
        _ => false,
    }
}

/// `base` joined with path components (from the walk, or checked by [`safe_rel`]).
fn join(base: &Path, rel: &[impl AsRef<str>]) -> PathBuf {
    let mut p = base.to_path_buf();
    for c in rel {
        p.push(c.as_ref());
    }
    p
}

/// A journal entry's path components, or `None` if any could climb out of the backup.
fn safe_rel(key: &str) -> Option<Vec<&str>> {
    let parts: Vec<&str> = key.split('/').collect();
    let ok = parts.iter().all(|c| {
        let mut comps = Path::new(c).components();
        matches!((comps.next(), comps.next()), (Some(Component::Normal(_)), None))
    });
    (ok && !parts.is_empty() && parts[0] != META_DIR).then_some(parts)
}

/// An append-only run journal: written line by line as the run goes.
struct Journal {
    file: File,
}

impl Journal {
    fn create(root: &Path, run: &str) -> Result<Self, String> {
        let path = root.join(META_DIR).join("runs").join(format!("{run}.log"));
        let file = OpenOptions::new()
            .create_new(true)
            .append(true)
            .open(&path)
            .map_err(|e| format!("could not start the backup journal: {e}"))?;
        Ok(Self { file })
    }

    fn line(&mut self, line: &str) -> Result<(), String> {
        writeln!(self.file, "{line}")
            .and_then(|_| self.file.sync_data())
            .map_err(|e| format!("could not write the backup journal: {e}"))
    }
}

/// Reverses the newest backup run in `<destination>/Sigma Backup` that is not undone yet.
pub fn undo_last_backup(destination: &Path) -> Result<UndoSummary, String> {
    let root = destination.join(ROOT_DIR);
    let runs = root.join(META_DIR).join("runs");
    let mut logs: Vec<PathBuf> = fs::read_dir(&runs)
        .map_err(|_| "there is no backup to undo".to_string())?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "log"))
        .collect();
    logs.sort_by_key(|p| run_order(p));
    let (log, text) = logs
        .iter()
        .rev()
        .filter_map(|p| Some((p, fs::read_to_string(p).ok()?)))
        .find(|(_, t)| !t.lines().any(|l| l == "undone"))
        .ok_or("there is no backup to undo")?;
    let run = log.file_stem().and_then(|s| s.to_str()).unwrap_or_default().to_string();
    let versions = root.join(META_DIR).join("versions").join(&run);
    let mut summary = UndoSummary { run: run.clone(), ..Default::default() };
    let mut touched_dirs: Vec<PathBuf> = Vec::new();
    // Newest entries first, the reverse of how they were made.
    for line in text.lines().rev() {
        let Some((kind, key)) = line.split_once('\t') else { continue };
        let Some(rel) = safe_rel(key) else { continue };
        let target = join(&root, &rel);
        let result = match kind {
            "added" => match fs::remove_file(&target) {
                Err(e) if e.kind() != io::ErrorKind::NotFound => Err(e),
                _ => {
                    summary.removed += 1;
                    Ok(())
                }
            },
            "replaced" => {
                let version = join(&versions, &rel);
                if !version.is_file() {
                    Err(io::Error::other("the older version is gone"))
                } else {
                    match fs::remove_file(&target) {
                        Err(e) if e.kind() != io::ErrorKind::NotFound => Err(e),
                        _ => fs::rename(&version, &target).map(|_| summary.restored += 1),
                    }
                }
            }
            _ => continue,
        };
        if let Err(e) = result {
            summary.failed.push((target.clone(), e.to_string()));
        }
        if let Some(parent) = target.parent() {
            touched_dirs.push(parent.to_path_buf());
        }
    }
    // Folders the run created and left empty go too; nothing else is removed.
    touched_dirs.sort();
    touched_dirs.dedup();
    for dir in touched_dirs.iter().rev() {
        prune_empty(dir, &root);
    }
    if summary.failed.is_empty() {
        let _ = remove_empty_tree(&versions);
    }
    OpenOptions::new()
        .append(true)
        .open(log)
        .and_then(|mut f| writeln!(f, "undone"))
        .map_err(|e| format!("undid the backup, but could not record it: {e}"))?;
    Ok(summary)
}

/// Removes `dir` and its parents up to (not including) `stop` while they are empty.
fn prune_empty(dir: &Path, stop: &Path) {
    let mut d = dir;
    while d != stop && d.starts_with(stop) {
        if fs::remove_dir(d).is_err() {
            break;
        }
        match d.parent() {
            Some(p) => d = p,
            None => break,
        }
    }
}

/// Removes a tree of folders that holds no files.
fn remove_empty_tree(dir: &Path) -> io::Result<()> {
    for e in fs::read_dir(dir)? {
        let p = e?.path();
        if p.is_dir() {
            remove_empty_tree(&p)?;
        }
    }
    fs::remove_dir(dir)
}

#[cfg(test)]
mod tests;
