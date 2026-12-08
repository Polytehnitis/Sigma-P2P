//! Writing, assessing and profiling code, without a language model.
//!
//! Sigma knows five languages here: Python, Rust, C, C++ and Dart. What it does with them is
//! grounded in two things it can check, never in guesses:
//!
//! * **Writing** ([`write`]). Sigma does not invent programs. It has its own small, tested
//!   programs for common tasks ([`code_recipes`](self) : reading and writing files, counting lines
//!   and words, sorting, summing, primes, Fibonacci, command-line arguments, asking the user),
//!   and, when the user built a documentation pack ([`crate::docs`]), the documentation's own
//!   code examples (the Rust book's listings, dart.dev's snippets, the Python docs' sessions,
//!   cppreference's example programs), found by the words of the task. A doc example is made
//!   into a whole program in the ways that language allows (as it is, inside a `main`, or with an
//!   empty `main` after it) and each way is compiled, on all cores; the first that the real
//!   compiler accepts is the answer, and the answer says where it came from and how it was
//!   checked. When nothing fits, Sigma says so and offers only a compiling skeleton.
//! * **Assessing** ([`assess`]). The language's own tools, where they are installed, run on all
//!   cores: Python's compiler and `ruff` (or `pyflakes`); `cargo clippy`/`cargo check`, or
//!   `clippy-driver`/`rustc` for a single file; `gcc`/`clang` (or MSVC's `cl`) with warnings
//!   on, and `cppcheck`; `dart analyze`. Their diagnostics are read into one list, with Sigma's
//!   own checks: rules that the documentation states (a bare `except:`, `gets`, `strcpy`,
//!   `using namespace std;` in a header, `.unwrap()`), each pointing to the documentation's
//!   topic when the pack has it, and every name the code uses that the pack's documentation
//!   marks deprecated or removed. With tests, the project's tests run too (`pytest` or
//!   `unittest`, `cargo test`, `dart test`).
//! * **Profiling** ([`profile`]). The program is built optimized (`rustc -O`, `cargo build
//!   --release`, `-O2`, `dart compile exe`), run several times with a time limit, and timed:
//!   wall time (fastest, median, mean, slowest) and peak memory. Python programs are also run
//!   once under `cProfile`, and the functions that took the most time are listed.
//!
//! Running a compiler or the user's program is a side effect, so none of this is part of
//! [`SigmaEngine::answer_text`](crate::SigmaEngine::answer_text), which remote chats reach: the
//! app's own chat and the daemon's console call [`respond`] for requests their user typed.

use crate::docs::{self, Store};
use rayon::prelude::*;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant};

#[path = "code_recipes.rs"]
mod recipes;
pub use recipes::{Recipe, RECIPES};

/// Time limit for one compile check of written code.
const CHECK_TIMEOUT: Duration = Duration::from_secs(60);
/// Time limit for a linter, compiler or test run while assessing.
const TOOL_TIMEOUT: Duration = Duration::from_secs(600);
/// Most bytes of a process's output kept.
const MAX_OUTPUT: usize = 1 << 20;
/// Most files assessed in one folder.
const MAX_FILES: usize = 200;
/// Most diagnostics listed in a report.
const MAX_LISTED: usize = 40;

// ---------------------------------------------------------------------------------------
// Languages

/// A language Sigma can write, assess and profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Lang {
    Python,
    Rust,
    C,
    Cpp,
    Dart,
}

impl Lang {
    pub const ALL: [Lang; 5] = [Lang::Python, Lang::Rust, Lang::C, Lang::Cpp, Lang::Dart];

    /// As people write it: "Python", "C++".
    pub fn name(self) -> &'static str {
        match self {
            Lang::Python => "Python",
            Lang::Rust => "Rust",
            Lang::C => "C",
            Lang::Cpp => "C++",
            Lang::Dart => "Dart",
        }
    }

    /// As the documentation pack names it ("c++").
    pub fn doc_lang(self) -> &'static str {
        match self {
            Lang::Python => "python",
            Lang::Rust => "rust",
            Lang::C => "c",
            Lang::Cpp => "c++",
            Lang::Dart => "dart",
        }
    }

    /// A source file's extension.
    pub fn ext(self) -> &'static str {
        match self {
            Lang::Python => "py",
            Lang::Rust => "rs",
            Lang::C => "c",
            Lang::Cpp => "cpp",
            Lang::Dart => "dart",
        }
    }

    fn index(self) -> usize {
        Lang::ALL.iter().position(|l| *l == self).unwrap_or(0)
    }

    /// The language a word names ("python", "c++", "cpp", "rust", "dart", "c").
    pub fn from_word(w: &str) -> Option<Lang> {
        Some(match w.to_ascii_lowercase().as_str() {
            "python" | "python3" | "py" => Lang::Python,
            "rust" | "rs" => Lang::Rust,
            "c" => Lang::C,
            "c++" | "cpp" | "cplusplus" | "cxx" => Lang::Cpp,
            "dart" => Lang::Dart,
            _ => return None,
        })
    }

    /// The language of a source file, by its extension.
    pub fn from_path(path: &Path) -> Option<Lang> {
        let ext = path.extension()?.to_str()?.to_ascii_lowercase();
        Some(match ext.as_str() {
            "py" | "pyw" => Lang::Python,
            "rs" => Lang::Rust,
            "c" => Lang::C,
            // A header could be either; C++ reads both.
            "h" | "cpp" | "cc" | "cxx" | "hpp" | "hh" | "hxx" | "c++" => Lang::Cpp,
            "dart" => Lang::Dart,
            _ => return None,
        })
    }

    /// Where a line comment starts.
    fn comment(self) -> &'static str {
        if self == Lang::Python {
            "#"
        } else {
            "//"
        }
    }
}

// ---------------------------------------------------------------------------------------
// Running tools

/// What a process did.
#[derive(Clone, Debug, Default)]
pub struct Ran {
    /// Its exit code; `None` when it was killed (or timed out).
    pub status: Option<i32>,
    pub stdout: String,
    pub stderr: String,
    pub wall: Duration,
    pub timed_out: bool,
    /// Its peak resident memory, in KiB, where the system reports it.
    pub peak_kib: Option<u64>,
}

impl Ran {
    pub fn ok(&self) -> bool {
        self.status == Some(0) && !self.timed_out
    }

    /// Its output and errors together.
    fn all(&self) -> String {
        format!("{}{}", self.stdout, self.stderr)
    }
}

fn drain(mut r: impl Read + Send + 'static) -> std::thread::JoinHandle<String> {
    std::thread::spawn(move || {
        let mut buf = Vec::new();
        let mut chunk = [0u8; 8192];
        loop {
            match r.read(&mut chunk) {
                Ok(0) | Err(_) => break,
                Ok(n) if buf.len() < MAX_OUTPUT => buf.extend_from_slice(&chunk[..n]),
                // Keep reading so the process does not block on a full pipe.
                Ok(_) => {}
            }
        }
        String::from_utf8_lossy(&buf).into_owned()
    })
}

/// Runs a command with no input, collecting its output, and kills it after `timeout`.
pub fn run(cmd: &mut Command, timeout: Duration) -> std::io::Result<Ran> {
    cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
    let start = Instant::now();
    let mut child = cmd.spawn()?;
    let out = child.stdout.take().map(drain);
    let err = child.stderr.take().map(drain);
    let (status, timed_out, peak_kib) = wait(&mut child, start, timeout)?;
    let wall = start.elapsed();
    let stdout = out.and_then(|h| h.join().ok()).unwrap_or_default();
    let stderr = err.and_then(|h| h.join().ok()).unwrap_or_default();
    Ok(Ran { status, stdout, stderr, wall, timed_out, peak_kib })
}

#[cfg(unix)]
fn wait(
    child: &mut std::process::Child,
    start: Instant,
    timeout: Duration,
) -> std::io::Result<(Option<i32>, bool, Option<u64>)> {
    // wait4 reaps the child and reports its own peak memory (not its siblings').
    let pid = child.id() as libc::pid_t;
    let mut timed_out = false;
    loop {
        let mut status: libc::c_int = 0;
        // SAFETY: rusage is plain data; wait4 fills it for our own child.
        let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
        let flags = if timed_out { 0 } else { libc::WNOHANG };
        // SAFETY: valid pointers to locals; pid is our child's.
        let r = unsafe { libc::wait4(pid, &mut status, flags, &mut usage) };
        if r == pid {
            let code = libc::WIFEXITED(status).then(|| libc::WEXITSTATUS(status));
            // Linux reports KiB, macOS bytes.
            let max = usage.ru_maxrss.max(0) as u64;
            let kib = if cfg!(target_os = "macos") { max / 1024 } else { max };
            return Ok((code.filter(|_| !timed_out), timed_out, Some(kib)));
        }
        if r < 0 {
            let e = std::io::Error::last_os_error();
            if e.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return Err(e);
        }
        if start.elapsed() >= timeout {
            let _ = child.kill();
            timed_out = true;
            continue;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
}

#[cfg(windows)]
fn wait(
    child: &mut std::process::Child,
    start: Instant,
    timeout: Duration,
) -> std::io::Result<(Option<i32>, bool, Option<u64>)> {
    use std::os::windows::io::AsRawHandle;
    #[repr(C)]
    #[allow(non_snake_case)]
    struct ProcessMemoryCounters {
        cb: u32,
        PageFaultCount: u32,
        PeakWorkingSetSize: usize,
        WorkingSetSize: usize,
        QuotaPeakPagedPoolUsage: usize,
        QuotaPagedPoolUsage: usize,
        QuotaPeakNonPagedPoolUsage: usize,
        QuotaNonPagedPoolUsage: usize,
        PagefileUsage: usize,
        PeakPagefileUsage: usize,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn K32GetProcessMemoryInfo(
            process: *mut std::ffi::c_void,
            counters: *mut ProcessMemoryCounters,
            cb: u32,
        ) -> i32;
    }
    let mut timed_out = false;
    let status = loop {
        if let Some(s) = child.try_wait()? {
            break s;
        }
        if start.elapsed() >= timeout {
            let _ = child.kill();
            timed_out = true;
            break child.wait()?;
        }
        std::thread::sleep(Duration::from_millis(2));
    };
    // The handle stays open until the child is dropped, so its counters can still be read.
    // SAFETY: the struct is integers only, for which all zero bytes are a valid value.
    let mut c: ProcessMemoryCounters = unsafe { std::mem::zeroed() };
    c.cb = std::mem::size_of::<ProcessMemoryCounters>() as u32;
    // SAFETY: a live process handle and a correctly sized struct.
    let ok = unsafe { K32GetProcessMemoryInfo(child.as_raw_handle() as *mut _, &mut c, c.cb) } != 0;
    let peak = ok.then_some(c.PeakWorkingSetSize as u64 / 1024);
    Ok((status.code().filter(|_| !timed_out), timed_out, peak))
}

#[cfg(not(any(unix, windows)))]
fn wait(
    child: &mut std::process::Child,
    start: Instant,
    timeout: Duration,
) -> std::io::Result<(Option<i32>, bool, Option<u64>)> {
    loop {
        if let Some(s) = child.try_wait()? {
            return Ok((s.code(), false, None));
        }
        if start.elapsed() >= timeout {
            let _ = child.kill();
            let _ = child.wait();
            return Ok((None, true, None));
        }
        std::thread::sleep(Duration::from_millis(2));
    }
}

/// The first of `candidates` that runs (`--version` answers), remembered for the process.
fn find_tool(kind: &'static str, candidates: &[&str]) -> Option<String> {
    static FOUND: Mutex<Vec<(&'static str, Option<String>)>> = Mutex::new(Vec::new());
    if let Some((_, t)) = FOUND.lock().ok()?.iter().find(|(k, _)| *k == kind) {
        return t.clone();
    }
    let found = candidates
        .iter()
        .find(|c| {
            // MSVC's cl has no --version: it prints its banner and usage, and succeeds.
            let probe: &[&str] = if **c == "cl" { &[] } else { &["--version"] };
            run(Command::new(c).args(probe), Duration::from_secs(20)).is_ok_and(|r| r.ok())
        })
        .map(|c| c.to_string());
    if let Ok(mut f) = FOUND.lock() {
        f.push((kind, found.clone()));
    }
    found
}

fn python() -> Option<String> {
    find_tool("python", &["python3", "python", "py"])
}

/// Whether Python can import `module`.
fn python_has(module: &'static str) -> bool {
    static HAS: Mutex<Vec<(&'static str, bool)>> = Mutex::new(Vec::new());
    if let Some((_, h)) = HAS.lock().ok().and_then(|h| h.iter().find(|(m, _)| *m == module).copied()) {
        return h;
    }
    let has = python().is_some_and(|py| {
        run(Command::new(py).args(["-c", &format!("import {module}")]), Duration::from_secs(30)).is_ok_and(|r| r.ok())
    });
    if let Ok(mut h) = HAS.lock() {
        h.push((module, has));
    }
    has
}

/// A C or C++ compiler: (program, whether it is MSVC's `cl`).
fn c_compiler(lang: Lang) -> Option<(String, bool)> {
    let found = if lang == Lang::C {
        find_tool("cc", &["gcc", "clang", "cc"])
    } else {
        find_tool("c++", &["g++", "clang++", "c++"])
    };
    found.map(|c| (c, false)).or_else(|| find_tool("cl", &["cl"]).map(|c| (c, true)))
}

/// A folder of its own under the system's temporary folder, removed when dropped.
struct Scratch(PathBuf);

impl Scratch {
    fn new() -> std::io::Result<Scratch> {
        static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.subsec_nanos());
        let dir = std::env::temp_dir().join(format!("sigma-code-{}-{n}-{nanos}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        Ok(Scratch(dir))
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    fn exe(&self) -> PathBuf {
        self.path(if cfg!(windows) { "program.exe" } else { "program" })
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

// ---------------------------------------------------------------------------------------
// Diagnostics

/// How serious a diagnostic is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Severity {
    Error,
    Warning,
    Note,
}

impl Severity {
    fn word(self) -> &'static str {
        match self {
            Severity::Error => "error",
            Severity::Warning => "warning",
            Severity::Note => "note",
        }
    }
}

/// One thing a tool (or Sigma) found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Diagnostic {
    pub file: String,
    /// 0 when it is about the whole file or project.
    pub line: u32,
    pub col: u32,
    pub severity: Severity,
    pub message: String,
    /// The tool that said it ("ruff", "gcc", "sigma").
    pub tool: String,
    /// The documentation topic it points to, when the pack has one.
    pub see: Option<String>,
}

/// `PATH:LINE:COL: REST` or `PATH:LINE: REST` (a Windows path's drive colon included).
fn located(line: &str) -> Option<(String, u32, u32, &str)> {
    // The first ": " after which the part before ends in ":N" or ":N:M".
    let mut from = 0;
    while let Some(i) = line[from..].find(": ").map(|i| i + from) {
        let head = &line[..i];
        let mut parts = head.rsplitn(3, ':');
        let a = parts.next().unwrap_or("");
        let b = parts.next();
        let c = parts.next();
        let num = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
        match (b, c) {
            (Some(l), Some(f)) if num(a) && num(l) && !f.is_empty() => {
                return Some((f.to_string(), l.parse().ok()?, a.parse().ok()?, &line[i + 2..]));
            }
            (Some(f), _) if num(a) && !f.is_empty() => {
                let f = head[..head.len() - a.len() - 1].to_string();
                return Some((f, a.parse().ok()?, 0, &line[i + 2..]));
            }
            _ => {}
        }
        from = i + 2;
    }
    None
}

/// Diagnostics in the GNU style that gcc, clang, rustc's `--error-format=short`, cargo's
/// `--message-format=short`, cppcheck's template and Sigma's Python check all print:
/// `file:line:col: error: message`.
pub fn parse_gnu(out: &str, tool: &str) -> Vec<Diagnostic> {
    let mut diags = Vec::new();
    for line in out.lines() {
        let Some((file, l, c, rest)) = located(line.trim_end()) else { continue };
        let lower = rest.to_ascii_lowercase();
        let (severity, msg) = if let Some(m) = strip_sev(rest, &lower, &["fatal error", "error"]) {
            (Severity::Error, m)
        } else if let Some(m) = strip_sev(rest, &lower, &["warning", "style", "performance", "portability"]) {
            (Severity::Warning, m)
        } else if let Some(m) = strip_sev(rest, &lower, &["note", "information", "info", "help"]) {
            (Severity::Note, m)
        } else {
            continue;
        };
        // gcc's "note: in expansion of macro" and rustc's help lines belong to the one before.
        if severity == Severity::Note && diags.last().is_some_and(|d: &Diagnostic| d.file == file && d.line == l) {
            continue;
        }
        diags.push(Diagnostic {
            file,
            line: l,
            col: c,
            severity,
            message: msg.trim().to_string(),
            tool: tool.into(),
            see: None,
        });
    }
    diags
}

/// The message after a severity word: "error: x" -> "x"; rustc's "error[E0382]: x" -> "[E0382] x".
fn strip_sev(rest: &str, lower: &str, words: &[&str]) -> Option<String> {
    for w in words {
        if let Some(after) = lower.strip_prefix(w) {
            let after_orig = &rest[w.len()..];
            if let Some(m) = after_orig.strip_prefix(": ") {
                return Some(m.to_string());
            }
            // rustc: "error[E0382]: msg".
            if after.starts_with('[') {
                if let Some(end) = after_orig.find("]: ") {
                    return Some(format!("{} {}", &after_orig[..=end], &after_orig[end + 3..]));
                }
            }
        }
    }
    None
}

/// ruff's concise output: `file.py:3:8: F401 [*] `os` imported but unused`, and pyflakes':
/// `file.py:3:8: 'os' imported but unused`.
pub fn parse_python_lint(out: &str, tool: &str) -> Vec<Diagnostic> {
    let mut diags = Vec::new();
    for line in out.lines() {
        let Some((file, l, c, rest)) = located(line.trim_end()) else { continue };
        let rest = rest.trim();
        let code: String = rest.chars().take_while(|c| c.is_ascii_alphanumeric()).collect();
        let is_code = code.len() >= 2
            && code.starts_with(|c: char| c.is_ascii_uppercase())
            && code[1..].chars().any(|c| c.is_ascii_digit());
        let severity = if rest.starts_with("SyntaxError")
            || rest.contains("invalid syntax")
            || ["E9", "F821", "F822", "F823", "F63", "F7"].iter().any(|p| is_code && code.starts_with(p))
            || !is_code && (rest.contains("undefined name") || rest.contains("syntax"))
        {
            Severity::Error
        } else {
            Severity::Warning
        };
        let message = rest.replacen("[*] ", "", 1);
        diags.push(Diagnostic { file, line: l, col: c, severity, message, tool: tool.into(), see: None });
    }
    diags
}

/// MSVC: `file.cpp(12): warning C4100: 'x': unreferenced formal parameter` or `file(12,5): …`.
pub fn parse_msvc(out: &str) -> Vec<Diagnostic> {
    let mut diags = Vec::new();
    for line in out.lines() {
        let Some(open) = line.find('(') else { continue };
        let Some(close) = line[open..].find("): ").map(|c| c + open) else { continue };
        let pos: Vec<&str> = line[open + 1..close].split(',').collect();
        let Some(l) = pos.first().and_then(|l| l.trim().parse().ok()) else { continue };
        let c = pos.get(1).and_then(|c| c.trim().parse().ok()).unwrap_or(0);
        let rest = &line[close + 3..];
        let severity = if rest.starts_with("error") || rest.starts_with("fatal error") {
            Severity::Error
        } else if rest.starts_with("warning") {
            Severity::Warning
        } else {
            continue;
        };
        let message = rest.split_once(": ").map_or(rest, |m| m.1).to_string();
        let code = rest.split(':').next().unwrap_or("").split_whitespace().last().unwrap_or("");
        let message = format!("{message} [{code}]");
        diags.push(Diagnostic {
            file: line[..open].to_string(),
            line: l,
            col: c,
            severity,
            message,
            tool: "cl".into(),
            see: None,
        });
    }
    diags
}

/// `dart analyze --format=machine`: `SEVERITY|TYPE|CODE|FILE|LINE|COL|LENGTH|MESSAGE`.
pub fn parse_dart(out: &str) -> Vec<Diagnostic> {
    out.lines()
        .filter_map(|line| {
            let f: Vec<&str> = line.splitn(8, '|').collect();
            if f.len() < 8 {
                return None;
            }
            let severity = match f[0] {
                "ERROR" => Severity::Error,
                "WARNING" => Severity::Warning,
                "INFO" => Severity::Note,
                _ => return None,
            };
            Some(Diagnostic {
                file: f[3].to_string(),
                line: f[4].parse().ok()?,
                col: f[5].parse().unwrap_or(0),
                severity,
                message: format!("{} [{}]", f[7].replace("\\|", "|"), f[2].to_ascii_lowercase()),
                tool: "dart analyze".into(),
                see: None,
            })
        })
        .collect()
}

/// When a tool failed without saying where, its last lines say why.
fn failure(tool: &str, ran: &Ran, target: &Path) -> Diagnostic {
    let all = ran.all();
    let tail: Vec<&str> = all.lines().filter(|l| !l.trim().is_empty()).collect();
    let tail = tail[tail.len().saturating_sub(6)..].join("\n");
    let message = if ran.timed_out {
        format!("{tool} did not finish in time")
    } else if tail.is_empty() {
        format!("{tool} failed (exit code {:?})", ran.status)
    } else {
        tail
    };
    Diagnostic {
        file: target.display().to_string(),
        line: 0,
        col: 0,
        severity: Severity::Error,
        message,
        tool: tool.into(),
        see: None,
    }
}

// ---------------------------------------------------------------------------------------
// Sigma's own checks

/// A rule the documentation states, checked line by line.
struct Rule {
    lang: &'static [Lang],
    /// Whether a line breaks it: `code` is the line with its strings blanked and its comment
    /// cut, `raw` the line as written; `header` is whether the file is a header.
    test: fn(code: &str, raw: &str, header: bool) -> bool,
    /// Not said in tests and examples, where it is common and harmless.
    production_only: bool,
    /// What a tool's message about the same line says when it is the same finding ("E722").
    same_as: &'static [&'static str],
    severity: Severity,
    message: &'static str,
    /// Words that find the documentation's topic about it in the pack.
    see: &'static str,
    /// Said once per file, with how often, instead of for every line.
    once: bool,
}

fn call(line: &str, name: &str) -> bool {
    line.match_indices(name).any(|(i, _)| {
        let before = line[..i].chars().next_back();
        let after = &line[i + name.len()..];
        !before
            .is_some_and(|c| c.is_alphanumeric() || c == '_' || c == '.' || c == ':' && !line[..i].ends_with("std::"))
            && after.trim_start().starts_with('(')
    })
}

const RULES: &[Rule] = &[
    Rule {
        lang: &[Lang::Python],
        test: |l, _, _| l.trim() == "except:" || l.trim().starts_with("except:"),
        severity: Severity::Warning,
        message: "a bare `except:` also catches KeyboardInterrupt and SystemExit; name the exceptions (`except ValueError:`)",
        see: "handling exceptions",
        once: false,
        production_only: false,
        same_as: &["E722", "bare"],
    },
    Rule {
        lang: &[Lang::Python],
        test: |l, _, _| {
            let t = l.trim_start();
            (t.starts_with("def ") || t.starts_with("async def "))
                && ["=[]", "= []", "={}", "= {}", "=set()", "= set()", "=list()", "= list()", "=dict()", "= dict()"]
                    .iter()
                    .any(|d| t.contains(d))
        },
        severity: Severity::Warning,
        message: "a mutable default value is made once, when the function is defined, and shared by every call; default to None and make it inside",
        see: "default argument values",
        once: false,
        production_only: false,
        same_as: &["B006", "mutable"],
    },
    Rule {
        lang: &[Lang::Python],
        test: |l, _, _| l.contains("== None") || l.contains("!= None"),
        severity: Severity::Note,
        message: "compare with None using `is None` / `is not None`",
        see: "identity comparisons",
        once: false,
        production_only: false,
        same_as: &["E711", "None"],
    },
    Rule {
        lang: &[Lang::Python],
        test: |l, _, _| call(l, "eval") || call(l, "exec"),
        severity: Severity::Warning,
        message: "eval/exec run whatever code they are given; never pass them input you do not control",
        see: "eval",
        once: false,
        production_only: false,
        same_as: &[],
    },
    Rule {
        lang: &[Lang::Python],
        test: |l, _, _| l.trim_start().starts_with("from ") && l.trim_end().ends_with("import *"),
        severity: Severity::Note,
        message: "`import *` hides where names come from and can shadow your own",
        see: "importing from a package",
        once: false,
        production_only: false,
        same_as: &["F403", "F405", "import *"],
    },
    Rule {
        lang: &[Lang::Python],
        test: |l, _, _| call(l, "open") && !l.trim_start().starts_with("with ") && !l.contains("def open"),
        severity: Severity::Note,
        message: "a file opened without `with` stays open if an exception comes before close()",
        see: "reading and writing files",
        once: false,
        production_only: false,
        same_as: &[],
    },
    Rule {
        lang: &[Lang::Rust],
        test: |l, _, _| l.contains(".unwrap()"),
        severity: Severity::Note,
        message: "`.unwrap()` panics on None or Err; return the error with `?`, or say why it cannot fail with `.expect(\"…\")`",
        see: "recoverable errors with result",
        once: true,
        production_only: true,
        same_as: &[],
    },
    Rule {
        lang: &[Lang::Rust],
        test: |l, _, _| l.contains("unsafe {") || l.trim_start().starts_with("unsafe fn") || l.contains(" unsafe fn "),
        severity: Severity::Note,
        message: "inside `unsafe` the compiler cannot check memory safety; say in a `// SAFETY:` comment why it holds",
        see: "unsafe rust",
        once: false,
        production_only: false,
        same_as: &[],
    },
    Rule {
        lang: &[Lang::Rust],
        test: |l, _, _| l.contains("todo!(") || l.contains("unimplemented!("),
        severity: Severity::Warning,
        message: "unfinished: this panics when reached",
        see: "",
        once: false,
        production_only: true,
        same_as: &["todo", "unimplemented"],
    },
    Rule {
        lang: &[Lang::C, Lang::Cpp],
        test: |l, _, _| call(l, "gets"),
        severity: Severity::Error,
        message: "gets cannot limit how much it reads and was removed in C11 and C++14; use fgets",
        see: "fgets",
        once: false,
        production_only: false,
        same_as: &["gets"],
    },
    Rule {
        lang: &[Lang::C, Lang::Cpp],
        test: |l, _, _| call(l, "strcpy") || call(l, "strcat") || call(l, "sprintf") || call(l, "vsprintf"),
        severity: Severity::Warning,
        message: "strcpy/strcat/sprintf do not know the destination's size; use snprintf (or std::string)",
        see: "snprintf",
        once: false,
        production_only: false,
        same_as: &["strcpy", "strcat", "sprintf"],
    },
    Rule {
        lang: &[Lang::C, Lang::Cpp],
        test: |_, raw, _| {
            (raw.contains("scanf(\"%s") || raw.contains("scanf(\" %s")) && !raw.contains("%9") && !raw.contains("%1")
        },
        severity: Severity::Warning,
        message: "scanf with a bare %s can write past the buffer; give it a width (%99s)",
        see: "scanf",
        once: false,
        production_only: false,
        same_as: &[],
    },
    Rule {
        lang: &[Lang::Cpp],
        test: |l, _, header| header && l.contains("using namespace std;"),
        severity: Severity::Warning,
        message: "`using namespace std;` in a header pours std into every file that includes it",
        see: "namespaces",
        once: false,
        production_only: false,
        same_as: &[],
    },
    Rule {
        lang: &[Lang::Cpp],
        test: |l, _, _| l.contains("auto_ptr<"),
        severity: Severity::Error,
        message: "std::auto_ptr was removed in C++17; use std::unique_ptr",
        see: "unique_ptr",
        once: false,
        production_only: false,
        same_as: &["auto_ptr"],
    },
    Rule {
        lang: &[Lang::Cpp],
        test: |l, _, _| {
            let raw_new = l.match_indices("new ").any(|(i, _)| {
                let before = &l[..i];
                before.trim_end().ends_with('=') || before.trim_end().ends_with("return") || before.trim_end().ends_with('(')
            });
            raw_new && !l.contains("unique_ptr") && !l.contains("shared_ptr") && !l.contains("placement")
        },
        severity: Severity::Note,
        message: "a raw `new` needs a matching delete on every path; prefer std::make_unique or a container",
        see: "make_unique",
        once: true,
        production_only: true,
        same_as: &[],
    },
    Rule {
        lang: &[Lang::Cpp],
        test: |l, _, _| l.split(|c: char| !(c.is_alphanumeric() || c == '_')).any(|w| w == "NULL"),
        severity: Severity::Note,
        message: "use nullptr rather than NULL in C++",
        see: "nullptr",
        once: true,
        production_only: false,
        same_as: &["NULL", "nullptr"],
    },
];

/// The line with the inside of its string literals blanked, so that what a string says is not
/// taken for code ("todo!(" in a message). Python and Dart quote with ' too.
fn blank_strings(line: &str, lang: Lang) -> String {
    let singles = matches!(lang, Lang::Python | Lang::Dart);
    let mut out = String::with_capacity(line.len());
    let mut quote: Option<char> = None;
    let mut escaped = false;
    for c in line.chars() {
        match quote {
            Some(q) => {
                if escaped {
                    escaped = false;
                    out.push(' ');
                } else if c == '\\' {
                    escaped = true;
                    out.push(' ');
                } else if c == q {
                    quote = None;
                    out.push(c);
                } else {
                    out.push(' ');
                }
            }
            None => {
                if c == '"' || singles && c == '\'' {
                    quote = Some(c);
                }
                out.push(c);
            }
        }
    }
    out
}

/// Whether a file is a test, an example or a benchmark.
fn is_test_file(file: &Path) -> bool {
    let name = file.file_name().and_then(|n| n.to_str()).unwrap_or("").to_ascii_lowercase();
    name.starts_with("test")
        || name.contains("_test.")
        || file.components().any(|c| matches!(c.as_os_str().to_str(), Some("tests" | "test" | "examples" | "benches")))
}

/// A line without its line comment (naively: a comment marker inside a string cuts it too).
fn code_part(line: &str, lang: Lang) -> &str {
    let marker = lang.comment();
    // Not "://" in a URL.
    let mut from = 0;
    while let Some(i) = line[from..].find(marker).map(|i| i + from) {
        if marker == "//" && i > 0 && line[..i].ends_with(':') {
            from = i + 2;
            continue;
        }
        return &line[..i];
    }
    line
}

/// The names a line of code uses that the pack may document: dotted names in Python
/// (`os.popen`, `datetime.utcnow`), `std::` names in C++, called functions in C.
fn used_names(line: &str, lang: Lang) -> Vec<String> {
    let mut out = Vec::new();
    let ident = |c: char| c.is_alphanumeric() || c == '_';
    match lang {
        Lang::Python => {
            for tok in line.split(|c: char| !(ident(c) || c == '.')) {
                let tok = tok.trim_matches('.');
                if tok.contains('.') && tok.starts_with(|c: char| c.is_alphabetic() || c == '_') {
                    let parts: Vec<&str> = tok.split('.').collect();
                    out.push(tok.to_string());
                    if parts.len() > 2 {
                        out.push(parts[parts.len() - 2..].join("."));
                    }
                }
            }
        }
        Lang::Cpp => {
            for (i, _) in line.match_indices("std::") {
                let name: String = line[i..]
                    .chars()
                    .take_while(|c| ident(*c) || *c == ':')
                    .collect::<String>()
                    .trim_end_matches(':')
                    .to_string();
                if name.len() > 5 {
                    out.push(name);
                }
            }
        }
        Lang::C => {
            for (i, _) in line.match_indices('(') {
                let name: String = line[..i]
                    .trim_end()
                    .chars()
                    .rev()
                    .take_while(|c| ident(*c))
                    .collect::<Vec<_>>()
                    .into_iter()
                    .rev()
                    .collect();
                if name.len() > 2 && !["if", "for", "while", "switch", "return", "sizeof"].contains(&name.as_str()) {
                    out.push(name);
                }
            }
        }
        Lang::Rust | Lang::Dart => {}
    }
    out
}

/// "see “Handling Exceptions” (Python 3.15 documentation)", when the pack has the topic.
fn see(docs: Option<&Store>, words: &str, lang: Lang) -> Option<String> {
    if words.is_empty() {
        return None;
    }
    let docs = docs?;
    let hit = docs.named(words, Some(lang.doc_lang())).or_else(|| docs.search(words, lang.doc_lang()))?;
    Some(format!("“{}” ({})", hit.title, hit.label))
}

/// Sigma's own checks of one source file: the documentation's rules, and the names the pack
/// marks deprecated or removed.
pub fn own_checks(file: &Path, source: &str, lang: Lang, docs: Option<&Store>) -> Vec<Diagnostic> {
    let header = matches!(file.extension().and_then(|e| e.to_str()), Some("h" | "hpp" | "hh" | "hxx"));
    let name = file.display().to_string();
    let mut out = Vec::new();
    let mut counted: Vec<(usize, u32, u32)> = Vec::new(); // (rule, first line, count)
    let mut dep_seen: Vec<String> = Vec::new();
    let mut in_docstring = false;
    let mut testing = is_test_file(file);
    let lines: Vec<&str> = source.lines().collect();
    for (n, raw) in lines.iter().copied().enumerate() {
        let before = &lines[n.saturating_sub(2)..n];
        let n = n as u32 + 1;
        if lang == Lang::Python && raw.matches("\"\"\"").count() % 2 == 1 {
            in_docstring = !in_docstring;
            continue;
        }
        if in_docstring {
            continue;
        }
        if raw.contains("#[cfg(test)]") {
            testing = true;
        }
        let blanked = blank_strings(raw, lang);
        let line = code_part(&blanked, lang);
        if line.trim().is_empty() {
            continue;
        }
        for (r, rule) in RULES.iter().enumerate() {
            if !rule.lang.contains(&lang) || rule.production_only && testing || !(rule.test)(line, raw, header) {
                continue;
            }
            // A `// SAFETY:` comment just above says why the unsafe block is sound.
            if rule.see == "unsafe rust" && before.iter().any(|b| b.contains("SAFETY")) {
                continue;
            }
            if rule.once {
                match counted.iter_mut().find(|c| c.0 == r) {
                    Some(c) => c.2 += 1,
                    None => counted.push((r, n, 1)),
                }
                continue;
            }
            out.push(Diagnostic {
                file: name.clone(),
                line: n,
                col: 0,
                severity: rule.severity,
                message: rule.message.to_string(),
                tool: "sigma".into(),
                see: see(docs, rule.see, lang),
            });
        }
        if let Some(d) = docs {
            for used in used_names(line, lang) {
                if dep_seen.len() >= 20 || dep_seen.contains(&used) {
                    continue;
                }
                if let Some((title, note)) = d.deprecated(&used, lang.doc_lang()) {
                    dep_seen.push(used.clone());
                    out.push(Diagnostic {
                        file: name.clone(),
                        line: n,
                        col: 0,
                        severity: Severity::Warning,
                        message: format!("`{used}`: {note}"),
                        tool: "sigma".into(),
                        see: Some(format!("“{title}”")),
                    });
                }
            }
        }
    }
    for (r, first, count) in counted {
        let rule = &RULES[r];
        let times = if count > 1 { format!(" ({count} times, first here)") } else { String::new() };
        out.push(Diagnostic {
            file: name.clone(),
            line: first,
            col: 0,
            severity: rule.severity,
            message: format!("{}{times}", rule.message),
            tool: "sigma".into(),
            see: see(docs, rule.see, lang),
        });
    }
    out
}

// ---------------------------------------------------------------------------------------
// Assessing

/// A test run.
#[derive(Clone, Debug)]
pub struct TestRun {
    pub command: String,
    pub passed: bool,
    /// Its last lines.
    pub summary: String,
}

/// What assessing some code found.
#[derive(Clone, Debug)]
pub struct Assessment {
    pub target: PathBuf,
    pub lang: Lang,
    pub files: usize,
    /// The tools that ran, with how long each took.
    pub ran: Vec<(String, Duration)>,
    /// Tools that would have helped but are not installed.
    pub missing: Vec<String>,
    /// Most serious first, then by file and line.
    pub diagnostics: Vec<Diagnostic>,
    pub tests: Option<TestRun>,
}

impl Assessment {
    pub fn count(&self, s: Severity) -> usize {
        self.diagnostics.iter().filter(|d| d.severity == s).count()
    }
}

/// One tool's part of an assessment.
#[derive(Default)]
struct Part {
    tool: Option<(String, Duration)>,
    missing: Option<String>,
    diags: Vec<Diagnostic>,
}

/// The source files of `lang` under `dir` (not in hidden folders or build output).
fn sources(dir: &Path, lang: Lang, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    let mut entries: Vec<_> = entries.filter_map(|e| e.ok()).collect();
    entries.sort_by_key(|e| e.file_name());
    for e in entries {
        if out.len() >= MAX_FILES {
            return;
        }
        let name = e.file_name().to_string_lossy().to_string();
        if name.starts_with('.')
            || ["target", "build", "node_modules", "__pycache__", "venv", "env", "dist", "out"].contains(&name.as_str())
        {
            continue;
        }
        let path = e.path();
        match e.file_type() {
            Ok(t) if t.is_dir() => sources(&path, lang, out),
            Ok(t) if t.is_file() => {
                let l = Lang::from_path(&path);
                // C files in a C++ project are still C++'s to check, and headers either's.
                let fits = l == Some(lang) || lang == Lang::C && l == Some(Lang::Cpp) && name.ends_with(".h");
                if fits {
                    out.push(path);
                }
            }
            _ => {}
        }
    }
}

/// The folder above `from` (itself included) that holds `marker`.
fn project_root(from: &Path, marker: &str) -> Option<PathBuf> {
    let start = if from.is_dir() { from.to_path_buf() } else { from.parent()?.to_path_buf() };
    start.ancestors().take(8).find(|d| d.join(marker).is_file()).map(Path::to_path_buf)
}

/// The language of a folder: its project file, or the most common source extension.
fn folder_lang(dir: &Path) -> Option<Lang> {
    if dir.join("Cargo.toml").is_file() {
        return Some(Lang::Rust);
    }
    if dir.join("pubspec.yaml").is_file() {
        return Some(Lang::Dart);
    }
    let mut counts = [0usize; 5];
    for l in Lang::ALL {
        let mut files = Vec::new();
        sources(dir, l, &mut files);
        counts[l.index()] = files.len();
    }
    // .h counts for both C and C++; C wins when it has .c files and C++ no .cpp ones.
    let best = (0..5).max_by_key(|i| counts[*i])?;
    (counts[best] > 0).then_some(Lang::ALL[best])
}

/// Assesses a source file or a project folder: its language's tools where installed and
/// Sigma's own checks, on all cores, and with `tests`, its tests. `docs` points findings to the
/// documentation and finds deprecated names.
pub fn assess(path: &Path, docs: Option<&Store>, tests: bool) -> Result<Assessment, String> {
    let path = &guard_path(path)?;
    let lang = if path.is_dir() { folder_lang(path) } else { Lang::from_path(path) }.ok_or_else(|| {
        format!("I can't tell what language {} is in: I know Python, Rust, C, C++ and Dart.", path.display())
    })?;
    let files: Vec<PathBuf> = if path.is_dir() {
        let mut f = Vec::new();
        sources(path, lang, &mut f);
        f
    } else {
        vec![path.to_path_buf()]
    };
    if files.is_empty() {
        return Err(format!("There are no {} files in {}.", lang.name(), path.display()));
    }
    type Job<'a> = Box<dyn Fn() -> Part + Send + Sync + 'a>;
    let mut jobs: Vec<Job> = Vec::new();
    // Sigma's own checks, a file at a time.
    for f in &files {
        let f = f.clone();
        jobs.push(Box::new(move || {
            let src = std::fs::read(&f).map(|b| String::from_utf8_lossy(&b).into_owned()).unwrap_or_default();
            Part { diags: own_checks(&f, &src, lang, docs), ..Part::default() }
        }));
    }
    match lang {
        Lang::Python => {
            let fs = files.clone();
            jobs.push(Box::new(move || python_syntax(&fs)));
            let target = path.to_path_buf();
            jobs.push(Box::new(move || python_lint(&target)));
        }
        Lang::Rust => match project_root(path, "Cargo.toml") {
            Some(root) => jobs.push(Box::new(move || cargo_lint(&root))),
            None => {
                for f in files.clone() {
                    jobs.push(Box::new(move || rust_file_lint(&f)));
                }
            }
        },
        Lang::C | Lang::Cpp => {
            for f in
                files.iter().filter(|f| !matches!(f.extension().and_then(|e| e.to_str()), Some("h" | "hpp" | "hh")))
            {
                let f = f.clone();
                let l =
                    Lang::from_path(&f).filter(|_| f.extension().is_some_and(|e| e == "c")).map_or(lang, |_| Lang::C);
                jobs.push(Box::new(move || c_syntax(&f, l)));
            }
            let target = path.to_path_buf();
            jobs.push(Box::new(move || cppcheck(&target, lang)));
        }
        Lang::Dart => {
            let target = path.to_path_buf();
            jobs.push(Box::new(move || dart_analyze(&target)));
        }
    }
    let parts: Vec<Part> = jobs.par_iter().map(|j| j()).collect();
    let mut a = Assessment {
        target: path.to_path_buf(),
        lang,
        files: files.len(),
        ran: Vec::new(),
        missing: Vec::new(),
        diagnostics: Vec::new(),
        tests: None,
    };
    for p in parts {
        if let Some(t) = p.tool {
            if !a.ran.iter().any(|r| r.0 == t.0) {
                a.ran.push(t);
            }
        }
        if let Some(m) = p.missing {
            if !a.missing.contains(&m) {
                a.missing.push(m);
            }
        }
        a.diagnostics.extend(p.diags);
    }
    // One finding said by two tools (or for a header twice) is said once.
    a.diagnostics.sort_by(|x, y| {
        (x.severity, &x.file, x.line, x.col, &x.message).cmp(&(y.severity, &y.file, y.line, y.col, &y.message))
    });
    a.diagnostics.dedup_by(|x, y| x.file == y.file && x.line == y.line && x.message == y.message);
    // Where a tool already said the same thing about a line, Sigma's rule is not said again;
    // its pointer to the documentation goes to the tool's finding.
    let mut i = 0;
    while i < a.diagnostics.len() {
        let d = &a.diagnostics[i];
        let rule = RULES.iter().find(|r| d.tool == "sigma" && d.message.starts_with(r.message));
        let same = |t: &Diagnostic| {
            t.tool != "sigma"
                && t.line == d.line
                && Path::new(&t.file).file_name() == Path::new(&d.file).file_name()
                && rule.is_some_and(|r| r.same_as.iter().any(|w| t.message.contains(w)))
        };
        match a.diagnostics.iter().position(same) {
            Some(j) => {
                let see = a.diagnostics[i].see.take();
                if a.diagnostics[j].see.is_none() {
                    a.diagnostics[j].see = see;
                }
                a.diagnostics.remove(i);
            }
            None => i += 1,
        }
    }
    if tests {
        a.tests = run_tests(path, lang);
    }
    Ok(a)
}

/// Compiles every file with Python's own compiler, writing nothing (no `__pycache__`).
fn python_syntax(files: &[PathBuf]) -> Part {
    let Some(py) = python() else { return Part { missing: Some("Python".into()), ..Part::default() } };
    const SCRIPT: &str = r#"import sys
for p in sys.argv[1:]:
    try:
        compile(open(p, 'rb').read(), p, 'exec')
    except SyntaxError as e:
        print(f'{p}:{e.lineno or 0}:{e.offset or 0}: error: {e.msg}')
    except (OSError, ValueError) as e:
        print(f'{p}:0:0: error: {e}')
"#;

    match run(Command::new(&py).arg("-c").arg(SCRIPT).args(files), TOOL_TIMEOUT) {
        Ok(r) => {
            let mut diags = parse_gnu(&r.stdout, "python");
            if !r.ok() {
                diags.push(failure("python", &r, files.first().map_or(Path::new("."), |f| f.as_path())));
            }
            Part { tool: Some(("Python's compiler".into(), r.wall)), diags, missing: None }
        }
        Err(_) => Part { missing: Some("Python".into()), ..Part::default() },
    }
}

/// ruff (pyflakes's checks, pycodestyle's errors and bugbear's), else pyflakes.
fn python_lint(target: &Path) -> Part {
    if let Some(ruff) = find_tool("ruff", &["ruff"]) {
        let mut cmd = Command::new(ruff);
        cmd.args(["check", "--no-cache", "--output-format=concise", "--select", "E4,E7,E9,F,B"]).arg(target);
        if let Ok(r) = run(&mut cmd, TOOL_TIMEOUT) {
            return Part {
                tool: Some(("ruff".into(), r.wall)),
                diags: parse_python_lint(&r.stdout, "ruff"),
                missing: None,
            };
        }
    }
    if python_has("pyflakes") {
        if let Some(py) = python() {
            if let Ok(r) = run(Command::new(py).args(["-m", "pyflakes"]).arg(target), TOOL_TIMEOUT) {
                return Part {
                    tool: Some(("pyflakes".into(), r.wall)),
                    diags: parse_python_lint(&r.all(), "pyflakes"),
                    missing: None,
                };
            }
        }
    }
    Part { missing: Some("ruff (or pyflakes)".into()), ..Part::default() }
}

/// `cargo clippy` over the project, else `cargo check`.
fn cargo_lint(root: &Path) -> Part {
    let Some(cargo) = find_tool("cargo", &["cargo"]) else {
        return Part { missing: Some("cargo".into()), ..Part::default() };
    };
    let clippy = run(
        Command::new(&cargo).args(["clippy", "--quiet", "--all-targets", "--message-format=short"]).current_dir(root),
        TOOL_TIMEOUT,
    );
    let (tool, r, missing) = match clippy {
        Ok(r) if !r.stderr.contains("no such command") && !r.stderr.contains("is not installed") => {
            ("cargo clippy", r, None)
        }
        _ => match run(
            Command::new(&cargo)
                .args(["check", "--quiet", "--all-targets", "--message-format=short"])
                .current_dir(root),
            TOOL_TIMEOUT,
        ) {
            Ok(r) => ("cargo check", r, Some("clippy".to_string())),
            Err(e) => {
                return Part {
                    diags: vec![failure("cargo", &Ran { stderr: e.to_string(), ..Ran::default() }, root)],
                    ..Part::default()
                }
            }
        },
    };
    let mut diags = parse_gnu(&r.all(), tool);
    for d in &mut diags {
        // Cargo names files from the workspace's root, which may be above the package's.
        if Path::new(&d.file).is_relative() {
            let base = root.ancestors().find(|a| a.join(&d.file).exists()).unwrap_or(root);
            d.file = base.join(&d.file).display().to_string();
        }
    }
    if !r.ok() && !diags.iter().any(|d| d.severity == Severity::Error) {
        diags.push(failure(tool, &r, root));
    }
    Part { tool: Some((tool.into(), r.wall)), diags, missing }
}

/// A single Rust file: `clippy-driver`, else `rustc`, checking only (nothing is linked).
fn rust_file_lint(file: &Path) -> Part {
    let Ok(scratch) = Scratch::new() else { return Part::default() };
    let src = std::fs::read_to_string(file).unwrap_or_default();
    let kind = if src.contains("fn main") { "bin" } else { "lib" };
    let (tool, missing) = match find_tool("clippy-driver", &["clippy-driver"]) {
        Some(t) => (t, None),
        None => match find_tool("rustc", &["rustc"]) {
            Some(t) => (t, Some("clippy".to_string())),
            None => return Part { missing: Some("rustc".into()), ..Part::default() },
        },
    };
    let name = if missing.is_none() { "clippy" } else { "rustc" };
    let mut cmd = Command::new(&tool);
    cmd.args(["--edition", "2021", "--error-format=short", "--emit=metadata", "--crate-type", kind, "-o"])
        .arg(scratch.path("out.rmeta"))
        .arg(file);
    match run(&mut cmd, TOOL_TIMEOUT) {
        Ok(r) => {
            let mut diags = parse_gnu(&r.stderr, name);
            if !r.ok() && !diags.iter().any(|d| d.severity == Severity::Error) {
                diags.push(failure(name, &r, file));
            }
            Part { tool: Some((name.into(), r.wall)), diags, missing }
        }
        Err(_) => Part { missing: Some(name.into()), ..Part::default() },
    }
}

/// The compiler with its warnings on, checking only.
fn c_syntax(file: &Path, lang: Lang) -> Part {
    let Some((cc, msvc)) = c_compiler(lang) else {
        return Part {
            missing: Some(if lang == Lang::C { "a C compiler" } else { "a C++ compiler" }.into()),
            ..Part::default()
        };
    };
    let mut cmd = Command::new(&cc);
    if msvc {
        cmd.args(["/nologo", "/Zs", "/W4"]).arg(if lang == Lang::C { "/TC" } else { "/std:c++20" }).arg(file);
    } else {
        let std = if lang == Lang::C { "-std=c17" } else { "-std=c++20" };
        cmd.args(["-fsyntax-only", "-Wall", "-Wextra", std]).arg(file);
        if let Some(dir) = file.parent() {
            cmd.arg("-I").arg(dir);
        }
    }
    let name = Path::new(&cc).file_stem().map_or(cc.clone(), |s| s.to_string_lossy().to_string());
    match run(&mut cmd, TOOL_TIMEOUT) {
        Ok(r) => {
            let mut diags = if msvc { parse_msvc(&r.all()) } else { parse_gnu(&r.stderr, &name) };
            if !r.ok() && !diags.iter().any(|d| d.severity == Severity::Error) {
                diags.push(failure(&name, &r, file));
            }
            Part { tool: Some((name, r.wall)), diags, missing: None }
        }
        Err(_) => Part { missing: Some(name), ..Part::default() },
    }
}

fn cppcheck(target: &Path, lang: Lang) -> Part {
    let Some(tool) = find_tool("cppcheck", &["cppcheck"]) else {
        return Part { missing: Some("cppcheck".into()), ..Part::default() };
    };
    let mut cmd = Command::new(tool);
    cmd.args([
        "--enable=warning,style,performance,portability",
        "--quiet",
        "--suppress=missingIncludeSystem",
        "--template={file}:{line}:{column}: {severity}: {message} [{id}]",
    ]);
    if lang == Lang::Cpp {
        cmd.arg("--language=c++");
    }
    cmd.arg(target);
    match run(&mut cmd, TOOL_TIMEOUT) {
        Ok(r) => {
            Part { tool: Some(("cppcheck".into(), r.wall)), diags: parse_gnu(&r.all(), "cppcheck"), missing: None }
        }
        Err(_) => Part { missing: Some("cppcheck".into()), ..Part::default() },
    }
}

fn dart_analyze(target: &Path) -> Part {
    let Some(dart) = find_tool("dart", &["dart", "dart.bat"]) else {
        return Part { missing: Some("dart".into()), ..Part::default() };
    };
    match run(Command::new(dart).args(["analyze", "--format=machine"]).arg(target), TOOL_TIMEOUT) {
        Ok(r) => Part { tool: Some(("dart analyze".into(), r.wall)), diags: parse_dart(&r.all()), missing: None },
        Err(_) => Part { missing: Some("dart".into()), ..Part::default() },
    }
}

/// The project's tests: `pytest` (else `unittest`), `cargo test`, `dart test`, or a single Rust
/// file's `#[test]`s.
fn run_tests(path: &Path, lang: Lang) -> Option<TestRun> {
    let dir = if path.is_dir() { path.to_path_buf() } else { path.parent()?.to_path_buf() };
    let (label, ran) = match lang {
        Lang::Python => {
            let py = python()?;
            if python_has("pytest") {
                (
                    "python -m pytest -q",
                    run(Command::new(py).args(["-m", "pytest", "-q"]).arg(path).current_dir(&dir), TOOL_TIMEOUT),
                )
            } else {
                let mut cmd = Command::new(py);
                if path.is_dir() {
                    cmd.args(["-m", "unittest", "discover", "-s"]).arg(path);
                } else {
                    cmd.args(["-m", "unittest"]).arg(path.file_stem()?).current_dir(&dir);
                }
                ("python -m unittest", run(&mut cmd, TOOL_TIMEOUT))
            }
        }
        Lang::Rust => match project_root(path, "Cargo.toml") {
            Some(root) => {
                let cargo = find_tool("cargo", &["cargo"])?;
                ("cargo test", run(Command::new(cargo).args(["test", "--quiet"]).current_dir(root), TOOL_TIMEOUT))
            }
            None if path.is_file() => {
                let rustc = find_tool("rustc", &["rustc"])?;
                let scratch = Scratch::new().ok()?;
                let exe = scratch.exe();
                let built = run(
                    Command::new(rustc).args(["--edition", "2021", "--test", "-o"]).arg(&exe).arg(path),
                    TOOL_TIMEOUT,
                )
                .ok()?;
                if !built.ok() {
                    return Some(TestRun {
                        command: "rustc --test".into(),
                        passed: false,
                        summary: tail(&built.all(), 15),
                    });
                }
                ("rustc --test", run(Command::new(&exe).current_dir(&dir), TOOL_TIMEOUT))
            }
            None => return None,
        },
        Lang::Dart => {
            let root = project_root(path, "pubspec.yaml")?;
            let dart = find_tool("dart", &["dart", "dart.bat"])?;
            ("dart test", run(Command::new(dart).arg("test").current_dir(root), TOOL_TIMEOUT))
        }
        Lang::C | Lang::Cpp => return None,
    };
    let ran = ran.ok()?;
    Some(TestRun { command: label.into(), passed: ran.ok(), summary: tail(&ran.all(), 15) })
}

fn tail(text: &str, n: usize) -> String {
    let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
    lines[lines.len().saturating_sub(n)..].join("\n")
}

impl std::fmt::Display for Assessment {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let what = if self.files == 1 { "1 file".to_string() } else { format!("{} files", self.files) };
        let mut tools: Vec<String> = self.ran.iter().map(|(t, d)| format!("{t} ({:.1?})", d)).collect();
        tools.push("Sigma's own checks".into());
        writeln!(f, "Assessed {} ({}, {what}) with {}.", self.target.display(), self.lang.name(), tools.join(", "))?;
        if !self.missing.is_empty() {
            writeln!(f, "Not installed, so not run: {}.", self.missing.join(", "))?;
        }
        let (e, w, n) = (self.count(Severity::Error), self.count(Severity::Warning), self.count(Severity::Note));
        if e + w + n == 0 {
            writeln!(f, "Nothing found.")?;
        } else {
            let plural = |n: usize, s: &str| if n == 1 { format!("1 {s}") } else { format!("{n} {s}s") };
            writeln!(f, "{}, {}, {}:", plural(e, "error"), plural(w, "warning"), plural(n, "note"))?;
            for d in self.diagnostics.iter().take(MAX_LISTED) {
                let at = match (d.line, d.col) {
                    (0, _) => d.file.clone(),
                    (l, 0) => format!("{}:{l}", d.file),
                    (l, c) => format!("{}:{l}:{c}", d.file),
                };
                let see = d.see.as_ref().map(|s| format!(" (see {s})")).unwrap_or_default();
                writeln!(f, "• {at}: {} ({}): {}{see}", d.severity.word(), d.tool, d.message)?;
            }
            if self.diagnostics.len() > MAX_LISTED {
                writeln!(f, "… and {} more.", self.diagnostics.len() - MAX_LISTED)?;
            }
        }
        if let Some(t) = &self.tests {
            let verdict = if t.passed { "passed" } else { "FAILED" };
            writeln!(f, "Tests ({}): {verdict}.\n{}", t.command, t.summary)?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------
// Profiling

/// A function that took time, from Python's cProfile.
#[derive(Clone, Debug, PartialEq)]
pub struct Hotspot {
    pub function: String,
    pub calls: String,
    /// Seconds spent in the function itself.
    pub own: f64,
    /// Seconds spent in it and what it called.
    pub cumulative: f64,
}

/// What profiling a program measured.
#[derive(Clone, Debug)]
pub struct Profile {
    pub target: PathBuf,
    pub lang: Lang,
    /// How it was built, and how long that took.
    pub build: Option<(String, Duration)>,
    /// How it was run.
    pub command: String,
    pub runs: Vec<Ran>,
    pub hotspots: Vec<Hotspot>,
    pub notes: Vec<String>,
}

impl Profile {
    /// Wall times, fastest first.
    fn sorted(&self) -> Vec<Duration> {
        let mut t: Vec<Duration> = self.runs.iter().map(|r| r.wall).collect();
        t.sort();
        t
    }

    pub fn median(&self) -> Option<Duration> {
        let t = self.sorted();
        (!t.is_empty()).then(|| t[t.len() / 2])
    }

    pub fn fastest(&self) -> Option<Duration> {
        self.sorted().first().copied()
    }

    pub fn peak_kib(&self) -> Option<u64> {
        self.runs.iter().filter_map(|r| r.peak_kib).max()
    }
}

/// Reads cProfile's table (`-s tottime`): its ten most expensive functions.
pub fn parse_cprofile(out: &str) -> Vec<Hotspot> {
    let mut rows = Vec::new();
    let mut table = false;
    for line in out.lines() {
        let t = line.trim();
        if t.starts_with("ncalls") && t.contains("tottime") {
            table = true;
            continue;
        }
        if !table || t.is_empty() {
            if table && t.is_empty() && !rows.is_empty() {
                break;
            }
            continue;
        }
        let parts: Vec<&str> = t.split_whitespace().collect();
        if parts.len() < 6 {
            continue;
        }
        let (Ok(own), Ok(cum)) = (parts[1].parse::<f64>(), parts[3].parse::<f64>()) else { continue };
        rows.push(Hotspot { function: parts[5..].join(" "), calls: parts[0].to_string(), own, cumulative: cum });
        if rows.len() == 10 {
            break;
        }
    }
    rows
}

/// What to run, and the scratch folder its build is in.
struct Built {
    program: PathBuf,
    args: Vec<String>,
    label: String,
    build: Option<(String, Duration)>,
    _scratch: Option<Scratch>,
}

fn build_for_profile(path: &Path, lang: Lang) -> Result<Built, String> {
    let fail = |what: &str, r: &Ran| format!("{what} failed:\n{}", tail(&r.all(), 20));
    let missing = |t: &str| format!("I can't profile {} code here: {t} is not installed.", lang.name());
    match lang {
        Lang::Python => {
            let py = python().ok_or_else(|| missing("Python"))?;
            Ok(Built {
                program: py.clone().into(),
                args: vec![path.display().to_string()],
                label: format!("{py} {}", path.display()),
                build: None,
                _scratch: None,
            })
        }
        Lang::Rust => {
            if let Some(root) = project_root(path, "Cargo.toml") {
                let cargo = find_tool("cargo", &["cargo"]).ok_or_else(|| missing("cargo"))?;
                let r = run(
                    Command::new(cargo)
                        .args(["build", "--release", "--message-format=json-render-diagnostics"])
                        .current_dir(&root),
                    TOOL_TIMEOUT,
                )
                .map_err(|e| e.to_string())?;
                if !r.ok() {
                    return Err(fail("cargo build --release", &r));
                }
                // The binaries the build made; the package's own name first.
                let mut exes: Vec<(String, PathBuf)> = Vec::new();
                for line in r.stdout.lines() {
                    let Ok(v) = serde_json::from_str::<serde_json::Value>(line) else { continue };
                    if let Some(exe) = v["executable"].as_str() {
                        exes.push((v["target"]["name"].as_str().unwrap_or("").to_string(), exe.into()));
                    }
                }
                let package = std::fs::read_to_string(root.join("Cargo.toml"))
                    .ok()
                    .and_then(|t| {
                        t.lines().find_map(|l| {
                            l.trim()
                                .strip_prefix("name")
                                .map(|v| v.trim_start_matches([' ', '=']).trim_matches(['"', ' ']).to_string())
                        })
                    })
                    .unwrap_or_default();
                let exe = exes
                    .iter()
                    .find(|(n, _)| n.replace('-', "_") == package.replace('-', "_"))
                    .or(exes.first())
                    .map(|(_, p)| p.clone())
                    .ok_or("the project builds no program to run (it is a library)")?;
                return Ok(Built {
                    label: exe.display().to_string(),
                    program: exe,
                    args: Vec::new(),
                    build: Some(("cargo build --release".into(), r.wall)),
                    _scratch: None,
                });
            }
            let rustc = find_tool("rustc", &["rustc"]).ok_or_else(|| missing("rustc"))?;
            let scratch = Scratch::new().map_err(|e| e.to_string())?;
            let exe = scratch.exe();
            let r = run(Command::new(rustc).args(["--edition", "2021", "-O", "-o"]).arg(&exe).arg(path), TOOL_TIMEOUT)
                .map_err(|e| e.to_string())?;
            if !r.ok() {
                return Err(fail("rustc -O", &r));
            }
            Ok(Built {
                program: exe,
                args: Vec::new(),
                label: format!("{} built with rustc -O", path.display()),
                build: Some(("rustc -O".into(), r.wall)),
                _scratch: Some(scratch),
            })
        }
        Lang::C | Lang::Cpp => {
            let files: Vec<PathBuf> = if path.is_dir() {
                let mut f = Vec::new();
                sources(path, lang, &mut f);
                f.retain(|f| !matches!(f.extension().and_then(|e| e.to_str()), Some("h" | "hpp" | "hh")));
                f
            } else {
                vec![path.to_path_buf()]
            };
            let (cc, msvc) = c_compiler(lang).ok_or_else(|| missing("a compiler"))?;
            let scratch = Scratch::new().map_err(|e| e.to_string())?;
            let exe = scratch.exe();
            let mut cmd = Command::new(&cc);
            let how = if msvc {
                cmd.args(["/nologo", "/O2", "/EHsc"])
                    .arg(format!("/Fe:{}", exe.display()))
                    .arg(format!("/Fo:{}\\", scratch.0.display()))
                    .args(&files);
                "cl /O2"
            } else {
                let std = if lang == Lang::C { "-std=c17" } else { "-std=c++20" };
                cmd.args(["-O2", std, "-o"]).arg(&exe).args(&files);
                // The maths library is separate on Unix; Windows toolchains have no libm.
                if lang == Lang::C && cfg!(unix) {
                    cmd.arg("-lm");
                }
                "-O2"
            };
            let r = run(&mut cmd, TOOL_TIMEOUT).map_err(|e| e.to_string())?;
            if !r.ok() {
                return Err(fail(&format!("{cc} {how}"), &r));
            }
            Ok(Built {
                program: exe,
                args: Vec::new(),
                label: format!("{} built with {cc} {how}", path.display()),
                build: Some((format!("{cc} {how}"), r.wall)),
                _scratch: Some(scratch),
            })
        }
        Lang::Dart => {
            let dart = find_tool("dart", &["dart", "dart.bat"]).ok_or_else(|| missing("dart"))?;
            let scratch = Scratch::new().map_err(|e| e.to_string())?;
            let exe = scratch.exe();
            let r = run(Command::new(&dart).args(["compile", "exe", "-o"]).arg(&exe).arg(path), TOOL_TIMEOUT)
                .map_err(|e| e.to_string())?;
            if r.ok() {
                return Ok(Built {
                    program: exe,
                    args: Vec::new(),
                    label: format!("{} built with dart compile exe", path.display()),
                    build: Some(("dart compile exe".into(), r.wall)),
                    _scratch: Some(scratch),
                });
            }
            Ok(Built {
                program: dart.into(),
                args: vec!["run".into(), path.display().to_string()],
                label: format!("dart run {}", path.display()),
                build: None,
                _scratch: None,
            })
        }
    }
}

/// Builds the program at `path` optimized and runs it `runs` times with `args`, each within
/// `timeout`, measuring time and peak memory; a Python program also runs once under cProfile.
pub fn profile(path: &Path, args: &[String], runs: usize, timeout: Duration) -> Result<Profile, String> {
    let path = &guard_path(path)?;
    let lang = if path.is_dir() { folder_lang(path) } else { Lang::from_path(path) }
        .ok_or_else(|| format!("I can't tell what language {} is in.", path.display()))?;
    if lang == Lang::Python && path.is_dir() {
        return Err("Name the Python file to run.".into());
    }
    let built = build_for_profile(path, lang)?;
    let dir = if path.is_dir() { path.to_path_buf() } else { path.parent().map(Path::to_path_buf).unwrap_or_default() };
    let mut p = Profile {
        target: path.to_path_buf(),
        lang,
        build: built.build.clone(),
        command: if args.is_empty() { built.label.clone() } else { format!("{} {}", built.label, args.join(" ")) },
        runs: Vec::new(),
        hotspots: Vec::new(),
        notes: Vec::new(),
    };
    // Runs one after another: in parallel they would slow each other down.
    for _ in 0..runs.clamp(1, 100) {
        let mut cmd = Command::new(&built.program);
        cmd.args(&built.args).args(args).current_dir(&dir);
        let r = run(&mut cmd, timeout).map_err(|e| format!("could not run {}: {e}", built.program.display()))?;
        let stop = r.timed_out || !r.ok();
        if r.timed_out {
            p.notes.push(format!("A run was stopped after {timeout:.0?}."));
        } else if !r.ok() {
            p.notes.push(format!("The program failed (exit code {:?}):\n{}", r.status, tail(&r.stderr, 8)));
        }
        p.runs.push(r);
        if stop {
            break;
        }
    }
    if lang == Lang::Python && p.runs.last().is_some_and(Ran::ok) {
        if let Some(py) = python() {
            let mut cmd = Command::new(py);
            cmd.args(["-m", "cProfile", "-s", "tottime"]).arg(path).args(args).current_dir(&dir);
            if let Ok(r) = run(&mut cmd, timeout) {
                p.hotspots = parse_cprofile(&r.stdout);
            }
        }
    }
    if lang != Lang::Python {
        p.notes.push("Per-function times need a sampling profiler (perf, Instruments, Visual Studio's), which Sigma does not run.".into());
    }
    Ok(p)
}

impl std::fmt::Display for Profile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(f, "Profiled {} ({}): {}.", self.target.display(), self.lang.name(), self.command)?;
        if let Some((how, d)) = &self.build {
            writeln!(f, "Built with {how} in {d:.1?}.")?;
        }
        let t = self.sorted();
        if !t.is_empty() {
            let mean = t.iter().sum::<Duration>() / t.len() as u32;
            let runs = if t.len() == 1 { "1 run".to_string() } else { format!("{} runs", t.len()) };
            writeln!(
                f,
                "{runs}: fastest {:.2?}, median {:.2?}, mean {mean:.2?}, slowest {:.2?}.",
                t[0],
                t[t.len() / 2],
                t[t.len() - 1]
            )?;
        }
        match self.peak_kib() {
            Some(k) if k >= 10 * 1024 => writeln!(f, "Peak memory: {:.1} MB.", k as f64 / 1024.0)?,
            Some(k) => writeln!(f, "Peak memory: {k} KB.")?,
            None => {}
        }
        if !self.hotspots.is_empty() {
            writeln!(f, "Where the time went (cProfile, own time):")?;
            for h in &self.hotspots {
                writeln!(
                    f,
                    "• {}: {:.3} s own, {:.3} s with what it calls, {} calls",
                    h.function, h.own, h.cumulative, h.calls
                )?;
            }
        }
        if let Some(first) = self.runs.first() {
            let out: Vec<&str> = first.stdout.lines().take(5).collect();
            if !out.is_empty() {
                writeln!(
                    f,
                    "It printed: {}{}",
                    out.join(" | "),
                    if first.stdout.lines().count() > 5 { " …" } else { "" }
                )?;
            }
        }
        for n in &self.notes {
            writeln!(f, "{n}")?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------
// Writing

/// How written code was checked.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Checked {
    /// The tool that accepted it.
    Passed(String),
    /// What the tool said.
    Failed(String),
    /// Why it was not checked (no toolchain).
    NotChecked(String),
}

/// Code Sigma wrote, and where it came from.
#[derive(Clone, Debug)]
pub struct Written {
    pub lang: Lang,
    pub code: String,
    /// "Sigma's own recipe for reading a file", "the example under “Reading a File” in …".
    pub source: String,
    pub checked: Checked,
    /// What the documentation shows the example printing, when it shows something.
    pub output: String,
}

/// Whether `code` compiles as a whole `lang` program (Python: compiles, and has no undefined
/// names when ruff is installed). Nothing is run.
pub fn check(lang: Lang, code: &str) -> Checked {
    let Ok(scratch) = Scratch::new() else { return Checked::NotChecked("no temporary folder".into()) };
    let file = scratch.path(&format!("main.{}", lang.ext()));
    if std::fs::write(&file, code).is_err() {
        return Checked::NotChecked("could not write a temporary file".into());
    }
    let none = |t: &str| Checked::NotChecked(format!("{t} is not installed"));
    let verdict = |tool: &str, r: std::io::Result<Ran>, errors: &dyn Fn(&Ran) -> Vec<Diagnostic>| match r {
        Ok(r) if r.ok() && errors(&r).iter().all(|d| d.severity != Severity::Error) => Checked::Passed(tool.into()),
        Ok(r) => {
            let first: Vec<String> = errors(&r)
                .iter()
                .filter(|d| d.severity == Severity::Error)
                .take(3)
                .map(|d| format!("line {}: {}", d.line, d.message))
                .collect();
            Checked::Failed(if first.is_empty() { tail(&r.all(), 4) } else { first.join("; ") })
        }
        Err(_) => none(tool),
    };
    match lang {
        Lang::Python => {
            let syntax = python_syntax(std::slice::from_ref(&file));
            if syntax.missing.is_some() {
                return none("Python");
            }
            if let Some(d) = syntax.diags.first() {
                return Checked::Failed(format!("line {}: {}", d.line, d.message));
            }
            if let Some(ruff) = find_tool("ruff", &["ruff"]) {
                let r = run(
                    Command::new(ruff)
                        .args(["check", "--no-cache", "--output-format=concise", "--select", "F821,F822,F823"])
                        .arg(&file),
                    CHECK_TIMEOUT,
                );
                if let Ok(r) = r {
                    let errs = parse_python_lint(&r.stdout, "ruff");
                    if let Some(d) = errs.first() {
                        return Checked::Failed(format!("line {}: {}", d.line, d.message));
                    }
                    return Checked::Passed("Python's compiler and ruff".into());
                }
            }
            Checked::Passed("Python's compiler".into())
        }
        Lang::Rust => {
            let Some(rustc) = find_tool("rustc", &["rustc"]) else { return none("rustc") };
            let r = run(
                Command::new(rustc)
                    .args([
                        "--edition",
                        "2021",
                        "--error-format=short",
                        "--emit=metadata",
                        "--crate-type",
                        "bin",
                        "-A",
                        "warnings",
                        "-o",
                    ])
                    .arg(scratch.path("out.rmeta"))
                    .arg(&file),
                CHECK_TIMEOUT,
            );
            verdict("rustc", r, &|r| parse_gnu(&r.stderr, "rustc"))
        }
        Lang::C | Lang::Cpp => {
            let Some((cc, msvc)) = c_compiler(lang) else { return none("a compiler") };
            let mut cmd = Command::new(&cc);
            if msvc {
                cmd.args(["/nologo", "/Zs"]).arg(if lang == Lang::C { "/TC" } else { "/std:c++20" }).arg(&file);
            } else {
                cmd.args(["-fsyntax-only", if lang == Lang::C { "-std=c17" } else { "-std=c++20" }]).arg(&file);
            }
            let name = Path::new(&cc).file_stem().map_or(cc.clone(), |s| s.to_string_lossy().to_string());
            verdict(&name, run(&mut cmd, CHECK_TIMEOUT), &|r| {
                if msvc {
                    parse_msvc(&r.all())
                } else {
                    parse_gnu(&r.stderr, "cc")
                }
            })
        }
        Lang::Dart => {
            let Some(dart) = find_tool("dart", &["dart", "dart.bat"]) else { return none("dart") };
            let r = run(Command::new(dart).args(["analyze", "--format=machine"]).arg(&file), CHECK_TIMEOUT);
            match r {
                Ok(r) => {
                    let errs: Vec<Diagnostic> =
                        parse_dart(&r.all()).into_iter().filter(|d| d.severity == Severity::Error).collect();
                    match errs.first() {
                        None => Checked::Passed("dart analyze".into()),
                        Some(d) => Checked::Failed(format!("line {}: {}", d.line, d.message)),
                    }
                }
                Err(_) => none("dart"),
            }
        }
    }
}

/// Common headers a C or C++ fragment may need.
const C_HEADERS: &str = "#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\n#include <stdbool.h>\n#include <stdint.h>\n#include <math.h>\n#include <ctype.h>\n#include <time.h>\n";
const CPP_HEADERS: &str = "#include <algorithm>\n#include <array>\n#include <cmath>\n#include <cstdint>\n#include <cstdio>\n#include <cstdlib>\n#include <cstring>\n#include <functional>\n#include <iostream>\n#include <map>\n#include <memory>\n#include <numeric>\n#include <optional>\n#include <set>\n#include <sstream>\n#include <string>\n#include <string_view>\n#include <unordered_map>\n#include <utility>\n#include <vector>\n";

/// The ways a documentation example could be a whole program, most faithful first: as it is,
/// with an empty `main` after it (it only declares things), or inside a `main` (it is
/// statements). The compiler decides which is right.
pub fn as_programs(lang: Lang, code: &str) -> Vec<String> {
    let has_main = match lang {
        Lang::Python => true,
        Lang::Rust => code.contains("fn main"),
        Lang::C | Lang::Cpp => code.contains("main("),
        Lang::Dart => code.contains("main("),
    };
    if has_main {
        return vec![code.to_string()];
    }
    // `use` / `import` / `#include` lines stay at the top.
    let (top, body): (Vec<&str>, Vec<&str>) = code.lines().partition(|l| {
        let t = l.trim_start();
        match lang {
            Lang::Rust => t.starts_with("use ") || t.starts_with("extern crate"),
            Lang::Dart => t.starts_with("import ") || t.starts_with("export "),
            _ => t.starts_with("#include") || t.starts_with("using namespace") || t.starts_with("#define"),
        }
    });
    let (top, body) = (top.join("\n"), body.join("\n"));
    let indent = |s: &str| {
        s.lines().map(|l| if l.is_empty() { String::new() } else { format!("    {l}") }).collect::<Vec<_>>().join("\n")
    };
    match lang {
        Lang::Rust => {
            vec![format!("{code}\n\nfn main() {{}}\n"), format!("{top}\n\nfn main() {{\n{}\n}}\n", indent(&body))]
        }
        Lang::Dart => {
            vec![format!("{code}\n\nvoid main() {{}}\n"), format!("{top}\n\nvoid main() {{\n{}\n}}\n", indent(&body))]
        }
        Lang::C | Lang::Cpp => {
            let headers = if lang == Lang::C { C_HEADERS } else { CPP_HEADERS };
            vec![
                format!("{top}\n{code_only}\n\nint main(void) {{ return 0; }}\n", code_only = body),
                format!("{headers}{top}\n{body}\n\nint main(void) {{ return 0; }}\n"),
                format!("{top}\n\nint main(void) {{\n{}\n    return 0;\n}}\n", indent(&body)),
                format!("{headers}{top}\n\nint main(void) {{\n{}\n    return 0;\n}}\n", indent(&body)),
            ]
        }
        Lang::Python => vec![code.to_string()],
    }
}

/// A Rust/C/C++/Dart/Python name for a task: "reverses a string" -> reverse_string
/// (reverseString in Dart).
pub fn function_name(lang: Lang, task: &str) -> String {
    const SKIP: &[&str] = &[
        "a", "an", "the", "of", "to", "in", "and", "that", "which", "it", "its", "given", "from", "for", "with",
        "each", "all", "my", "some",
    ];
    let mut ws: Vec<String> = task
        .split(|c: char| !c.is_alphanumeric())
        .map(str::to_lowercase)
        // ASCII words only: the name must be an identifier in every language.
        .filter(|w| {
            !w.is_empty()
                && !SKIP.contains(&w.as_str())
                && w.starts_with(|c: char| c.is_ascii_alphabetic())
                && w.chars().all(|c| c.is_ascii_alphanumeric())
        })
        .take(3)
        .collect();
    if ws.is_empty() {
        ws.push("solve".into());
    }
    // A single word could be a keyword ("print", "class", "return"): it gets a verb's company.
    if ws.len() == 1 && KEYWORDS.contains(&ws[0].as_str()) {
        ws.insert(0, "do".into());
    }
    // "reverses" -> reverse, "sorts" -> sort, "checks" -> check.
    if let Some(first) = ws.first_mut() {
        if first.ends_with("ies") && first.len() > 4 {
            *first = format!("{}y", &first[..first.len() - 3]);
        } else if ["sses", "xes", "zes", "ches", "shes"].iter().any(|e| first.ends_with(e)) {
            first.truncate(first.len() - 2);
        } else if first.ends_with('s') && !first.ends_with("ss") && first.len() > 3 {
            first.pop();
        }
    }
    if lang == Lang::Dart {
        let mut out = ws[0].clone();
        for w in &ws[1..] {
            let mut c = w.chars();
            if let Some(f) = c.next() {
                out.push(f.to_ascii_uppercase());
                out.extend(c);
            }
        }
        out
    } else {
        ws.join("_")
    }
}

/// Words that are keywords (or `main`) in one of the languages Sigma writes.
const KEYWORDS: &[&str] = &[
    "main",
    "if",
    "else",
    "elif",
    "while",
    "do",
    "for",
    "in",
    "is",
    "not",
    "and",
    "or",
    "def",
    "class",
    "return",
    "import",
    "from",
    "as",
    "with",
    "try",
    "except",
    "finally",
    "raise",
    "yield",
    "lambda",
    "pass",
    "break",
    "continue",
    "global",
    "nonlocal",
    "del",
    "assert",
    "async",
    "await",
    "none",
    "true",
    "false",
    "print",
    "fn",
    "let",
    "mut",
    "match",
    "impl",
    "trait",
    "struct",
    "enum",
    "type",
    "use",
    "mod",
    "pub",
    "self",
    "super",
    "crate",
    "loop",
    "move",
    "ref",
    "static",
    "const",
    "unsafe",
    "where",
    "dyn",
    "int",
    "char",
    "void",
    "long",
    "short",
    "float",
    "double",
    "signed",
    "unsigned",
    "switch",
    "case",
    "default",
    "goto",
    "sizeof",
    "typedef",
    "union",
    "extern",
    "register",
    "volatile",
    "auto",
    "new",
    "delete",
    "this",
    "throw",
    "catch",
    "template",
    "typename",
    "namespace",
    "operator",
    "private",
    "public",
    "protected",
    "virtual",
    "friend",
    "inline",
    "var",
    "final",
    "late",
    "required",
    "dynamic",
    "extends",
    "implements",
    "mixin",
    "library",
    "part",
    "show",
    "hide",
    "export",
    "external",
    "factory",
    "get",
    "set",
    "rethrow",
    "covariant",
];

/// What a task may say inside a comment or docstring of written code: one line, with no way
/// to end the comment or string it sits in and nothing that reads as an escape, at most 200
/// characters. So whatever the request said, the code around it stays as written.
pub fn comment_text(task: &str) -> String {
    let line: String = task
        .chars()
        .map(|c| if c.is_control() || matches!(c, '\u{2028}' | '\u{2029}') { ' ' } else { c })
        .map(|c| match c {
            '"' => '\'',
            '\\' => '/',
            c => c,
        })
        .collect();
    let mut text = line.split_whitespace().collect::<Vec<_>>().join(" ");
    while text.contains("*/") || text.contains("/*") {
        text = text.replace("*/", "* /").replace("/*", "/ *");
    }
    text.chars().take(200).collect()
}

/// A compiling function to fill in, with a `main` that calls it. `name` should come from
/// [`function_name`]; `task` is made safe for a comment with [`comment_text`].
pub fn skeleton(lang: Lang, name: &str, task: &str) -> String {
    let task = comment_text(task);
    match lang {
        Lang::Python => format!(
            "def {name}(*args):\n    \"\"\"{task}.\"\"\"\n    raise NotImplementedError(\"{name}\")\n\n\nif __name__ == \"__main__\":\n    print({name}())\n"
        ),
        Lang::Rust => format!("/// {task}.\nfn {name}() {{\n    todo!(\"{name}\")\n}}\n\nfn main() {{\n    {name}();\n}}\n"),
        Lang::C => format!("#include <stdio.h>\n\n/* {task}. */\nstatic int {name}(void) {{\n    /* TODO */\n    return 0;\n}}\n\nint main(void) {{\n    printf(\"%d\\n\", {name}());\n    return 0;\n}}\n"),
        Lang::Cpp => format!("#include <iostream>\n\n// {task}.\nint {name}() {{\n    // TODO\n    return 0;\n}}\n\nint main() {{\n    std::cout << {name}() << '\\n';\n    return 0;\n}}\n"),
        Lang::Dart => format!("/// {task}.\nint {name}() {{\n  throw UnimplementedError('{name}');\n}}\n\nvoid main() {{\n  print({name}());\n}}\n"),
    }
}

/// The recipe a task asks for: every group of its words is in the task; of several, the one
/// with the most groups.
pub fn find_recipe(task: &str) -> Option<&'static Recipe> {
    let ws: Vec<String> = docs::words(task);
    let stem = |k: &str| docs::words(k).into_iter().next().unwrap_or_default();
    RECIPES
        .iter()
        .filter(|r| r.keys.iter().all(|group| group.iter().any(|k| ws.contains(&stem(k)))))
        .max_by_key(|r| (r.keys.len(), std::cmp::Reverse(RECIPES.iter().position(|x| std::ptr::eq(x, *r)))))
}

/// Writes a `lang` program for `task` (see the module's documentation): a recipe of Sigma's,
/// else the documentation example the compiler accepts, else a skeleton.
pub fn write(lang: Lang, task: &str, docs: Option<&Store>) -> Written {
    if let Some(r) = find_recipe(task) {
        let code = r.code[lang.index()].to_string();
        let checked = check(lang, &code);
        return Written {
            lang,
            code,
            source: format!("Sigma's own program for “{}”", r.name),
            checked,
            output: r.prints.to_string(),
        };
    }
    if let Some(d) = docs {
        let examples = d.examples(task, lang.doc_lang(), 8);
        // Every way every example could be a program, checked on all cores; the first (best
        // example, most faithful way) that compiles wins.
        let tries: Vec<(usize, String)> = examples
            .iter()
            .enumerate()
            .flat_map(|(i, x)| as_programs(lang, &x.code).into_iter().map(move |p| (i, p)))
            .collect();
        let results: Vec<Checked> = tries.par_iter().map(|(_, p)| check(lang, p)).collect();
        let from = |i: usize| {
            let x = &examples[i];
            let under = if x.page.is_empty() || x.page == x.title {
                format!("“{}”", x.title)
            } else {
                format!("“{}” ({})", x.title, x.page)
            };
            format!("the example under {under} in {}", x.label)
        };
        if let Some(k) = results.iter().position(|c| matches!(c, Checked::Passed(_))) {
            let (i, code) = &tries[k];
            return Written {
                lang,
                code: code.clone(),
                source: from(*i),
                checked: results[k].clone(),
                output: examples[*i].output.clone(),
            };
        }
        if let (Some(k), true) = (results.iter().position(|c| matches!(c, Checked::NotChecked(_))), !tries.is_empty()) {
            let (i, code) = &tries[k];
            return Written {
                lang,
                code: code.clone(),
                source: from(*i),
                checked: results[k].clone(),
                output: examples[*i].output.clone(),
            };
        }
    }
    let name = function_name(lang, task);
    let task_text = {
        let mut c = task.trim().chars();
        c.next().map(|f| f.to_uppercase().collect::<String>() + c.as_str()).unwrap_or_default()
    };
    let code = skeleton(lang, &name, &task_text);
    let checked = check(lang, &code);
    Written { lang, code, source: "only a skeleton".into(), checked, output: String::new() }
}

impl std::fmt::Display for Written {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.source == "only a skeleton" {
            writeln!(
                f,
                "I have no program of my own and no documentation example for that in {}, and I don't make up code without one. Here is a skeleton to fill in:",
                self.lang.name()
            )?;
        } else {
            writeln!(f, "Here is {} code, from {}.", self.lang.name(), self.source)?;
        }
        match &self.checked {
            Checked::Passed(t) => writeln!(f, "Checked: {t} accepts it.")?,
            Checked::Failed(why) => writeln!(f, "Careful: it does not compile as it is ({why}).")?,
            Checked::NotChecked(why) => writeln!(f, "Not checked: {why}.")?,
        }
        writeln!(f, "```{}\n{}\n```", self.lang.doc_lang().replace("c++", "cpp"), self.code.trim_end())?;
        if !self.output.trim().is_empty() {
            writeln!(f, "It prints: {}", self.output.trim().lines().take(5).collect::<Vec<_>>().join(" | "))?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------
// Requests

/// Something the user asked Sigma to do with code.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Request {
    /// "write a python function that reverses a string".
    Write { lang: Lang, task: String },
    /// "assess C:\code\main.py", "check ~/proj and run its tests".
    Assess { path: PathBuf, tests: bool },
    /// "profile prog.rs 5 times with 1000".
    Profile { path: PathBuf, args: Vec<String>, runs: usize },
}

const WRITE_VERBS: &[&str] = &["write", "generate", "create", "make", "code", "implement", "give", "show"];
const ASSESS_VERBS: &[&str] = &["assess", "check", "review", "lint", "analyze", "analyse", "audit", "inspect", "test"];
const PROFILE_VERBS: &[&str] = &["profile", "time", "benchmark", "bench", "measure"];
const KINDS: &[&str] = &["program", "function", "code", "script", "snippet", "example", "method", "routine", "app"];

/// Whether `s` names a file or folder: it exists, or it is written like a path to a source file.
fn path_like(s: &str) -> bool {
    !s.is_empty()
        && (Path::new(s).exists() || s.contains('/') || s.contains('\\') || Lang::from_path(Path::new(s)).is_some())
}

/// The path to build, run or read on the user's word, resolved: `..` and links followed, so
/// what is named is what is used, and absolute, so it can never read as a program's option
/// ("-c …"). It must be a file or folder (not a device or a pipe), a file must be source code
/// of a language Sigma knows, and nothing in the system's own folders is built or run.
pub fn guard_path(path: &Path) -> Result<PathBuf, String> {
    let real = std::fs::canonicalize(path).map_err(|_| format!("I can't find {}.", path.display()))?;
    let real = plain_path(real);
    let meta = std::fs::metadata(&real).map_err(|_| format!("I can't find {}.", path.display()))?;
    if !meta.is_file() && !meta.is_dir() {
        return Err(format!("{} is not a file or a folder.", path.display()));
    }
    if meta.is_file() && Lang::from_path(&real).is_none() {
        return Err(format!(
            "I can't tell what language {} is in: I know Python, Rust, C, C++ and Dart.",
            path.display()
        ));
    }
    if system_path(&real) {
        return Err(format!("I won't build or run anything in {}: it belongs to the system.", real.display()));
    }
    Ok(real)
}

/// Whether `path` (resolved) is in one of the system's own folders.
fn system_path(path: &Path) -> bool {
    if path.parent().is_none() {
        return true; // a drive or the root itself
    }
    #[cfg(unix)]
    {
        const SYSTEM: &[&str] = &[
            "/dev",
            "/proc",
            "/sys",
            "/etc",
            "/boot",
            "/bin",
            "/sbin",
            "/lib",
            "/lib32",
            "/lib64",
            "/usr/bin",
            "/usr/sbin",
            "/usr/lib",
            "/usr/libexec",
            "/usr/share",
            "/System",
            "/Library",
            "/private/etc",
            "/private/var/db",
        ];
        SYSTEM.iter().any(|s| path.starts_with(s))
    }
    #[cfg(windows)]
    {
        ["SystemRoot", "windir", "ProgramFiles", "ProgramFiles(x86)", "ProgramData"]
            .iter()
            .filter_map(std::env::var_os)
            .map(PathBuf::from)
            .any(|dir| path.starts_with(&dir))
    }
    #[cfg(not(any(unix, windows)))]
    false
}

/// A resolved Windows path without the `\\?\` prefix canonicalizing adds, which compilers and
/// interpreters may not take. Elsewhere, the path as it is.
fn plain_path(path: PathBuf) -> PathBuf {
    #[cfg(windows)]
    {
        let text = path.to_string_lossy();
        if let Some(rest) = text.strip_prefix(r"\\?\") {
            if rest.as_bytes().get(1) == Some(&b':') {
                return PathBuf::from(rest);
            }
        }
    }
    path
}

/// `~` is the user's home folder.
fn expand(p: &str) -> PathBuf {
    if let Some(rest) = p.strip_prefix("~/").or_else(|| p.strip_prefix("~\\")) {
        if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
            return PathBuf::from(home).join(rest);
        }
    }
    PathBuf::from(p)
}

/// The path at the start of `rest` (quoted, or the longest run of words that exists, or the
/// first word) and the words after it.
fn split_path(rest: &str) -> Option<(String, Vec<String>)> {
    let rest = rest.trim();
    for q in ['"', '\'', '`'] {
        if let Some(r) = rest.strip_prefix(q) {
            let end = r.find(q)?;
            return Some((r[..end].to_string(), r[end + 1..].split_whitespace().map(String::from).collect()));
        }
    }
    let words: Vec<&str> = rest.split_whitespace().collect();
    for n in (1..=words.len()).rev() {
        let candidate = words[..n].join(" ");
        if expand(&candidate).exists() {
            return Some((candidate, words[n..].iter().map(|s| s.to_string()).collect()));
        }
    }
    let first = words.first()?.trim_end_matches(['?', '.', ',', '!']);
    Some((first.to_string(), words[1..].iter().map(|s| s.to_string()).collect()))
}

/// Reads a request to write, assess or profile code. `None` for anything else, so the caller
/// can answer it another way.
pub fn parse_request(text: &str) -> Option<Request> {
    let t = text.trim().trim_end_matches(['?', '!']).trim();
    let t = t.strip_prefix("sigma,").or_else(|| t.strip_prefix("Sigma,")).unwrap_or(t).trim();
    let t = t.strip_prefix("please ").or_else(|| t.strip_prefix("Please ")).unwrap_or(t).trim();
    let (verb, rest) = t.split_once(char::is_whitespace).unwrap_or((t, ""));
    let verb = verb.to_lowercase();
    let rest = rest.trim();
    // "assess the code in X", "check my file X", "run the tests in X".
    fn strip_fillers(mut r: &str) -> &str {
        let fillers = [
            "the code in ",
            "my code in ",
            "the code at ",
            "code in ",
            "the file ",
            "my file ",
            "the folder ",
            "my folder ",
            "the project ",
            "my project ",
            "the program ",
            "my program ",
            "the tests in ",
            "the tests of ",
            "tests in ",
            "tests of ",
            "the tests for ",
            "how fast ",
            "how long ",
            "the speed of ",
            "the performance of ",
            "file ",
            "folder ",
            "project ",
            "program ",
        ];
        loop {
            match fillers.iter().find_map(|f| crate::web::strip_prefix_ci(r, f)) {
                Some(rest) => r = rest,
                None => return r,
            }
        }
    }
    if verb == "run" {
        let lower = rest.to_lowercase();
        if lower.starts_with("the tests") || lower.starts_with("tests") {
            let (p, _) = split_path(strip_fillers(rest))?;
            return path_like(&p).then(|| Request::Assess { path: expand(&p), tests: true });
        }
        return None;
    }
    if ASSESS_VERBS.contains(&verb.as_str()) {
        let (p, after) = split_path(strip_fillers(rest))?;
        if !path_like(&p) {
            return None;
        }
        let after = after.join(" ").to_lowercase();
        let tests = verb == "test" || after.contains("test");
        return Some(Request::Assess { path: expand(&p), tests });
    }
    if PROFILE_VERBS.contains(&verb.as_str()) {
        let (p, after) = split_path(strip_fillers(rest))?;
        if !path_like(&p) {
            return None;
        }
        let mut runs = 5;
        let mut args = Vec::new();
        let mut i = 0;
        while i < after.len() {
            let w = after[i].to_lowercase();
            if let (Ok(n), Some(next)) = (w.parse::<usize>(), after.get(i + 1).map(|s| s.to_lowercase())) {
                if next == "times" || next == "runs" {
                    runs = n;
                    i += 2;
                    continue;
                }
            }
            if (w == "with" || w == "using") && after.get(i + 1).is_some_and(|n| n.starts_with("arg")) {
                i += 2;
                continue;
            }
            if ["with", "and", "--", "args", "arguments"].contains(&w.as_str()) && args.is_empty() {
                i += 1;
                continue;
            }
            args.push(after[i].clone());
            i += 1;
        }
        return Some(Request::Profile { path: expand(&p), args, runs });
    }
    if WRITE_VERBS.contains(&verb.as_str()) {
        let words: Vec<String> =
            rest.split_whitespace().map(|w| w.trim_matches(|c: char| ",.:;!?\"'`".contains(c)).to_string()).collect();
        let lower: Vec<String> = words.iter().map(|w| w.to_lowercase()).collect();
        // The language: a known name; a bare "c" only beside "a", "in", "using" or a kind of code.
        let at = lower.iter().enumerate().position(|(i, w)| match Lang::from_word(w) {
            Some(Lang::C) => {
                let prev = i.checked_sub(1).map(|p| lower[p].as_str());
                let next = lower.get(i + 1).map(String::as_str);
                matches!(prev, Some("a" | "in" | "using" | "with")) || next.is_some_and(|n| KINDS.contains(&n))
            }
            Some(_) => w != "code" && w != "py" || i > 0,
            None => false,
        })?;
        let lang = Lang::from_word(&lower[at])?;
        // The task: after the first "that", "which", "to" or "for" past the language or kind;
        // otherwise every word that is not the request itself.
        let kind_at = lower.iter().position(|w| KINDS.contains(&w.as_str()));
        let from = at.max(kind_at.unwrap_or(0));
        let task: Vec<&str> = match lower
            .iter()
            .enumerate()
            .skip(from + 1)
            .find(|(_, w)| ["that", "which", "to", "for", "who"].contains(&w.as_str()))
        {
            Some((i, _)) => words[i + 1..].iter().map(String::as_str).collect(),
            None => words
                .iter()
                .zip(&lower)
                .enumerate()
                .filter(|(i, (_, l))| {
                    *i != at
                        && !KINDS.contains(&l.as_str())
                        && !["a", "an", "the", "me", "some", "in", "using", "with"].contains(&l.as_str())
                })
                .map(|(_, (w, _))| w.as_str())
                .collect(),
        };
        // "… in python" at the end of the task is the language again.
        let mut task = task.join(" ");
        for tail in [format!(" in {}", lower[at]), format!(" using {}", lower[at])] {
            if let Some(kept) = crate::web::strip_suffix_ci(&task, &tail) {
                task = kept.to_string();
            }
        }
        if task.trim().is_empty() {
            return None;
        }
        return Some(Request::Write { lang, task: task.trim().to_string() });
    }
    None
}

/// Carries out a request to write, assess or profile code typed by the user on this device,
/// and says what came of it. `None` when `text` is not such a request.
pub fn respond(text: &str, docs: Option<&Store>) -> Option<String> {
    Some(match parse_request(text)? {
        Request::Write { lang, task } => write(lang, &task, docs).to_string(),
        Request::Assess { path, tests } => match assess(&path, docs, tests) {
            Ok(a) => a.to_string(),
            Err(e) => e,
        },
        Request::Profile { path, args, runs } => match profile(&path, &args, runs, Duration::from_secs(60)) {
            Ok(p) => p.to_string(),
            Err(e) => e,
        },
    })
}

impl crate::SigmaEngine {
    /// [`respond`] with this engine's documentation pack. It compiles and runs programs, so
    /// only hosts acting on their own user's request call it (never for remote chats).
    pub fn code_request(&self, text: &str) -> Option<String> {
        respond(text, self.docs().map(|d| d.as_ref()))
    }
}
