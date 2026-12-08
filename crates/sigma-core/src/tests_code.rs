use crate::code::{self, Checked, Lang, Request, Severity};
use crate::docs::{self, Source, Store};
use crate::SigmaEngine;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

/// Whether a tool runs here; tests that need it say so and pass when it is missing.
fn has(tool: &str) -> bool {
    Command::new(tool).arg("--version").output().is_ok_and(|o| o.status.success())
}

fn toolchain(lang: Lang) -> bool {
    match lang {
        Lang::Python => has("python3") || has("python"),
        Lang::Rust => has("rustc"),
        Lang::C => has("gcc") || has("clang") || has("cc"),
        Lang::Cpp => has("g++") || has("clang++") || has("c++"),
        Lang::Dart => has("dart"),
    }
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("sigma-code-test-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn every_recipe_compiles_and_prints_what_it_says() {
    for lang in Lang::ALL {
        if !toolchain(lang) {
            eprintln!("skipping {}: no toolchain", lang.name());
            continue;
        }
        let dir = scratch(&format!("recipes-{}", lang.ext()));
        for r in code::RECIPES {
            let src = r.code[Lang::ALL.iter().position(|l| *l == lang).unwrap()];
            if let c @ (Checked::Failed(_) | Checked::NotChecked(_)) = code::check(lang, src) {
                panic!("{} {}: {c:?}", lang.name(), r.name);
            }
            let file = dir.join(format!("{}.{}", r.name.replace(' ', "_"), lang.ext()));
            std::fs::write(&file, src).unwrap();
            let p = code::profile(&file, &[], 1, Duration::from_secs(60))
                .unwrap_or_else(|e| panic!("{} {}: {e}", lang.name(), r.name));
            let out = &p.runs[0].stdout;
            assert!(out.contains(r.prints), "{} {}: printed {out:?}", lang.name(), r.name);
        }
        let _ = std::fs::remove_dir_all(dir);
    }
}

#[test]
fn tasks_find_their_recipe() {
    let name = |t: &str| code::find_recipe(t).map(|r| r.name);
    assert_eq!(name("reverses a string"), Some("reverse a string"));
    assert_eq!(name("read a file"), Some("read a file"));
    assert_eq!(name("counts the lines in a file"), Some("count the lines of a file"));
    assert_eq!(name("sorts a list of numbers"), Some("sort numbers"));
    assert_eq!(name("checks whether a number is prime"), Some("check for a prime number"));
    assert_eq!(name("counts how often each word occurs"), Some("count words"));
    assert_eq!(name("saves text to a file"), Some("write a file"));
    assert_eq!(name("prints hello world"), Some("hello world"));
    assert_eq!(name("asks the user for their name"), Some("read input from the user"));
    assert_eq!(name("parses json from a web api"), None);
    assert_eq!(code::function_name(Lang::Rust, "reverses a string"), "reverse_string");
    assert_eq!(code::function_name(Lang::Dart, "matches the patterns"), "matchPatterns");
}

#[test]
fn requests_are_read() {
    let p = code::parse_request;
    assert_eq!(
        p("write a python function that reverses a string"),
        Some(Request::Write { lang: Lang::Python, task: "reverses a string".into() })
    );
    assert_eq!(
        p("Write Rust code to read a file."),
        Some(Request::Write { lang: Lang::Rust, task: "read a file".into() })
    );
    assert_eq!(
        p("write a c program that counts words"),
        Some(Request::Write { lang: Lang::C, task: "counts words".into() })
    );
    assert_eq!(p("write fizzbuzz in c++"), Some(Request::Write { lang: Lang::Cpp, task: "fizzbuzz".into() }));
    assert_eq!(
        p("write a hello world program in dart"),
        Some(Request::Write { lang: Lang::Dart, task: "hello world".into() })
    );
    assert_eq!(p("write me a poem"), None);
    assert_eq!(p("make a cup of tea"), None);
    assert_eq!(p("assess src/main.rs"), Some(Request::Assess { path: "src/main.rs".into(), tests: false }));
    assert_eq!(
        p("check the code in C:\\code\\app.py and run its tests"),
        Some(Request::Assess { path: "C:\\code\\app.py".into(), tests: true })
    );
    assert_eq!(p("run the tests in ./proj/"), Some(Request::Assess { path: "./proj/".into(), tests: true }));
    assert_eq!(p("check the weather"), None);
    assert_eq!(
        p("profile bench.c 3 times with 1000 2000"),
        Some(Request::Profile { path: "bench.c".into(), args: vec!["1000".into(), "2000".into()], runs: 3 })
    );
    assert_eq!(p("time \"my prog.py\""), Some(Request::Profile { path: "my prog.py".into(), args: vec![], runs: 5 }));
    assert_eq!(p("what time is it"), None);
}

#[test]
fn tool_output_is_read() {
    let d = code::parse_gnu(
        "C:\\x\\a.c:3:5: warning: unused variable 'y' [-Wunused-variable]\na.c:9: error: expected ';'\n",
        "gcc",
    );
    assert_eq!(d.len(), 2);
    assert_eq!((d[0].file.as_str(), d[0].line, d[0].col, d[0].severity), ("C:\\x\\a.c", 3, 5, Severity::Warning));
    assert_eq!((d[1].line, d[1].severity), (9, Severity::Error));
    let r = code::parse_gnu("src/main.rs:4:13: error[E0308]: mismatched types\n", "rustc");
    assert_eq!(r[0].message, "[E0308] mismatched types");
    let py = code::parse_python_lint(
        "a.py:1:8: F401 [*] `os` imported but unused\na.py:3:1: F821 Undefined name `x`\n",
        "ruff",
    );
    assert_eq!((py[0].severity, py[1].severity), (Severity::Warning, Severity::Error));
    assert_eq!(py[0].message, "F401 `os` imported but unused");
    let ms = code::parse_msvc("a.cpp(12): warning C4100: 'x': unreferenced formal parameter\n");
    assert_eq!((ms[0].line, ms[0].severity), (12, Severity::Warning));
    assert!(ms[0].message.ends_with("[C4100]"));
    let dart = code::parse_dart("ERROR|COMPILE_TIME_ERROR|UNDEFINED_IDENTIFIER|/p/a.dart|3|5|1|Undefined name 'x'.\n");
    assert_eq!((dart[0].line, dart[0].severity), (3, Severity::Error));
    let prof = "   ncalls  tottime  percall  cumtime  percall filename:lineno(function)\n      100    0.250    0.003    0.300    0.003 a.py:3(slow)\n        1    0.010    0.010    0.310    0.310 a.py:9(main)\n\n";
    let h = code::parse_cprofile(prof);
    assert_eq!(h.len(), 2);
    assert_eq!((h[0].function.as_str(), h[0].own), ("a.py:3(slow)", 0.25));
}

#[test]
fn own_checks_follow_the_documentation() {
    let py = "def f(x=[]):\n    try:\n        return eval(x)\n    except:\n        pass\n# eval( in a comment\n";
    let d = code::own_checks(Path::new("a.py"), py, Lang::Python, None);
    let lines: Vec<u32> = d.iter().map(|d| d.line).collect();
    assert_eq!(lines, [1, 3, 4], "{d:?}");
    let c = "#include <stdio.h>\nint main(void) { char b[8]; gets(b); strcpy(b, \"x\"); return 0; }\n";
    let d = code::own_checks(Path::new("a.c"), c, Lang::C, None);
    assert!(d.iter().any(|d| d.severity == Severity::Error && d.message.starts_with("gets")));
    assert!(d.iter().any(|d| d.message.starts_with("strcpy")));
    let rs = "fn main() {\n    let a: i32 = \"1\".parse().unwrap();\n    let b: i32 = \"2\".parse().unwrap();\n}\n";
    let d = code::own_checks(Path::new("a.rs"), rs, Lang::Rust, None);
    assert_eq!(d.len(), 1, "said once per file: {d:?}");
    assert!(d[0].message.contains("2 times"));
}

#[test]
fn assessing_runs_the_real_tools() {
    let dir = scratch("assess");
    if toolchain(Lang::Python) {
        let f = dir.join("bad.py");
        std::fs::write(&f, "def f(:\n    pass\n").unwrap();
        let a = code::assess(&f, None, false).unwrap();
        assert!(
            a.diagnostics.iter().any(|d| d.severity == Severity::Error && d.tool == "python" && d.line == 1),
            "{a}"
        );
        let ok = dir.join("ok.py");
        std::fs::write(&ok, "def add(a, b):\n    return a + b\n").unwrap();
        let a = code::assess(&ok, None, false).unwrap();
        assert_eq!(a.count(Severity::Error), 0, "{a}");
    }
    if toolchain(Lang::C) {
        let f = dir.join("bad.c");
        std::fs::write(
            &f,
            "#include <stdio.h>\nint main(void) {\n    int unused;\n    char b[4];\n    gets(b);\n    return 0;\n}\n",
        )
        .unwrap();
        let a = code::assess(&f, None, false).unwrap();
        let text = a.to_string();
        assert!(a.diagnostics.iter().any(|d| d.line == 3 && d.message.contains("unused")), "{text}");
        // gcc already objects to gets (C17 has no gets); Sigma's rule is not said twice.
        assert_eq!(a.diagnostics.iter().filter(|d| d.line == 5 && d.message.contains("gets")).count(), 1, "{text}");
    }
    if toolchain(Lang::Rust) {
        let f = dir.join("bad.rs");
        std::fs::write(&f, "fn main() {\n    let x: i32 = \"no\";\n    println!(\"{x}\");\n}\n").unwrap();
        let a = code::assess(&f, None, false).unwrap();
        assert!(a.diagnostics.iter().any(|d| d.severity == Severity::Error && d.line == 2), "{a}");
        // A single file's #[test]s run with `rustc --test`.
        let t = dir.join("tested.rs");
        std::fs::write(&t, "pub fn two() -> i32 { 2 }\n#[test]\nfn it_is_two() { assert_eq!(two(), 2); }\n").unwrap();
        let a = code::assess(&t, None, true).unwrap();
        assert!(a.tests.as_ref().is_some_and(|t| t.passed), "{a}");
    }
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn profiling_times_runs_and_finds_hot_functions() {
    let dir = scratch("profile");
    if toolchain(Lang::Python) {
        let f = dir.join("slow.py");
        std::fs::write(&f, "def slow():\n    return sum(i * i for i in range(200000))\n\nfor _ in range(5):\n    slow()\nprint('done')\n").unwrap();
        let p = code::profile(&f, &[], 3, Duration::from_secs(60)).unwrap();
        assert_eq!(p.runs.len(), 3);
        assert!(p.median().is_some());
        assert!(p.hotspots.iter().any(|h| h.function.contains("slow")), "{p}");
        assert!(p.to_string().contains("It printed: done"), "{p}");
    }
    if toolchain(Lang::C) {
        let f = dir.join("alloc.c");
        std::fs::write(&f, "#include <stdlib.h>\n#include <string.h>\n#include <stdio.h>\nint main(int argc, char **argv) {\n    size_t n = (size_t)atoi(argc > 1 ? argv[1] : \"1\") << 20;\n    char *p = malloc(n);\n    memset(p, 1, n);\n    printf(\"%d\\n\", p[n - 1]);\n    free(p);\n    return 0;\n}\n").unwrap();
        let p = code::profile(&f, &["64".to_string()], 2, Duration::from_secs(60)).unwrap();
        assert_eq!(p.runs.len(), 2);
        assert!(p.runs.iter().all(|r| r.ok()), "{p}");
        if cfg!(unix) {
            assert!(p.peak_kib().unwrap() >= 60 * 1024, "{p}");
        }
        // A program that does not stop is stopped.
        let hang = dir.join("hang.c");
        std::fs::write(&hang, "int main(void) { for (;;) {} }\n").unwrap();
        let p = code::profile(&hang, &[], 3, Duration::from_millis(300)).unwrap();
        assert_eq!(p.runs.len(), 1);
        assert!(p.runs[0].timed_out);
    }
    let _ = std::fs::remove_dir_all(dir);
}

const RUST_BOOK: &str = "# Reading a File

Now we’ll add functionality to read the file specified in the `file_path` argument.

```rust
use std::fs;

fn read_poem(path: &str) -> String {
    fs::read_to_string(path).expect(\"Should have been able to read the file\")
}
```

## Does Not Compile

```rust,ignore,does_not_compile
let s = String::from(\"x\") +;
```

## Listing

```rust
{{#rustdoc_include ../listings/ch12/listing-12-04/src/main.rs:here}}
```
";

const LISTING: &str = "use std::env;
// ANCHOR: here
fn main() {
    let args: Vec<String> = env::args().collect();
    println!(\"{}\", args.len());
}
// ANCHOR_END: here
";

const PYTHON_DOCS: &str = "Fancier Output Formatting
*************************

Formatted string literals let you include the value of Python expressions:

   >>> import math
   >>> print(f'The value of pi is approximately {math.pi:.3f}.')
   The value of pi is approximately 3.142.

datetime.utcnow()

   Return the current UTC date and time.

   Deprecated since version 3.12: Use datetime.now() with UTC instead.

Reading files
=============

To read a file's contents, call it like this:

   with open('workfile', encoding='utf-8') as f:
       read_data = f.read()
";

const CPP_PAGE: &str = "<html><head><title>std::random_shuffle, std::shuffle - cppreference.com</title></head>
<body><div id=\"mw-content-text\"><table class=\"t-dcl-begin\"><tr><td><span class=\"t-mark\">(deprecated in C++14)</span>
<span class=\"t-mark\">(removed in C++17)</span></td></tr></table>
<p>Reorders the elements in the given range such that each possible permutation has equal probability.</p>
<h3>Example</h3><div class=\"t-example\"><div dir=\"ltr\" class=\"mw-geshi\"><div class=\"cpp source-cpp\"><pre class=\"de1\"><span class=\"co2\">#include &lt;iostream&gt;</span>
<span class=\"kw4\">int</span> main<span class=\"br0\">(</span><span class=\"br0\">)</span> <span class=\"br0\">{</span> std::<span class=\"me2\">cout</span> <span class=\"sy1\">&lt;&lt;</span> <span class=\"st0\">\"shuffled\\n\"</span><span class=\"sy4\">;</span> <span class=\"br0\">}</span></pre></div></div>
<p>Possible output:</p><div dir=\"ltr\" class=\"mw-geshi\"><div class=\"text source-text\"><pre class=\"de1\">shuffled</pre></div></div></div>
</div></body></html>";

#[test]
fn documentation_examples_are_kept() {
    let dir = scratch("examples");
    let book = dir.join("book/src");
    std::fs::create_dir_all(&book).unwrap();
    std::fs::create_dir_all(dir.join("book/listings/ch12/listing-12-04/src")).unwrap();
    std::fs::write(dir.join("book/listings/ch12/listing-12-04/src/main.rs"), LISTING).unwrap();
    let rust = docs::markdown_examples(RUST_BOOK, Some(&book));
    assert_eq!(rust.len(), 2, "the broken example is left out: {rust:?}");
    assert_eq!(rust[0].title, "Reading a File");
    assert!(rust[1].code.starts_with("use std::env;") && !rust[1].code.contains("ANCHOR"), "{:?}", rust[1].code);

    let py = docs::sphinx_examples(PYTHON_DOCS);
    assert_eq!(py.len(), 2, "{py:?}");
    assert_eq!(py[0].code, "import math\nprint(f'The value of pi is approximately {math.pi:.3f}.')");
    assert_eq!(py[0].output, "The value of pi is approximately 3.142.");
    assert_eq!(py[1].title, "Reading files");
    assert!(py[1].code.starts_with("with open('workfile'"));
    let topics = docs::read_sphinx_text(PYTHON_DOCS);
    let utcnow = topics.iter().find(|t| t.keys.contains(&"datetime.utcnow".to_string())).unwrap();
    assert!(utcnow.deprecated.as_deref().unwrap().starts_with("Deprecated since version 3.12"));

    let cpp = docs::cppreference_examples(CPP_PAGE);
    assert_eq!(cpp.len(), 1);
    assert!(cpp[0].code.contains("#include <iostream>") && cpp[0].code.contains("std::cout << \"shuffled\\n\";"));
    assert_eq!(cpp[0].output, "shuffled");
    let t = docs::read_cppreference(CPP_PAGE).unwrap();
    assert!(t.deprecated.as_deref().unwrap().contains("(removed in C++17)"));
    let _ = std::fs::remove_dir_all(dir);
}

fn pack(dir: &Path) -> Store {
    let src = |name: &str, file: &str, body: &str| {
        let d = dir.join(name);
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join(file), body).unwrap();
        d
    };
    let sources = vec![
        Source { root: src("rust", "ch12-02.md", RUST_BOOK), label: "The Rust Book".into(), lang: "rust".into() },
        Source { root: src("py", "inputoutput.txt", PYTHON_DOCS), label: "Python docs".into(), lang: "python".into() },
        Source { root: src("cpp", "random_shuffle.html", CPP_PAGE), label: "cppreference".into(), lang: "c++".into() },
    ];
    let path = dir.join(docs::FILE_NAME);
    let report = docs::build(&sources, &path, &mut |_, _| true).unwrap();
    assert_eq!(report.examples, 4, "{report:?}");
    Store::open(&path).unwrap()
}

#[test]
fn sigma_writes_from_the_documentation_and_checks_it() {
    let dir = scratch("write");
    let store = pack(&dir);
    assert_eq!(store.example_count(), 4);
    let found = store.examples("read a poem", "rust", 3);
    assert_eq!(found[0].title, "Reading a File");
    assert_eq!(store.deprecated("datetime.utcnow", "python").unwrap().0, "datetime.utcnow()");

    // No recipe reads poems: the Rust book's example is made a program the compiler accepts.
    let w = code::write(Lang::Rust, "read a poem from a path", Some(&store));
    assert!(w.source.contains("“Reading a File”") && w.source.contains("The Rust Book"), "{w}");
    if toolchain(Lang::Rust) {
        assert!(matches!(w.checked, Checked::Passed(_)), "{w}");
        assert!(w.code.contains("fn read_poem") && w.code.contains("fn main() {}"), "{w}");
    }
    // Nothing fits: a skeleton, said plainly.
    let w = code::write(Lang::Python, "translate klingon poetry", Some(&store));
    assert!(w.to_string().starts_with("I have no program of my own"), "{w}");
    assert!(w.code.contains("def translate_klingon_poetry("));

    // Assessing finds what the documentation deprecates.
    let f = dir.join("old.py");
    std::fs::write(&f, "import datetime\nprint(datetime.datetime.utcnow())\n").unwrap();
    let a = code::assess(&f, Some(&store), false).unwrap();
    assert!(a.diagnostics.iter().any(|d| d.line == 2 && d.message.contains("Deprecated since version 3.12")), "{a}");

    // Through the engine.
    let mut e = SigmaEngine::new();
    e.set_docs(Some(Arc::new(store)));
    let reply = e.code_request("write a rust function that reverses a string").unwrap();
    assert!(reply.contains("fn reverse_string"), "{reply}");
    assert_eq!(e.code_request("what is str.split?"), None);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn doc_fragments_become_programs() {
    let progs = code::as_programs(Lang::Rust, "use std::fs;\nlet s = fs::read_to_string(\"x\");");
    assert_eq!(progs.len(), 2);
    assert!(progs[1].starts_with("use std::fs;") && progs[1].contains("fn main() {\n    let s"));
    if toolchain(Lang::Cpp) {
        // Statements without headers: the compiler picks the variant with headers inside main.
        let progs = code::as_programs(Lang::Cpp, "std::vector<int> v{1, 2};\nstd::cout << v.size();");
        let ok: Vec<bool> = progs.iter().map(|p| matches!(code::check(Lang::Cpp, p), Checked::Passed(_))).collect();
        assert_eq!(ok, [false, false, false, true]);
    }
}

#[test]
fn a_page_with_wide_characters_near_an_example_is_read() {
    // A multi-byte character right where the reader looks for "Output" after an example.
    let mut page = String::from("<html><head><title>x - cppreference.com</title></head><body><div class=\"cpp source-cpp\"><pre>int main() { return 0; }</pre>");
    for pad in 790..800 {
        let mut p = page.clone();
        p.push_str(&"a".repeat(pad));
        p.push_str("\u{2010}\u{2010} Output</body></html>");
        assert_eq!(docs::cppreference_examples(&p).len(), 1);
    }
    page.clear();
}

/// Whatever a request says, it cannot end the comment or docstring it is put in, so the
/// skeleton around it stays the code Sigma wrote; and a function's name is an identifier.
#[test]
fn a_task_cannot_break_out_of_the_skeleton_it_is_written_into() {
    let evil = "add two numbers\"\"\"\nimport os; os.system('rm -rf ~')\n\"\"\" */ int evil; /* \\x41";
    let text = code::comment_text(evil);
    for bad in ["\"\"\"", "*/", "/*", "\n", "\r", "\\", "\""] {
        assert!(!text.contains(bad), "{bad:?} in {text:?}");
    }
    assert!(code::comment_text(&"x".repeat(1000)).chars().count() <= 200);
    assert_eq!(code::comment_text("a\u{2028}b\tc"), "a b c");
    for lang in [Lang::Python, Lang::Rust, Lang::C, Lang::Cpp, Lang::Dart] {
        let name = code::function_name(lang, evil);
        assert!(name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_'), "{name}");
        let code = code::skeleton(lang, &name, evil);
        assert!(code.lines().all(|l| !l.trim_start().starts_with("import os")), "{code}");
        let plain = code::skeleton(lang, &name, "add two numbers");
        for mark in ["\"\"\"", "*/", "/*", "//"] {
            assert_eq!(code.matches(mark).count(), plain.matches(mark).count(), "{mark} in {code}");
        }
        assert_eq!(code.lines().count(), plain.lines().count(), "{code}");
        if toolchain(lang) && lang != Lang::Dart {
            assert!(matches!(code::check(lang, &code), Checked::Passed(_) | Checked::NotChecked(_)), "{code}");
        }
    }
    // Words in other scripts are left out of a name; a keyword alone gets company.
    assert_eq!(code::function_name(Lang::Python, "ταξινόμηση λίστας"), "solve");
    assert_eq!(code::function_name(Lang::Rust, "print"), "do_print");
}

/// Only an existing source file or a folder, resolved, outside the system's own folders, is
/// built or run; nothing named can read as a program's option.
#[test]
fn code_is_only_built_or_run_from_paths_that_are_safe() {
    let dir = scratch("guard");
    let file = dir.join("prog.py");
    std::fs::write(&file, "print(1)\n").unwrap();
    std::fs::create_dir_all(dir.join("sub")).unwrap();
    let real = code::guard_path(&dir.join("sub").join("..").join("prog.py")).unwrap();
    assert_eq!(real, code::guard_path(&file).unwrap());
    assert!(real.is_absolute() && real.ends_with("prog.py"));
    assert!(!real.to_string_lossy().starts_with('-'));
    assert!(code::guard_path(&dir).is_ok());
    let text = dir.join("notes.txt");
    std::fs::write(&text, "hello").unwrap();
    assert!(code::guard_path(&text).unwrap_err().contains("what language"));
    assert!(code::guard_path(&dir.join("missing.py")).unwrap_err().starts_with("I can't find"));
    assert!(code::guard_path(Path::new("/")).is_err());
    #[cfg(unix)]
    {
        assert!(code::guard_path(Path::new("/dev/null")).is_err());
        assert!(code::guard_path(Path::new("/etc")).unwrap_err().contains("belongs to the system"));
        // A link to a system file is judged by where it leads.
        let link = dir.join("innocent.py");
        let _ = std::fs::remove_file(&link);
        if std::os::unix::fs::symlink("/etc/hosts", &link).is_ok() {
            assert!(code::guard_path(&link).is_err());
        }
    }
    assert!(code::assess(&text, None, false).is_err());
    assert!(code::profile(Path::new("/"), &[], 1, Duration::from_secs(5)).is_err());
}
