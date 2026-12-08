use crate::docs::{self, Source, Store};
use crate::SigmaEngine;
use std::path::PathBuf;
use std::sync::Arc;

const PYTHON: &str = "Built-in Types
**************

The following sections describe the standard types that are built into
the interpreter.

Text Sequence Type
==================

Textual data in Python is handled with \"str\" objects, or *strings*.

str.split(sep=None, maxsplit=-1)

   Return a list of the words in the string, using *sep* as the
   delimiter string.

class collections.deque([iterable[, maxlen]])

   Returns a new deque object initialized left-to-right.

   append(x)

      Add *x* to the right side of the deque.

Reading and Writing Files
=========================

\"open()\" returns a *file object*, and is most commonly used with two
positional arguments and one keyword argument.
";

const RUST: &str = "## What Is Ownership?

*Ownership* is a set of rules that govern how a Rust program manages memory.
All programs have to manage the way they use a computer's memory while running.

```rust
let s = String::from(\"hello\");
```

### Examples

Too generic to be a topic of its own, but long enough to be a paragraph here.
";

const DART: &str = "---
title: Variables
description: Learn about variables in Dart.
---

Here's an example of creating a variable and initializing it:

```dart
var name = 'Bob';
```

Variables store references. The variable called `name` contains a
reference to a [`String`](/strings) object with a value of \"Bob\".
";

const CPP: &str = "<html><head><title>std::deque&lt;T,Allocator&gt;::push_back - cppreference.com</title></head>
<body><div id=\"mw-content-text\"><div class=\"t-page-template\"><p>
</p></div><p>Appends the given element <span class=\"t-c\">value</span> to the end of the container.
</p></div></body></html>";

fn pack() -> (PathBuf, Store) {
    let dir = std::env::temp_dir().join(format!("sigma-docs-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let src = |name: &str, file: &str, body: &str| {
        let d = dir.join(name);
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join(file), body).unwrap();
        d
    };
    let sources = vec![
        Source { root: src("py", "stdtypes.txt", PYTHON), label: "Python docs".into(), lang: "python".into() },
        Source { root: src("rust", "ch04.md", RUST), label: "The Rust Book".into(), lang: "rust".into() },
        Source { root: src("dart", "variables.md", DART), label: "dart.dev".into(), lang: "dart".into() },
        Source { root: src("cpp", "push_back.html", CPP), label: "cppreference".into(), lang: "c++".into() },
    ];
    let path = dir.join(docs::FILE_NAME);
    let report = docs::build(&sources, &path, &mut |_, _| true).unwrap();
    assert_eq!(report.files, 4);
    (dir, Store::open(&path).unwrap())
}

#[test]
fn documentation_is_cut_into_topics() {
    let py = docs::read_sphinx_text(PYTHON);
    let titles: Vec<&str> = py.iter().map(|t| t.title.as_str()).collect();
    assert_eq!(
        titles,
        [
            "Built-in Types",
            "Text Sequence Type",
            "str.split(sep=None, maxsplit=-1)",
            "class collections.deque([iterable[, maxlen]])",
            "append(x)",
            "Reading and Writing Files"
        ]
    );
    let append = &py[4];
    assert_eq!(append.keys, ["collections.deque.append", "deque.append", "append"]);
    assert_eq!(append.text, "Add x to the right side of the deque.");

    let rust = docs::read_markdown(RUST);
    assert_eq!(rust.len(), 1, "{rust:?}");
    assert!(rust[0].keys.contains(&"ownership".to_string()));
    assert!(rust[0].text.starts_with("Ownership is a set of rules"));

    let dart = docs::read_markdown(DART);
    assert_eq!(dart[0].title, "Variables");
    assert!(dart[0].text.starts_with("Variables store references."), "{:?}", dart[0].text);
    assert!(dart[0].text.contains("reference to a String object"));

    let cpp = docs::read_cppreference(CPP).unwrap();
    assert_eq!(cpp.title, "std::deque<T,Allocator>::push_back");
    assert!(cpp.keys.contains(&"std::deque::push_back".to_string()) && cpp.keys.contains(&"push_back".to_string()));
    assert_eq!(cpp.text, "Appends the given element value to the end of the container.");
}

#[test]
fn programming_questions_are_answered_from_the_pack() {
    let (dir, store) = pack();
    let mut e = SigmaEngine::new();
    e.set_docs(Some(Arc::new(store)));
    let a = |q: &str| e.answer_text(q).unwrap_or_else(|| format!("(none for {q})"));
    assert!(a("what is str.split?").starts_with("Return a list of the words in the string"));
    assert!(a("What does std::deque::push_back do?").starts_with("Appends the given element"));
    assert!(a("what is deque.append in python?").starts_with("Add x to the right side"));
    assert!(a("tell me about ownership in rust").contains("(from The Rust Book: What Is Ownership?)"));
    assert!(a("what are variables in dart?").starts_with("Variables store references."));
    assert!(
        a("how do I write files in python?").contains("Reading and Writing Files"),
        "{}",
        a("how do I write files in python?")
    );
    // Everyday words, and languages the pack does not document, are left to other knowledge.
    assert_eq!(e.answer_text("what is ownership?"), None);
    assert_eq!(e.answer_text("what is a list in java?"), None);
    let _ = std::fs::remove_dir_all(dir);
}

/// Tags and links with letters beyond ASCII in them are dropped whole, and nothing after them
/// is eaten (a tag's length in bytes is not its length in characters).
#[test]
fn plain_text_keeps_what_follows_tags_and_links_with_any_letters() {
    assert_eq!(docs::plain("<a title=\"café\">x</a> après"), "x après");
    assert_eq!(docs::plain("[Grüße](https://de.example/grüße) und mehr"), "Grüße und mehr");
    assert_eq!(docs::plain("[日本語][ref] の説明"), "日本語 の説明");
    assert_eq!(docs::plain("`Vec<T>` is a vector, 3 < 4"), "Vec<T> is a vector, 3 < 4");
    for s in ["<é", "[é](", "[é][", "<ü>", "[ü](ü)", "<\u{1F600}>\u{1F600}"] {
        let _ = docs::plain(s);
    }
}
