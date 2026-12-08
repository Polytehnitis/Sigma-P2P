//! OWL 2 functional-style syntax and OWL/XML, both read into the same tree of axioms.

use super::{resolve, too_deep, Sx, MAX_NESTING};
use roxmltree::Node;
use std::collections::HashMap;

/// The prefixes every functional-syntax document has.
pub(super) fn default_prefixes() -> HashMap<String, String> {
    [
        ("owl", super::OWL),
        ("rdf", super::RDF),
        ("rdfs", super::RDFS),
        ("xsd", super::XSD),
        ("xml", "http://www.w3.org/XML/1998/namespace"),
    ]
    .into_iter()
    .map(|(a, b)| (a.to_string(), b.to_string()))
    .collect()
}

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Open,
    Close,
    Eq,
    Iri(String),
    Name(String),
    Str(String),
    Lang(String),
    Carets,
}

fn tokenize(src: &str) -> Result<Vec<Tok>, String> {
    let chars: Vec<char> = src.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        match c {
            _ if c.is_whitespace() || c == '\u{feff}' => i += 1,
            '#' => {
                while i < chars.len() && chars[i] != '\n' {
                    i += 1;
                }
            }
            '(' => {
                out.push(Tok::Open);
                i += 1;
            }
            ')' => {
                out.push(Tok::Close);
                i += 1;
            }
            '=' => {
                out.push(Tok::Eq);
                i += 1;
            }
            '^' if chars.get(i + 1) == Some(&'^') => {
                out.push(Tok::Carets);
                i += 2;
            }
            '<' => {
                let end = (i + 1..chars.len()).find(|&j| chars[j] == '>').ok_or("unclosed <IRI>")?;
                out.push(Tok::Iri(chars[i + 1..end].iter().collect()));
                i = end + 1;
            }
            '"' => {
                let mut s = String::new();
                let mut j = i + 1;
                loop {
                    match chars.get(j) {
                        None => return Err("unclosed string".into()),
                        Some('\\') => {
                            if let Some(&e) = chars.get(j + 1) {
                                s.push(e);
                            }
                            j += 2;
                        }
                        Some('"') => break,
                        Some(&d) => {
                            s.push(d);
                            j += 1;
                        }
                    }
                }
                out.push(Tok::Str(s));
                i = j + 1;
            }
            '@' => {
                let mut j = i + 1;
                while j < chars.len() && (chars[j].is_alphanumeric() || chars[j] == '-') {
                    j += 1;
                }
                out.push(Tok::Lang(chars[i + 1..j].iter().collect::<String>().to_lowercase()));
                i = j;
            }
            _ => {
                let start = i;
                while i < chars.len() && !chars[i].is_whitespace() && !"()<>\"=^@#".contains(chars[i]) {
                    i += 1;
                }
                if i == start {
                    return Err(format!("unexpected `{c}`"));
                }
                out.push(Tok::Name(chars[start..i].iter().collect()));
            }
        }
    }
    Ok(out)
}

/// A raw tree before names are resolved: `Keyword(children)`, names, IRIs and literals.
#[derive(Debug)]
enum Raw {
    Node(String, Vec<Raw>),
    Name(String),
    Iri(String),
    Lit(String, Option<String>),
    Eq,
}

/// One item at nesting `depth` (a top-level one is at 1): at most [`MAX_NESTING`] deep, so
/// the recursion (and the recursive drop of the tree it builds) stays small.
fn tree(toks: &[Tok], i: &mut usize, depth: usize) -> Result<Raw, String> {
    let t = toks.get(*i).ok_or("unexpected end of the file")?.clone();
    *i += 1;
    Ok(match t {
        Tok::Name(n) if toks.get(*i) == Some(&Tok::Open) => {
            if depth > MAX_NESTING {
                return Err(too_deep());
            }
            *i += 1;
            let mut kids = Vec::new();
            while toks.get(*i) != Some(&Tok::Close) {
                if *i >= toks.len() {
                    return Err(format!("unclosed {n}("));
                }
                kids.push(tree(toks, i, depth + 1)?);
            }
            *i += 1;
            Raw::Node(n, kids)
        }
        Tok::Name(n) => Raw::Name(n),
        Tok::Iri(x) => Raw::Iri(x),
        Tok::Eq => Raw::Eq,
        Tok::Str(s) => {
            let mut lang = None;
            match toks.get(*i) {
                Some(Tok::Lang(l)) => {
                    lang = Some(l.clone());
                    *i += 1;
                }
                Some(Tok::Carets) => *i += 2,
                _ => {}
            }
            Raw::Lit(s, lang)
        }
        other => return Err(format!("unexpected {other:?}")),
    })
}

fn resolve_raw(r: Raw, prefixes: &HashMap<String, String>, base: &str) -> Sx {
    match r {
        Raw::Node(k, kids) => Sx::Node(k, kids.into_iter().map(|c| resolve_raw(c, prefixes, base)).collect()),
        Raw::Iri(x) => Sx::Iri(resolve(base, &x)),
        Raw::Lit(s, l) => Sx::Lit(s, l),
        Raw::Eq => Sx::Node("=".into(), vec![]),
        Raw::Name(n) if n.starts_with("_:") => Sx::Blank(n),
        Raw::Name(n) => match n.split_once(':') {
            Some((p, local)) => match prefixes.get(p) {
                Some(ns) => Sx::Iri(format!("{ns}{local}")),
                None => Sx::Iri(n),
            },
            None => Sx::Iri(n),
        },
    }
}

/// Reads a functional-syntax document into the `Ontology(…)` tree.
pub(super) fn parse(src: &str, base: &str) -> Result<Vec<Sx>, String> {
    let toks = tokenize(src).map_err(|e| format!("functional syntax: {e}"))?;
    let mut i = 0;
    let mut raws = Vec::new();
    while i < toks.len() {
        raws.push(tree(&toks, &mut i, 1).map_err(|e| format!("functional syntax: {e}"))?);
    }
    let mut prefixes = default_prefixes();
    for r in &raws {
        if let Raw::Node(k, kids) = r {
            if k == "Prefix" {
                if let [Raw::Name(p), Raw::Eq, Raw::Iri(x)] = &kids[..] {
                    prefixes.insert(p.trim_end_matches(':').to_string(), x.clone());
                }
            }
        }
    }
    Ok(raws.into_iter().map(|r| resolve_raw(r, &prefixes, base)).collect())
}

/// Reads an OWL/XML document: each element becomes the functional-syntax node of the same name,
/// so the two are interpreted alike.
pub(super) fn parse_owl_xml(doc: &roxmltree::Document, base: &str) -> Result<Vec<Sx>, String> {
    let root = doc.root_element();
    let xml_base = root.attribute(("http://www.w3.org/XML/1998/namespace", "base"));
    let base = xml_base.or(root.attribute("ontologyIRI")).map_or(base.to_string(), |b| resolve(base, b));
    let mut prefixes = default_prefixes();
    for p in root.children().filter(|c| c.is_element() && c.tag_name().name() == "Prefix") {
        if let (Some(n), Some(i)) = (p.attribute("name"), p.attribute("IRI")) {
            prefixes.insert(n.to_string(), i.to_string());
        }
    }
    let abbreviated = |a: &str| match a.split_once(':') {
        Some((p, l)) => prefixes.get(p).map_or(a.to_string(), |ns| format!("{ns}{l}")),
        None => a.to_string(),
    };
    /// Element `n`, at nesting `depth` (the root is at 1).
    fn convert(n: Node, base: &str, abbreviated: &dyn Fn(&str) -> String, depth: usize) -> Result<Sx, String> {
        if depth > MAX_NESTING {
            return Err(too_deep());
        }
        let tag = n.tag_name().name().to_string();
        let text = || n.text().unwrap_or("").trim().to_string();
        match tag.as_str() {
            "IRI" => return Ok(Sx::Iri(resolve(base, &text()))),
            "AbbreviatedIRI" => return Ok(Sx::Iri(abbreviated(&text()))),
            "Literal" => {
                let lang = n.attribute(("http://www.w3.org/XML/1998/namespace", "lang")).map(str::to_lowercase);
                return Ok(Sx::Lit(n.text().unwrap_or("").to_string(), lang.filter(|l| !l.is_empty())));
            }
            "AnonymousIndividual" => return Ok(Sx::Blank(n.attribute("nodeID").unwrap_or("").to_string())),
            _ => {}
        }
        let mut kids = Vec::new();
        if let Some(i) = n.attribute("IRI") {
            kids.push(Sx::Iri(resolve(base, i)));
        } else if let Some(a) = n.attribute("abbreviatedIRI") {
            kids.push(Sx::Iri(abbreviated(a)));
        }
        for c in n.children().filter(Node::is_element) {
            kids.push(convert(c, base, abbreviated, depth + 1)?);
        }
        Ok(Sx::Node(tag, kids))
    }
    let mut ontology = convert(root, &base, &abbreviated, 1).map_err(|e| format!("OWL/XML: {e}"))?;
    // The ontology's IRI is an attribute in OWL/XML.
    if let (Sx::Node(_, kids), Some(iri)) = (&mut ontology, root.attribute("ontologyIRI")) {
        kids.insert(0, Sx::Iri(iri.to_string()));
    }
    Ok(vec![ontology])
}
