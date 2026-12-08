//! RDF/XML into triples.

use super::{resolve, too_deep, Term, Triple, MAX_NESTING, RDF};
use roxmltree::Node;

const XML: &str = "http://www.w3.org/XML/1998/namespace";

struct Reader {
    blanks: usize,
    out: Vec<Triple>,
}

fn name(n: &Node) -> String {
    format!("{}{}", n.tag_name().namespace().unwrap_or(""), n.tag_name().name())
}

/// `xml:base` and `xml:lang` are inherited from the nearest element that sets them.
fn inherited(n: &Node, attr: &str) -> Option<String> {
    n.ancestors().filter(|a| a.is_element()).find_map(|a| a.attribute((XML, attr)).map(String::from))
}

fn base_of(n: &Node, doc_base: &str) -> String {
    // Each xml:base resolves against the one above it.
    let mut chain: Vec<String> =
        n.ancestors().filter(|a| a.is_element()).filter_map(|a| a.attribute((XML, "base")).map(String::from)).collect();
    chain.reverse();
    chain.iter().fold(doc_base.to_string(), |b, x| resolve(&b, x))
}

fn rdf_attr<'a>(n: &Node<'a, '_>, local: &str) -> Option<&'a str> {
    n.attribute((RDF, local))
}

impl Reader {
    fn fresh(&mut self) -> Term {
        self.blanks += 1;
        Term::Blank(format!("x{}", self.blanks))
    }

    /// A node element at nesting `depth` (the document element is at 1): at most
    /// [`MAX_NESTING`] deep, so the recursion stays small.
    fn node_element(&mut self, n: Node, doc_base: &str, depth: usize) -> Result<Term, String> {
        if depth > MAX_NESTING {
            return Err(too_deep());
        }
        let base = base_of(&n, doc_base);
        let subject = if let Some(about) = rdf_attr(&n, "about") {
            Term::Iri(resolve(&base, about))
        } else if let Some(id) = rdf_attr(&n, "ID") {
            Term::Iri(resolve(&base, &format!("#{id}")))
        } else if let Some(id) = rdf_attr(&n, "nodeID") {
            Term::Blank(format!("n{id}"))
        } else {
            self.fresh()
        };
        let kind = name(&n);
        if kind != format!("{RDF}Description") {
            self.out.push((subject.clone(), format!("{RDF}type"), Term::Iri(kind)));
        }
        let lang = inherited(&n, "lang").filter(|l| !l.is_empty());
        for a in n.attributes() {
            let ns = a.namespace().unwrap_or("");
            if ns == XML || ns.is_empty() {
                continue;
            }
            let p = format!("{ns}{}", a.name());
            if ns == RDF {
                if a.name() == "type" {
                    self.out.push((subject.clone(), p, Term::Iri(resolve(&base, a.value()))));
                }
                continue;
            }
            self.out.push((subject.clone(), p, Term::Literal { text: a.value().to_string(), lang: lang.clone() }));
        }
        for child in n.children().filter(Node::is_element) {
            self.property_element(child, &subject, doc_base, depth + 1)?;
        }
        Ok(subject)
    }

    fn property_element(&mut self, n: Node, subject: &Term, doc_base: &str, depth: usize) -> Result<(), String> {
        if depth > MAX_NESTING {
            return Err(too_deep());
        }
        let base = base_of(&n, doc_base);
        let p = name(&n);
        let object = if let Some(r) = rdf_attr(&n, "resource") {
            Term::Iri(resolve(&base, r))
        } else if let Some(id) = rdf_attr(&n, "nodeID") {
            Term::Blank(format!("n{id}"))
        } else {
            match rdf_attr(&n, "parseType") {
                Some("Resource") => {
                    let b = self.fresh();
                    for child in n.children().filter(Node::is_element) {
                        self.property_element(child, &b, doc_base, depth + 1)?;
                    }
                    b
                }
                Some("Collection") => {
                    for child in n.children().filter(Node::is_element) {
                        self.node_element(child, doc_base, depth + 1)?;
                    }
                    self.fresh()
                }
                Some(_) => Term::Literal { text: n.text().unwrap_or("").to_string(), lang: None },
                None => match n.children().find(Node::is_element) {
                    Some(child) => self.node_element(child, doc_base, depth + 1)?,
                    None => {
                        let text: String = n.children().filter_map(|c| c.text()).collect();
                        let lang = inherited(&n, "lang").filter(|l| !l.is_empty());
                        Term::Literal { text, lang }
                    }
                },
            }
        };
        self.out.push((subject.clone(), p, object));
        Ok(())
    }
}

/// Reads an RDF/XML document (already parsed as XML).
pub(super) fn parse(doc: &roxmltree::Document, doc_base: &str) -> Result<Vec<Triple>, String> {
    let root = doc.root_element();
    let mut r = Reader { blanks: 0, out: Vec::new() };
    if name(&root) == format!("{RDF}RDF") {
        for child in root.children().filter(Node::is_element) {
            r.node_element(child, doc_base, 2)?;
        }
    } else {
        r.node_element(root, doc_base, 1)?;
    }
    Ok(r.out)
}
