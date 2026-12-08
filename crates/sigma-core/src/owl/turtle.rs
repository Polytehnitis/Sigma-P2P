//! Turtle (and N-Triples, which is a subset of it) into triples.

use super::{resolve, too_deep, Term, Triple, MAX_NESTING, RDF};
use std::collections::HashMap;

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Iri(String),
    PName(String),
    Blank(String),
    Str(String),
    Lang(String),
    Word(String),
    PrefixAt,
    BaseAt,
    Carets,
    Dot,
    Semi,
    Comma,
    LBracket,
    RBracket,
    LParen,
    RParen,
}

fn tokenize(src: &str) -> Result<(Vec<Tok>, Vec<usize>), String> {
    let chars: Vec<char> = src.chars().collect();
    let mut out = Vec::new();
    let mut lines = Vec::new();
    let mut at_line = 1;
    let mut counted = 0;
    let mut i = 0;
    let line = |i: usize| chars[..i.min(chars.len())].iter().filter(|&&c| c == '\n').count() + 1;
    while i < chars.len() {
        at_line += chars[counted..i].iter().filter(|&&c| c == '\n').count();
        counted = i;
        let before = out.len();
        let c = chars[i];
        match c {
            _ if c.is_whitespace() || c == '\u{feff}' => i += 1,
            '#' => {
                while i < chars.len() && chars[i] != '\n' {
                    i += 1;
                }
            }
            '<' => {
                let start = i + 1;
                let end = (start..chars.len())
                    .find(|&j| chars[j] == '>')
                    .ok_or(format!("line {}: unclosed <IRI>", line(i)))?;
                out.push(Tok::Iri(unescape(&chars[start..end].iter().collect::<String>())));
                i = end + 1;
            }
            '"' | '\'' => {
                let long = i + 2 < chars.len() && chars[i + 1] == c && chars[i + 2] == c;
                let mut j = if long { i + 3 } else { i + 1 };
                let mut s = String::new();
                loop {
                    let Some(&d) = chars.get(j) else { return Err(format!("line {}: unclosed string", line(i))) };
                    if d == '\\' {
                        s.push(d);
                        if let Some(&e) = chars.get(j + 1) {
                            s.push(e);
                        }
                        j += 2;
                        continue;
                    }
                    if long {
                        if d == c && chars.get(j + 1) == Some(&c) && chars.get(j + 2) == Some(&c) {
                            j += 3;
                            break;
                        }
                    } else if d == c {
                        j += 1;
                        break;
                    } else if d == '\n' {
                        return Err(format!("line {}: newline in a string", line(i)));
                    }
                    s.push(d);
                    j += 1;
                }
                out.push(Tok::Str(unescape(&s)));
                i = j;
            }
            '@' => {
                let start = i + 1;
                let mut j = start;
                while j < chars.len() && (chars[j].is_alphanumeric() || chars[j] == '-') {
                    j += 1;
                }
                let word: String = chars[start..j].iter().collect();
                out.push(match word.as_str() {
                    "prefix" => Tok::PrefixAt,
                    "base" => Tok::BaseAt,
                    _ => Tok::Lang(word.to_lowercase()),
                });
                i = j;
            }
            '^' if chars.get(i + 1) == Some(&'^') => {
                out.push(Tok::Carets);
                i += 2;
            }
            '.' if !chars.get(i + 1).is_some_and(|d| d.is_ascii_digit()) => {
                out.push(Tok::Dot);
                i += 1;
            }
            ';' => {
                out.push(Tok::Semi);
                i += 1;
            }
            ',' => {
                out.push(Tok::Comma);
                i += 1;
            }
            '[' => {
                out.push(Tok::LBracket);
                i += 1;
            }
            ']' => {
                out.push(Tok::RBracket);
                i += 1;
            }
            '(' => {
                out.push(Tok::LParen);
                i += 1;
            }
            ')' => {
                out.push(Tok::RParen);
                i += 1;
            }
            _ => {
                let start = i;
                while i < chars.len() {
                    let d = chars[i];
                    if d == '\\' && i + 1 < chars.len() {
                        i += 2;
                        continue;
                    }
                    if d.is_whitespace() || "<>\"'{}|^`;,[]()#".contains(d) {
                        break;
                    }
                    i += 1;
                }
                // A name never ends with `.`: that is the end of the statement.
                while i > start + 1 && chars[i - 1] == '.' {
                    i -= 1;
                }
                if i == start {
                    return Err(format!("line {}: unexpected `{c}`", line(start)));
                }
                let word: String = chars[start..i].iter().collect();
                out.push(if let Some(b) = word.strip_prefix("_:") {
                    Tok::Blank(b.to_string())
                } else if word.contains(':') {
                    Tok::PName(word.replace('\\', ""))
                } else {
                    Tok::Word(word)
                });
            }
        }
        if out.len() > before {
            lines.push(at_line);
        }
    }
    Ok((out, lines))
}

/// String and IRI escapes: `\n`, `\t`, `\"`, `\uXXXX`, `\UXXXXXXXX`, …
fn unescape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut it = s.chars();
    while let Some(c) = it.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match it.next() {
            Some('n') => out.push('\n'),
            Some('t') => out.push('\t'),
            Some('r') => out.push('\r'),
            Some('b') | Some('f') => {}
            Some(u @ ('u' | 'U')) => {
                let n = if u == 'u' { 4 } else { 8 };
                let hex: String = it.by_ref().take(n).collect();
                if let Some(ch) = u32::from_str_radix(&hex, 16).ok().and_then(char::from_u32) {
                    out.push(ch);
                }
            }
            Some(other) => out.push(other),
            None => {}
        }
    }
    out
}

struct Parser {
    toks: Vec<Tok>,
    lines: Vec<usize>,
    pos: usize,
    base: String,
    prefixes: HashMap<String, String>,
    blanks: usize,
    /// How many blank-node property lists and collections the parser is inside.
    depth: usize,
    out: Vec<Triple>,
}

impl Parser {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }

    fn next(&mut self) -> Result<Tok, String> {
        let t = self.toks.get(self.pos).cloned().ok_or("unexpected end of the file")?;
        self.pos += 1;
        Ok(t)
    }

    fn expect(&mut self, t: Tok) -> Result<(), String> {
        let got = self.next()?;
        if got == t {
            Ok(())
        } else {
            Err(format!("expected {t:?}, found {got:?}"))
        }
    }

    /// Enters a `[ … ]` or `( … )`: at most [`MAX_NESTING`] deep, so the recursion stays small.
    fn enter(&mut self) -> Result<(), String> {
        self.depth += 1;
        if self.depth > MAX_NESTING {
            return Err(too_deep());
        }
        Ok(())
    }

    fn fresh(&mut self) -> Term {
        self.blanks += 1;
        Term::Blank(format!("t{}", self.blanks))
    }

    fn pname(&self, p: &str) -> Result<String, String> {
        let (prefix, local) = p.split_once(':').ok_or_else(|| format!("bad name {p}"))?;
        let ns = self.prefixes.get(prefix).ok_or_else(|| format!("unknown prefix `{prefix}:`"))?;
        Ok(format!("{ns}{local}"))
    }

    fn iri(&mut self, t: Tok) -> Result<String, String> {
        match t {
            Tok::Iri(i) => Ok(resolve(&self.base, &i)),
            Tok::PName(p) => self.pname(&p),
            other => Err(format!("expected an IRI, found {other:?}")),
        }
    }

    fn document(mut self) -> Result<Vec<Triple>, String> {
        while self.peek().is_some() {
            if let Err(e) = self.statement() {
                let line = self.lines.get(self.pos.saturating_sub(1)).or(self.lines.last()).copied().unwrap_or(1);
                return Err(format!("line {line}: {e}"));
            }
        }
        Ok(self.out)
    }

    fn statement(&mut self) -> Result<(), String> {
        if let Some(t) = self.peek().cloned() {
            match t {
                Tok::PrefixAt | Tok::BaseAt => {
                    self.pos += 1;
                    self.directive(t == Tok::PrefixAt)?;
                    self.expect(Tok::Dot)?;
                }
                Tok::Word(w) if w.eq_ignore_ascii_case("prefix") || w.eq_ignore_ascii_case("base") => {
                    self.pos += 1;
                    self.directive(w.eq_ignore_ascii_case("prefix"))?;
                }
                _ => {
                    self.triples()?;
                    self.expect(Tok::Dot)?;
                }
            }
        }
        Ok(())
    }

    fn directive(&mut self, prefix: bool) -> Result<(), String> {
        if prefix {
            let name = match self.next()? {
                Tok::PName(p) if p.ends_with(':') => p.trim_end_matches(':').to_string(),
                other => return Err(format!("expected a prefix name, found {other:?}")),
            };
            let Tok::Iri(i) = self.next()? else { return Err("expected an IRI after the prefix".into()) };
            let iri = resolve(&self.base, &i);
            self.prefixes.insert(name, iri);
        } else {
            let Tok::Iri(i) = self.next()? else { return Err("expected an IRI after base".into()) };
            self.base = resolve(&self.base, &i);
        }
        Ok(())
    }

    fn triples(&mut self) -> Result<(), String> {
        if self.peek() == Some(&Tok::LBracket) {
            let s = self.blank_property_list()?;
            if !matches!(self.peek(), Some(Tok::Dot)) {
                self.predicate_objects(&s)?;
            }
            return Ok(());
        }
        let s = match self.next()? {
            Tok::Blank(b) => Term::Blank(b),
            Tok::LParen => {
                self.pos -= 1;
                self.collection()?
            }
            t => Term::Iri(self.iri(t)?),
        };
        self.predicate_objects(&s)
    }

    fn predicate_objects(&mut self, s: &Term) -> Result<(), String> {
        loop {
            let p = match self.next()? {
                Tok::Word(w) if w == "a" => format!("{RDF}type"),
                t => self.iri(t)?,
            };
            loop {
                let o = self.object()?;
                self.out.push((s.clone(), p.clone(), o));
                if self.peek() == Some(&Tok::Comma) {
                    self.pos += 1;
                } else {
                    break;
                }
            }
            // `;` may repeat, and may end the list.
            let mut more = false;
            while self.peek() == Some(&Tok::Semi) {
                self.pos += 1;
                more = true;
            }
            if !more || matches!(self.peek(), Some(Tok::Dot | Tok::RBracket) | None) {
                return Ok(());
            }
        }
    }

    fn blank_property_list(&mut self) -> Result<Term, String> {
        self.expect(Tok::LBracket)?;
        self.enter()?;
        let b = self.fresh();
        if self.peek() != Some(&Tok::RBracket) {
            self.predicate_objects(&b)?;
        }
        self.expect(Tok::RBracket)?;
        self.depth -= 1;
        Ok(b)
    }

    /// A list is only kept as a blank node: lists appear in class expressions, which are
    /// not imported.
    fn collection(&mut self) -> Result<Term, String> {
        self.expect(Tok::LParen)?;
        self.enter()?;
        while self.peek() != Some(&Tok::RParen) {
            self.object()?;
        }
        self.expect(Tok::RParen)?;
        self.depth -= 1;
        Ok(self.fresh())
    }

    fn object(&mut self) -> Result<Term, String> {
        match self.peek().cloned().ok_or("unexpected end of the file")? {
            Tok::LBracket => self.blank_property_list(),
            Tok::LParen => self.collection(),
            Tok::Str(text) => {
                self.pos += 1;
                let mut lang = None;
                match self.peek() {
                    Some(Tok::Lang(l)) => {
                        lang = Some(l.clone());
                        self.pos += 1;
                    }
                    Some(Tok::Carets) => {
                        self.pos += 1;
                        let t = self.next()?;
                        self.iri(t)?;
                    }
                    _ => {}
                }
                Ok(Term::Literal { text, lang })
            }
            Tok::Blank(b) => {
                self.pos += 1;
                Ok(Term::Blank(b))
            }
            Tok::Word(w) => {
                self.pos += 1;
                // Numbers and booleans.
                Ok(Term::Literal { text: w, lang: None })
            }
            t => {
                self.pos += 1;
                Ok(Term::Iri(self.iri(t)?))
            }
        }
    }
}

/// Reads a Turtle or N-Triples document.
pub(super) fn parse(src: &str, base: &str) -> Result<Vec<Triple>, String> {
    let (toks, lines) = tokenize(src)?;
    Parser {
        toks,
        lines,
        pos: 0,
        base: base.to_string(),
        prefixes: HashMap::new(),
        blanks: 0,
        depth: 0,
        out: Vec::new(),
    }
    .document()
    .map_err(|e| format!("Turtle: {e}"))
}
