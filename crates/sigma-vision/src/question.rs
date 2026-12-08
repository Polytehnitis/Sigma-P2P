//! Questions about the screen, in words: "read the screen", "what does the screen look
//! like?", "where is the gear icon?".

/// A question [`crate::Scene`] answers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Question {
    /// Read the text on the screen aloud.
    Read,
    /// Say what the screen looks like.
    Describe,
    /// Say where something is.
    Where(String),
}

/// Words that make a "where is" about the screen rather than the world.
const VISUAL: [&str; 12] =
    ["icon", "button", "picture", "image", "photo", "field", "box", "link", "tab", "checkbox", "screen", "window"];

impl Question {
    pub fn parse(text: &str) -> Option<Question> {
        let said = text.trim().trim_end_matches(['?', '.', '!']).trim();
        // Words are found in a folded copy and cut from the question as said (see `fold`).
        let (folded, from) = fold(said);
        let mut at = 0;
        for lead in ["sigma ", "sigma, ", "hey sigma ", "please ", "can you ", "could you ", "would you "] {
            if folded[at..].starts_with(lead) {
                at += lead.len();
            }
        }
        let lower = folded[at..].replace("what's", "what is").replace("where's", "where is");
        let l = lower.as_str();
        let screen = l.contains("screen") || l.contains("window") || l.contains("display");
        // "Where is the Save button?", "where is Save on the screen?", "where do I click to save?"
        for lead in ["where is ", "where's ", "where are ", "where can i find ", "where do i find ", "find "] {
            if let Some(rest) = folded[at..].strip_prefix(lead) {
                let visual = VISUAL.iter().any(|v| {
                    rest.split_whitespace()
                        .any(|w| w.trim_matches(|c: char| !c.is_alphanumeric()) == *v || w == format!("{v}s"))
                });
                if !screen && !visual {
                    return None;
                }
                // The words as said (case kept), without "on the screen".
                let mut said = said[from[at + lead.len()]..].trim().to_string();
                for tail in [
                    " on the screen",
                    " on my screen",
                    " on screen",
                    " in the window",
                    " in this window",
                    " on the display",
                ] {
                    // Compared in the words as said (the tails are ASCII), never in a copy.
                    let at = said.len().checked_sub(tail.len());
                    if let Some(at) = at.filter(|&at| said.get(at..).is_some_and(|t| t.eq_ignore_ascii_case(tail))) {
                        said.truncate(at);
                    }
                }
                return (!said.trim().is_empty()).then(|| Question::Where(said.trim().to_string()));
            }
        }
        let reads = l.starts_with("read")
            && (screen
                || l.contains("text")
                || l == "read"
                || l == "read this"
                || l == "read it"
                || l.contains("read it to me")
                || l.contains("read this to me")
                || l.contains("what it says")
                || l.contains("what is written"));
        if reads
            || [
                "what does the screen say",
                "what does it say",
                "what does this say",
                "what is written on the screen",
                "what text is on the screen",
            ]
            .iter()
            .any(|p| l.contains(p))
        {
            return Some(Question::Read);
        }
        let describes = (l.starts_with("describe") && (screen || l == "describe" || l.contains("what you see")))
            || (screen
                && (l.contains("look like")
                    || l.contains("what is on")
                    || l.contains("what is in")
                    || l.starts_with("look at")))
            || [
                "what do you see",
                "what can you see",
                "what am i looking at",
                "what is in front of you",
                "can you see anything",
            ]
            .iter()
            .any(|p| l.contains(p));
        describes.then_some(Question::Describe)
    }
}

/// `text` in lower case with curly apostrophes straight, and for each of its bytes (and one
/// past the end) where the character it came from begins in `text`. Lower case is longer or
/// shorter in UTF-8 for some letters ('İ' is 2 bytes and "i̇" 3, 'ẞ' 3 and 'ß' 2, the Kelvin
/// sign 3 and 'k' 1), so a position in the folded text is not one in `text`.
fn fold(text: &str) -> (String, Vec<usize>) {
    let mut folded = String::with_capacity(text.len());
    let mut from = Vec::with_capacity(text.len() + 1);
    for (at, c) in text.char_indices() {
        let before = folded.len();
        match c {
            '’' | '‘' => folded.push('\''),
            c => folded.extend(c.to_lowercase()),
        }
        from.extend(std::iter::repeat_n(at, folded.len() - before));
    }
    from.push(text.len());
    (folded, from)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_questions_about_the_screen() {
        assert_eq!(Question::parse("Read the screen"), Some(Question::Read));
        assert_eq!(Question::parse("read the text on my screen please"), Some(Question::Read));
        assert_eq!(Question::parse("What does the screen say?"), Some(Question::Read));
        assert_eq!(Question::parse("describe the screen"), Some(Question::Describe));
        assert_eq!(Question::parse("What's on the screen?"), Some(Question::Describe));
        assert_eq!(Question::parse("what does my screen look like"), Some(Question::Describe));
        assert_eq!(Question::parse("Sigma, what do you see?"), Some(Question::Describe));
        assert_eq!(Question::parse("Where is the Save button?"), Some(Question::Where("the Save button".into())));
        assert_eq!(Question::parse("where's the gear icon"), Some(Question::Where("the gear icon".into())));
        assert_eq!(Question::parse("Where is Downloads on the screen?"), Some(Question::Where("Downloads".into())));
        // Not about the screen.
        assert_eq!(Question::parse("Where is Brenna Argall?"), None);
        assert_eq!(Question::parse("read the folder names"), None);
        assert_eq!(Question::parse("what is a dog?"), None);
    }

    /// What is asked about is cut from the question as said, never at a place found in a
    /// lowercased copy: lower case is longer or shorter in UTF-8 for some letters ('İ', 'ẞ',
    /// the Kelvin sign), and a word can be found inside an earlier one ("an" in "can").
    #[test]
    fn where_questions_keep_what_was_asked_about() {
        let w = |s: &str| Some(Question::Where(s.into()));
        assert_eq!(Question::parse("Where can I find an icon?"), w("an icon"));
        assert_eq!(Question::parse("where is İİİ on the screen?"), w("İİİ"));
        assert_eq!(Question::parse("Where is the İzmir button?"), w("the İzmir button"));
        assert_eq!(Question::parse("Where is the ẞtraße button?"), w("the ẞtraße button"));
        assert_eq!(Question::parse("Where is the \u{212A}elvin icon?"), w("the \u{212A}elvin icon"));
        assert_eq!(Question::parse("Where’s the gear icon"), w("the gear icon"));
        assert_eq!(Question::parse("Sigma, where's the Jürgen’s notes window?"), w("the Jürgen’s notes window"));
    }
}
