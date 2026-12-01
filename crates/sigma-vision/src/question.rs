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
        let lower = text.trim().trim_end_matches(['?', '.', '!']).trim().to_lowercase().replace("what's", "what is");
        let lower = lower.replace("where's", "where is");
        let mut l = lower.as_str();
        for lead in ["sigma ", "sigma, ", "hey sigma ", "please ", "can you ", "could you ", "would you "] {
            l = l.strip_prefix(lead).unwrap_or(l);
        }
        let screen = l.contains("screen") || l.contains("window") || l.contains("display");
        // "Where is the Save button?", "where is Save on the screen?", "where do I click to save?"
        for lead in ["where is ", "where are ", "where can i find ", "where do i find ", "find "] {
            if let Some(rest) = l.strip_prefix(lead) {
                let visual = VISUAL.iter().any(|v| {
                    rest.split_whitespace()
                        .any(|w| w.trim_matches(|c: char| !c.is_alphanumeric()) == *v || w == format!("{v}s"))
                });
                if !screen && !visual {
                    return None;
                }
                // The words as said (case kept), without "on the screen".
                let start = text.to_lowercase().find(rest.split_whitespace().next()?)?;
                let mut said = text[start..].trim().trim_end_matches(['?', '.', '!']).to_string();
                for tail in [
                    " on the screen",
                    " on my screen",
                    " on screen",
                    " in the window",
                    " in this window",
                    " on the display",
                ] {
                    if said.to_lowercase().ends_with(tail) {
                        said.truncate(said.len() - tail.len());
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
}
