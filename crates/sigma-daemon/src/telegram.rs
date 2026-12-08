//! A Telegram bot for the daemon, as AD-CASPAR's: tell Sigma facts and rules, ask it
//! questions and make it forget, from a chat. Only the chats given with `--telegram-chat`
//! are answered; any other chat is told its id, so its owner can allow it.
//!
//! The bot long-polls `getUpdates`, so it needs no public address. Replies are worked out
//! on the daemon's own loop, which owns the engine, by [`reply`].

use anyhow::{anyhow, Result};
use serde_json::{json, Value};
use sigma_core::{FactorStore, SigmaEngine};
use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};
use tokio::sync::mpsc;

/// Longest message read; Telegram allows 4096 characters.
pub const MAX_TEXT: usize = 1000;
/// Longest reply sent, in characters (Telegram's limit).
const MAX_REPLY: usize = 4096;
/// Seconds a `getUpdates` call waits for a message.
const POLL_SECONDS: u64 = 30;

/// A text message from a chat.
#[derive(Debug, Clone, PartialEq)]
pub struct Incoming {
    pub chat: i64,
    pub text: String,
}

/// The bot's connection to Telegram. The token is kept out of every error and log line.
#[derive(Clone)]
pub struct Bot {
    client: reqwest::Client,
    base: String,
    allowed: HashSet<i64>,
}

impl Bot {
    pub fn new(token: &str, allowed: impl IntoIterator<Item = i64>) -> Result<Self> {
        let token = token.trim();
        let valid = token.split_once(':').is_some_and(|(id, secret)| {
            !id.is_empty()
                && id.bytes().all(|b| b.is_ascii_digit())
                && !secret.is_empty()
                && secret.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
        });
        if !valid {
            return Err(anyhow!("the Telegram token should look like 123456:ABC-def (from @BotFather)"));
        }
        // The same TLS as the mesh's (iroh's), so no second crypto library is built.
        let _ = rustls::crypto::ring::default_provider().install_default();
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(POLL_SECONDS + 15))
            .build()
            .map_err(|e| anyhow!("Telegram client: {}", why(e)))?;
        Ok(Self {
            client,
            base: format!("https://api.telegram.org/bot{token}"),
            allowed: allowed.into_iter().collect(),
        })
    }

    pub fn allows(&self, chat: i64) -> bool {
        self.allowed.contains(&chat)
    }

    async fn call(&self, method: &str, body: Value) -> Result<Value> {
        let response = self
            .client
            .post(format!("{}/{method}", self.base))
            .json(&body)
            .send()
            .await
            .map_err(|e| anyhow!("Telegram {method}: {}", why(e)))?;
        let mut value: Value = response.json().await.map_err(|e| anyhow!("Telegram {method}: {}", why(e)))?;
        if value["ok"].as_bool() != Some(true) {
            let why = value["description"].as_str().unwrap_or("no reason given");
            return Err(anyhow!("Telegram {method}: {why}"));
        }
        Ok(value["result"].take())
    }

    /// Checks the token and returns the bot's @username.
    pub async fn username(&self) -> Result<String> {
        let me = self.call("getMe", json!({})).await?;
        Ok(me["username"].as_str().unwrap_or("?").to_string())
    }

    /// Sends a reply, cut to Telegram's limit.
    pub async fn send(&self, chat: i64, text: &str) -> Result<()> {
        let text: String = text.chars().take(MAX_REPLY).collect();
        self.call("sendMessage", json!({ "chat_id": chat, "text": text })).await.map(|_| ())
    }

    /// Long-polls for messages on a task of its own, until the receiver is dropped.
    /// Errors are printed and retried with a growing pause.
    pub fn spawn_poller(&self) -> mpsc::Receiver<Incoming> {
        let (tx, rx) = mpsc::channel(32);
        let bot = self.clone();
        tokio::spawn(async move {
            let mut offset = 0i64;
            let mut pause = 1u64;
            loop {
                let body = json!({ "offset": offset, "timeout": POLL_SECONDS, "allowed_updates": ["message"] });
                match bot.call("getUpdates", body).await {
                    Ok(updates) => {
                        pause = 1;
                        let (messages, next) = parse_updates(&updates);
                        offset = offset.max(next);
                        for m in messages {
                            if tx.send(m).await.is_err() {
                                return;
                            }
                        }
                    }
                    Err(e) => {
                        eprintln!("{e}; retrying in {pause}s");
                        tokio::time::sleep(Duration::from_secs(pause)).await;
                        pause = (pause * 2).min(60);
                    }
                }
                if tx.is_closed() {
                    return;
                }
            }
        });
        rx
    }
}

/// A request error and its causes, without the URL (which holds the token).
fn why(e: reqwest::Error) -> String {
    let e = e.without_url();
    let mut text = e.to_string();
    let mut source = std::error::Error::source(&e);
    while let Some(cause) = source {
        text.push_str(&format!(": {cause}"));
        source = cause.source();
    }
    text
}

/// The text messages in a `getUpdates` result, and the offset that acknowledges them.
pub fn parse_updates(updates: &Value) -> (Vec<Incoming>, i64) {
    let mut messages = Vec::new();
    let mut next = 0;
    for u in updates.as_array().into_iter().flatten() {
        if let Some(id) = u["update_id"].as_i64() {
            next = next.max(id + 1);
        }
        let m = &u["message"];
        if let (Some(chat), Some(text)) = (m["chat"]["id"].as_i64(), m["text"].as_str()) {
            messages.push(Incoming { chat, text: text.to_string() });
        }
    }
    (messages, next)
}

/// How often one chat the bot does not answer is told its id.
const STRANGER_EVERY: Duration = Duration::from_secs(3600);
/// Chats the bot does not answer that are told their id per hour, in all.
const MAX_STRANGERS_PER_HOUR: usize = 20;

/// Keeps chats the bot does not answer from making it send (or log) a message for each of
/// theirs: each is told its id at most once an hour, and only so many are told an hour.
#[derive(Default)]
pub struct Strangers {
    told: HashMap<i64, Instant>,
}

impl Strangers {
    /// Whether to tell `chat` its id now; if so, it is counted as told.
    pub fn should_tell(&mut self, chat: i64, now: Instant) -> bool {
        self.told.retain(|_, t| now.saturating_duration_since(*t) < STRANGER_EVERY);
        if self.told.contains_key(&chat) || self.told.len() >= MAX_STRANGERS_PER_HOUR {
            return false;
        }
        self.told.insert(chat, now);
        true
    }
}

/// What the bot says to a chat it does not answer.
pub fn not_allowed(chat: i64) -> String {
    format!("This Sigma doesn't answer this chat yet. Its owner can allow it by starting sigma-daemon with --telegram-chat {chat}.")
}

const HELP: &str = "Tell me facts and rules in plain English, one sentence at a time: \"Colonel West is American.\" \
\"When an American sells weapons to a hostile nation, he is a criminal.\"\n\
Ask me questions: \"Is Colonel West a criminal?\" \"Who sold missiles to Nono?\"\n\
Or just talk to me: \"My sister Anna lives in Lisbon.\" \"Where does she live?\" \"What about Nick?\"\n\
\"forget that …\" makes me forget a sentence. /facts lists what I was told.";

/// Works out the reply to a message from an allowed chat: a command, "forget that …", or
/// conversation: a question, a fact or rule to remember (kept in the store, so it reaches the
/// user's paired devices), small talk, or a follow-up.
pub fn reply(engine: &mut SigmaEngine, store: &FactorStore, text: &str) -> String {
    let text = text.trim();
    if text.chars().count() > MAX_TEXT {
        return format!("That's too long for me: please keep a message under {MAX_TEXT} characters.");
    }
    // "/help@SigmaBot" in groups.
    let command = text.strip_prefix('/').map(|c| c.split(['@', ' ']).next().unwrap_or("").to_ascii_lowercase());
    match command.as_deref() {
        Some("start" | "help") => return HELP.to_string(),
        Some("facts") => {
            let entries = engine.told().entries();
            if entries.is_empty() {
                return "Nobody told me anything yet.".to_string();
            }
            let list: Vec<String> = entries.iter().map(|e| format!("• {}", e.sentence)).collect();
            return list.join("\n");
        }
        Some(_) => return format!("I don't know that command.\n\n{HELP}"),
        None => {}
    }
    if let Some(sentence) = text.get(..12).filter(|p| p.eq_ignore_ascii_case("forget that ")).map(|_| &text[12..]) {
        let stored = store.delete_told(sentence).unwrap_or(false) | store.delete_said(sentence).unwrap_or(false);
        return if engine.forget_told(sentence) | engine.forget_said(sentence) | stored {
            "OK, I forgot that.".to_string()
        } else {
            "You never told me that.".to_string()
        };
    }
    // Everything else is conversation: questions, statements, small talk, follow-ups ("what
    // about Bob?"), and answers to what Sigma asked (see `sigma_core::conversation`).
    let r = engine.converse(text);
    for sentence in &r.replaced {
        let _ = store.delete_said(sentence);
    }
    for sentence in &r.told {
        if let Err(e) = store.save_told(sentence) {
            engine.forget_told(sentence);
            return format!("I couldn't keep that: {e}");
        }
    }
    for sentence in &r.said {
        if let Err(e) = store.save_said(sentence) {
            engine.forget_said(sentence);
            return format!("I couldn't keep that: {e}");
        }
    }
    r.text
}

#[cfg(test)]
mod tests {
    use super::*;

    fn store() -> FactorStore {
        let dir = std::env::temp_dir().join(format!(
            "sigma-telegram-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("store.redb");
        let _ = std::fs::remove_file(&path);
        FactorStore::open(path).unwrap()
    }

    #[test]
    fn tells_asks_and_forgets() {
        let store = store();
        let mut engine = SigmaEngine::new();
        assert!(reply(&mut engine, &store, "Colonel West is American.").starts_with("Got it"));
        assert!(reply(&mut engine, &store, "Nono is a hostile nation.").starts_with("Got it"));
        assert!(reply(&mut engine, &store, "Colonel West sold missiles to Nono.").starts_with("Got it"));
        assert!(reply(
            &mut engine,
            &store,
            "When an American sells weapons to a hostile nation, that American is a criminal."
        )
        .starts_with("Got it"));
        assert!(reply(&mut engine, &store, "Missiles are weapons.").starts_with("Got it"));
        let answer = reply(&mut engine, &store, "Is Colonel West a criminal?");
        assert!(answer.to_lowercase().starts_with("yes"), "{answer}");
        assert_eq!(store.load_told().unwrap().len(), 5);
        let facts = reply(&mut engine, &store, "/facts");
        assert!(facts.contains("Nono is a hostile nation"), "{facts}");

        assert_eq!(reply(&mut engine, &store, "forget that Nono is a hostile nation."), "OK, I forgot that.");
        assert_eq!(store.load_told().unwrap().len(), 4);
        let answer = reply(&mut engine, &store, "Is Colonel West a criminal?");
        assert!(!answer.to_lowercase().starts_with("yes"), "{answer}");
        assert_eq!(reply(&mut engine, &store, "forget that Nono is a hostile nation."), "You never told me that.");
    }

    #[test]
    fn converses() {
        let store = store();
        let mut engine = SigmaEngine::new();
        assert!(reply(&mut engine, &store, "My sister Anna lives in Lisbon.").starts_with("Got it"));
        assert_eq!(reply(&mut engine, &store, "Where does she live?"), "Your sister Anna lives in Lisbon.");
        assert!(reply(&mut engine, &store, "My name is Stylianos.").starts_with("Got it"));
        assert!(reply(&mut engine, &store, "My name is Stelios.").contains("updated"));
        let said = store.load_said().unwrap();
        assert_eq!(said, ["My sister Anna lives in Lisbon", "My name is Stelios"]);
        // A restart: what was said is read again.
        let mut fresh = SigmaEngine::new();
        fresh.load_said(&said);
        assert_eq!(reply(&mut fresh, &store, "What is my name?"), "Your name is Stelios.");
        assert_eq!(reply(&mut fresh, &store, "forget that My sister Anna lives in Lisbon"), "OK, I forgot that.");
        assert_eq!(store.load_said().unwrap().len(), 1);
    }

    #[test]
    fn commands_and_limits() {
        let store = store();
        let mut engine = SigmaEngine::new();
        assert!(reply(&mut engine, &store, "/start").contains("forget that"));
        assert!(reply(&mut engine, &store, "/help@SigmaBot").contains("forget that"));
        assert!(reply(&mut engine, &store, "/launch").starts_with("I don't know that command"));
        assert_eq!(reply(&mut engine, &store, "/facts"), "Nobody told me anything yet.");
        assert!(reply(&mut engine, &store, &"a".repeat(MAX_TEXT + 1)).starts_with("That's too long"));
        assert!(not_allowed(42).contains("--telegram-chat 42"));
    }

    #[test]
    fn reads_updates() {
        let updates = json!([
            { "update_id": 7, "message": { "chat": { "id": 11 }, "text": "hello" } },
            { "update_id": 8, "message": { "chat": { "id": 12 }, "sticker": {} } },
            { "update_id": 9, "edited_message": {} }
        ]);
        let (messages, next) = parse_updates(&updates);
        assert_eq!(messages, vec![Incoming { chat: 11, text: "hello".into() }]);
        assert_eq!(next, 10);
        assert_eq!(parse_updates(&json!(null)), (vec![], 0));
    }

    #[test]
    fn checks_the_token() {
        assert!(Bot::new("123456:ABC-def_9", [1]).is_ok());
        for bad in ["", "abc", "12:", ":abc", "12:a/b", "x1:abc"] {
            assert!(Bot::new(bad, [1]).is_err(), "{bad}");
        }
        assert!(Bot::new("1:a", [5]).unwrap().allows(5));
        assert!(!Bot::new("1:a", [5]).unwrap().allows(6));
    }

    #[test]
    fn strangers_are_told_their_id_once_an_hour_and_only_so_many() {
        let mut strangers = Strangers::default();
        let start = Instant::now();
        assert!(strangers.should_tell(7, start));
        for _ in 0..100 {
            assert!(!strangers.should_tell(7, start + Duration::from_secs(5)));
        }
        let mut told = 1;
        for chat in 100..200 {
            told += strangers.should_tell(chat, start + Duration::from_secs(10)) as usize;
        }
        assert_eq!(told, MAX_STRANGERS_PER_HOUR);
        // An hour after it was told, a chat may be told again.
        assert!(strangers.should_tell(7, start + STRANGER_EVERY + Duration::from_secs(1)));
    }
}
