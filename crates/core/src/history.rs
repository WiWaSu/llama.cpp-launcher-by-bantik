//! История чатов: один JSON-файл на диалог.
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Chat {
    pub id: String,
    pub title: String,
    pub updated: i64,
    pub model: String,
    pub folder: Option<PathBuf>,
    pub project: String,
    pub messages: Vec<Value>,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
pub struct ChatMeta {
    pub id: String,
    pub title: String,
    pub updated: i64,
    pub project: String,
}

pub struct ChatStore {
    dir: PathBuf,
}

pub fn new_id() -> String {
    chrono::Local::now().format("%Y%m%d-%H%M%S-%3f").to_string()
}

pub fn now() -> i64 {
    chrono::Local::now().timestamp()
}

/// Заголовок из первого сообщения: одна строка, не длиннее `max` символов.
pub fn title_from(text: &str, max: usize) -> String {
    let line = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if line.chars().count() <= max {
        return line;
    }
    let cut: String = line.chars().take(max).collect();
    match cut.rfind(' ') {
        Some(i) if i > max / 2 => format!("{}…", &cut[..i]),
        _ => format!("{cut}…"),
    }
}

impl ChatStore {
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self { dir: dir.into() }
    }

    fn file(&self, id: &str) -> PathBuf {
        let safe: String = id.chars().filter(|c| c.is_ascii_alphanumeric() || *c == '-').collect();
        self.dir.join(format!("{safe}.json"))
    }

    pub fn list(&self) -> Vec<ChatMeta> {
        let Ok(rd) = std::fs::read_dir(&self.dir) else { return Vec::new() };
        let mut out: Vec<ChatMeta> = rd
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "json"))
            .filter_map(|p| std::fs::read(&p).ok())
            .filter_map(|b| serde_json::from_slice::<ChatMeta>(&b).ok())
            .filter(|m| !m.id.is_empty())
            .collect();
        out.sort_by(|a, b| b.updated.cmp(&a.updated));
        out
    }

    pub fn load(&self, id: &str) -> Result<Chat> {
        let bytes = std::fs::read(self.file(id)).context("chat not found")?;
        Ok(serde_json::from_slice(&bytes)?)
    }

    pub fn save(&self, chat: &Chat) -> Result<()> {
        std::fs::create_dir_all(&self.dir)?;
        let path = self.file(&chat.id);
        let tmp = path.with_extension("tmp");
        std::fs::write(&tmp, serde_json::to_vec_pretty(chat)?)?;
        std::fs::rename(&tmp, &path)?;
        Ok(())
    }

    pub fn delete(&self, id: &str) -> Result<()> {
        let path = self.file(id);
        if path.exists() {
            std::fs::remove_file(path)?;
        }
        Ok(())
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn save_list_load_delete() {
        let dir = tempfile::tempdir().expect("tmp");
        let store = ChatStore::new(dir.path().join("chats"));
        let mut a = Chat { id: "20260101-000000-001".into(), title: "A".into(), updated: 1, ..Default::default() };
        store.save(&a).expect("save a");
        let b = Chat { id: "20260101-000000-002".into(), title: "B".into(), updated: 2, ..Default::default() };
        store.save(&b).expect("save b");
        assert_eq!(store.list().iter().map(|m| m.title.as_str()).collect::<Vec<_>>(), ["B", "A"]);
        a.updated = 3;
        store.save(&a).expect("resave");
        assert_eq!(store.list()[0].title, "A");
        store.delete(&b.id).expect("delete");
        assert_eq!(store.list().len(), 1);
        assert_eq!(store.load(&a.id).expect("load").updated, 3);
    }

    #[test]
    fn titles_are_short() {
        assert_eq!(title_from("  привет\nмир  ", 40), "привет мир");
        let t = title_from("раз два три четыре пять шесть семь", 20);
        assert!(t.ends_with('…') && t.chars().count() <= 21);
    }
}
