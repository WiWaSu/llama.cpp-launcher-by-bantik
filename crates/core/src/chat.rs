use std::{path::PathBuf, time::Duration};
use anyhow::{Context, Result};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use tokio::{io::AsyncWriteExt, time::timeout};
use reqwest::Client;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChatMessage { pub role: String, pub content: String }
#[derive(Serialize)] struct ChatRequest<'a> { model: &'a str, messages: &'a [ChatMessage], stream: bool, temperature: f32 }

pub async fn stream_chat<F>(base_url: &str, model: &str, messages: &[ChatMessage], temperature: f32, mut on_token: F) -> Result<()>
where F: FnMut(&str) -> Result<()> {
    let client = Client::builder().connect_timeout(Duration::from_secs(10)).timeout(Duration::from_secs(600)).build()?;
    let response = client.post(format!("{base_url}/v1/chat/completions")).json(&ChatRequest { model, messages, stream: true, temperature }).send().await.context("chat completion request failed")?.error_for_status()?;
    let mut stream = response.bytes_stream(); let mut buffer = String::new();
    while let Some(chunk) = stream.next().await { let bytes = chunk?; buffer.push_str(&String::from_utf8_lossy(&bytes));
        while let Some(pos) = buffer.find("\n\n") { let event = buffer[..pos].to_owned(); buffer.drain(..pos + 2); for line in event.lines() { if let Some(data) = line.strip_prefix("data:") { let data = data.trim(); if data == "[DONE]" { return Ok(()); } if let Ok(v) = serde_json::from_str::<serde_json::Value>(data) { if let Some(token) = v.pointer("/choices/0/delta/content").and_then(|v| v.as_str()) { on_token(token)?; } } } } }
    }
    Ok(())
}

pub async fn save_jsonl(path: PathBuf, messages: &[ChatMessage]) -> Result<()> {
    if let Some(parent) = path.parent() { tokio::fs::create_dir_all(parent).await?; }
    let mut file = tokio::fs::OpenOptions::new().create(true).append(true).open(path).await?;
    for message in messages { let mut line = serde_json::to_vec(message)?; line.push(b'\n'); timeout(Duration::from_secs(5), file.write_all(&line)).await.context("session write timeout")??; }
    Ok(())
}
