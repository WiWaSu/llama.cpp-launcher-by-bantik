//! Безопасное ядро файловых инструментов агента. Команды ОС требуют явного approval.
use std::{path::{Path, PathBuf}, process::Stdio, time::Duration};
use anyhow::{bail, Context, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use tokio::{process::Command, time::timeout};

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "tool", rename_all = "snake_case")]
pub enum AgentToolCall {
    ListDir { path: String }, ReadFile { path: String }, WriteFile { path: String, content: String },
    Glob { pattern: String }, Grep { path: String, needle: String },
    RunFile { path: String }, Bash { command: String }, Powershell { command: String },
}

pub fn resolve_sandbox_path(root: &Path, relative: &str) -> Result<PathBuf> {
    let root = root.canonicalize().context("sandbox root does not exist")?;
    let candidate = root.join(relative);
    let parent = candidate.parent().context("invalid relative path")?;
    let canonical_parent = parent.canonicalize().context("parent directory does not exist")?;
    if !canonical_parent.starts_with(&root) { bail!("path escapes sandbox"); }
    if candidate.exists() { let canonical = candidate.canonicalize()?; if !canonical.starts_with(&root) { bail!("symlink escapes sandbox"); } return Ok(canonical); }
    Ok(canonical_parent.join(candidate.file_name().context("missing file name")?))
}

pub async fn execute_file_tool(call: AgentToolCall, sandbox: &Path, approve_write: bool, approve_run: bool) -> Result<String> {
    match call {
        AgentToolCall::ListDir { path } => { let target = resolve_sandbox_path(sandbox, &path)?; let mut entries = tokio::fs::read_dir(target).await?; let mut names = Vec::new(); while let Some(entry) = entries.next_entry().await? { names.push(entry.file_name().to_string_lossy().into_owned()); } names.sort(); Ok(names.join("\n")) }
        AgentToolCall::ReadFile { path } => { let target = resolve_sandbox_path(sandbox, &path)?; let meta = tokio::fs::metadata(&target).await?; if meta.len() > 2 * 1024 * 1024 { bail!("file exceeds 2 MiB limit"); } Ok(tokio::fs::read_to_string(target).await?) }
        AgentToolCall::WriteFile { path, content } => { if !approve_write { bail!("write requires user approval"); } if content.len() > 2 * 1024 * 1024 { bail!("content exceeds 2 MiB limit"); } let target = resolve_sandbox_path(sandbox, &path)?; tokio::fs::write(target, content).await?; Ok("written".into()) }
        AgentToolCall::Glob { pattern } => { let mut matches = Vec::new(); for entry in walkdir::WalkDir::new(sandbox).follow_links(false).max_depth(12) { let entry = entry?; if entry.file_type().is_file() && entry.path().to_string_lossy().contains(&pattern.replace('*', "")) { matches.push(entry.path().strip_prefix(sandbox)?.display().to_string()); } if matches.len() >= 500 { break; } } Ok(matches.join("\n")) }
        AgentToolCall::Grep { path, needle } => { let target = resolve_sandbox_path(sandbox, &path)?; let text = tokio::fs::read_to_string(target).await?; Ok(text.lines().enumerate().filter(|(_, line)| line.contains(&needle)).map(|(n,line)| format!("{}:{}", n+1, line)).take(500).collect::<Vec<_>>().join("\n")) }
        AgentToolCall::RunFile { path } => { if !approve_run { bail!("run_file requires user approval"); } let target = resolve_sandbox_path(sandbox, &path)?; let ext = target.extension().and_then(|x| x.to_str()).unwrap_or("").to_ascii_lowercase(); let (exe, args): (&str, Vec<String>) = match ext.as_str() { "py" => ("python", vec![target.to_string_lossy().into_owned()]), "ps1" => ("powershell.exe", vec!["-NoProfile".into(), "-File".into(), target.to_string_lossy().into_owned()]), _ => bail!("only .py and .ps1 files are supported") }; run_approved(exe, &args).await }
        AgentToolCall::Bash { .. } | AgentToolCall::Powershell { .. } => bail!("interactive shell tools are intentionally disabled in this build; use an explicitly approved script file"),
    }
}

async fn run_approved(executable: &str, args: &[String]) -> Result<String> {
    let child = Command::new(executable).args(args).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).kill_on_drop(true).spawn().context("failed to start approved script")?;
    let output = timeout(Duration::from_secs(60), child.wait_with_output()).await.context("script timeout")??;
    let mut combined = output.stdout; combined.extend_from_slice(&output.stderr); combined.truncate(256 * 1024);
    Ok(String::from_utf8_lossy(&combined).into_owned())
}
