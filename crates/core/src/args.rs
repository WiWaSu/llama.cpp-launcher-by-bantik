//! Формирование аргументов llama.cpp с учётом пользовательских алиасов.
use std::collections::HashSet;
use std::path::Path;
use anyhow::{bail, Result};
use crate::{config::Config, models::Model};

fn canonical(flag: &str) -> &str {
    match flag {
        "-m" => "--model", "-c" => "--ctx-size", "-ngl" | "--n-gpu-layers" => "--gpu-layers",
        "-fa" => "--flash-attn", "-t" => "--threads", "--temperature" => "--temp",
        "--no-jinja" => "--jinja", "-cmoe" | "-ncmoe" | "--n-cpu-moe" => "--cpu-moe",
        "-rea" => "--reasoning", "-ctk" => "--cache-type-k", "-ctv" => "--cache-type-v",
        "-np" => "--parallel", "-lm" | "--no-mmap" | "--mmap" => "--load-mode",
        "--chat-template" => "--chat-template-file", "-ot" => "--override-tensor", x => x,
    }
}

/// Небольшой shell-like tokenizer: поддерживает двойные/одинарные кавычки и backslash.
pub fn split_extra(input: &str) -> Result<Vec<String>> {
    let mut out = Vec::new(); let mut cur = String::new();
    let mut quote: Option<char> = None; let mut escaped = false;
    for ch in input.chars() {
        if escaped { cur.push(ch); escaped = false; continue; }
        if ch == '\\' && quote != Some('\'') { escaped = true; continue; }
        if let Some(q) = quote { if ch == q { quote = None; } else { cur.push(ch); } continue; }
        if ch == '"' || ch == '\'' { quote = Some(ch); continue; }
        if ch.is_whitespace() { if !cur.is_empty() { out.push(std::mem::take(&mut cur)); } } else { cur.push(ch); }
    }
    if escaped { cur.push('\\'); }
    if quote.is_some() { bail!("unclosed quote in the arguments"); }
    if !cur.is_empty() { out.push(cur); }
    Ok(out)
}

pub fn build_args(config: &Config, model: &Model, server: bool, log_path: &Path, template: Option<&Path>, no_mmap: &[String]) -> Result<Vec<String>> {
    let extra = split_extra(crate::launch::preset_args(config, model))?;
    let mut given = HashSet::new();
    for token in &extra { if token.starts_with('-') { let flag = token.split('=').next().unwrap_or(token); given.insert(canonical(flag).to_owned()); } }
    let mut args = Vec::new();
    let mut add = |flag: &str, values: &[String]| { if !given.contains(canonical(flag)) { args.push(flag.to_owned()); args.extend(values.iter().cloned()); } };
    add("-m", &[model.path.to_string_lossy().into_owned()]);
    if config.ctx > 0 { add("-c", &[config.ctx.to_string()]); }
    if config.ngl >= 999 { add("-ngl", &["all".into()]); } else if config.ngl >= 0 { add("-ngl", &[config.ngl.to_string()]); }
    if config.fa != "auto" { add("-fa", &[config.fa.clone()]); }
    if config.threads > 0 { add("-t", &[config.threads.to_string()]); }
    add("--temp", &[config.temp.to_string()]);
    if config.flag_jinja { add("--jinja", &[]); }
    if config.flag_cpu_moe { add("--cpu-moe", &[]); }
    if config.flag_reasoning { add("--reasoning", &["off".into()]); }
    if config.flag_kv_cache { add("-ctk", &["q8_0".into()]); add("-ctv", &["q8_0".into()]); if config.fa == "auto" { add("-fa", &["on".into()]); } }
    if config.flag_no_mmap && (config.flag_cpu_moe || given.contains("--cpu-moe") || given.contains("--override-tensor")) { if let Some((flag, rest)) = no_mmap.split_first() { add(flag, rest); } }
    if let Some(path) = template { add("--chat-template-file", &[path.to_string_lossy().into_owned()]); }
    if server {
        add("-np", &[config.parallel.max(1).to_string()]);
        add("--host", &["127.0.0.1".into()]); add("--port", &[config.port.to_string()]);
        add("--log-file", &[log_path.to_string_lossy().into_owned()]);
    }
    args.extend(extra);
    Ok(args)
}

#[cfg(test)] mod tests {
    use super::*;
    #[test] fn tokenizer_quotes() { let parsed = split_extra("--foo \"hello world\" -ngl 20").expect("valid input"); assert_eq!(parsed, vec!["--foo", "hello world", "-ngl", "20"]); }
    #[test] fn alias_is_canonicalized() { assert_eq!(canonical("-ngl"), "--gpu-layers"); }
}
