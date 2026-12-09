//! Поиск llama.cpp, выбор пресета, шаблон чата и оценка памяти.
use std::{
    fs::File,
    io::Read,
    path::{Path, PathBuf},
    process::Command,
    sync::OnceLock,
};

use crate::{config::Config, models::Model};

const TEMPLATE_KEY: &[u8] = b"tokenizer.chat_template";
const TEMPLATE_SCAN_BYTES: usize = 64 * 1024 * 1024;

pub fn find_llama(config: &Config, exe: &str) -> Option<PathBuf> {
    if !config.llama.as_os_str().is_empty() {
        let own = config.llama.join(exe);
        if own.is_file() {
            return Some(own);
        }
    }
    if let Ok(found) = which::which(exe) {
        return Some(found);
    }
    let packages = PathBuf::from(std::env::var_os("LOCALAPPDATA")?).join(r"Microsoft\WinGet\Packages");
    std::fs::read_dir(packages)
        .ok()?
        .flatten()
        .filter(|entry| entry.file_name().to_string_lossy().starts_with("ggml.llamacpp_"))
        .map(|entry| entry.path().join(exe))
        .find(|path| path.is_file())
}

/// Пресет модели; модели без привязки получают `Default`.
pub fn preset_name<'a>(config: &'a Config, model: &Model) -> &'a str {
    match config.model_presets.get(&model.name) {
        Some(name) if name == "Custom" || config.presets.iter().any(|p| &p.name == name) => name,
        _ => "Default",
    }
}

pub fn preset_args<'a>(config: &'a Config, model: &Model) -> &'a str {
    let name = preset_name(config, model);
    if name == "Custom" {
        return &config.extra;
    }
    config.presets.iter().find(|p| p.name == name).map(|p| p.args.as_str()).unwrap_or("")
}

pub fn has_chat_template(path: &Path) -> bool {
    let Ok(file) = File::open(path) else { return false };
    let mut buf = Vec::with_capacity(1 << 20);
    if file.take(TEMPLATE_SCAN_BYTES as u64).read_to_end(&mut buf).is_err() {
        return false;
    }
    buf.windows(TEMPLATE_KEY.len()).any(|w| w == TEMPLATE_KEY)
}

/// Для Qwen без встроенного шаблона (блобы Ollama) подставляется свой.
pub fn template_fix(model: &Model, templates_dir: &Path) -> Option<PathBuf> {
    let arch = model.meta.as_ref()?.arch.as_deref()?;
    if !arch.starts_with("qwen") || has_chat_template(&model.path) {
        return None;
    }
    let path = templates_dir.join("qwen.jinja");
    path.is_file().then_some(path)
}

static NO_MMAP: OnceLock<Vec<String>> = OnceLock::new();

/// Новые сборки llama.cpp заменили `--no-mmap` на `--load-mode none`.
pub fn no_mmap_args(server_exe: Option<&Path>) -> &'static [String] {
    NO_MMAP.get_or_init(|| {
        let help = server_exe
            .and_then(|exe| hidden(Command::new(exe)).arg("--help").output().ok())
            .map(|out| String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr))
            .unwrap_or_default();
        if help.contains("--load-mode") {
            vec!["--load-mode".into(), "none".into()]
        } else {
            vec!["--no-mmap".into()]
        }
    })
}

pub fn hidden(mut cmd: Command) -> Command {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    cmd
}

/// Байты весов и KV-кэша при заданном контексте.
pub struct Footprint {
    pub weights: u64,
    pub kv: u64,
}

pub fn footprint(model: &Model, ctx: u64) -> Footprint {
    let ctx = if ctx > 0 { ctx } else { model.meta.as_ref().map(|m| m.ctx_max.min(4096)).unwrap_or(4096) };
    let kv = model.meta.as_ref().map(|m| (m.kv_tok * ctx as f64) as u64).unwrap_or(0);
    Footprint { weights: model.size, kv }
}
