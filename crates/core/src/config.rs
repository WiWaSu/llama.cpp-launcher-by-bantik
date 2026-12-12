//! Конфигурация и атомарное хранение `llm.json`.
//!
//! Формат сохраняет совместимость с PowerShell-версией: имена legacy-полей
//! сериализуются как `modelPresets`, `activePreset`, `flag_jinja` и т. д.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;

fn default_ctx() -> u64 {
    0
}

fn default_ngl() -> i32 {
    -1
}

fn default_temp() -> f32 {
    0.7
}

fn default_fa() -> String {
    "auto".to_owned()
}

fn default_port() -> u16 {
    8080
}

fn default_theme() -> String {
    "cyberpunk".to_owned()
}

fn default_true() -> bool {
    true
}

fn default_max_agent_steps() -> usize {
    20
}

fn default_parallel() -> u32 {
    1
}

fn default_presets() -> Vec<Preset> {
    vec![Preset {
        name: "Default".to_owned(),
        args: String::new(),
    }]
}

/// Преобразует legacy `folder: "C:\\models"` и современный
/// `folders: ["C:\\models", "D:\\gguf"]` в единый `Vec<PathBuf>`.
fn deserialize_path_list<'de, D>(deserializer: D) -> std::result::Result<Vec<PathBuf>, D::Error>
where
    D: Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum PathList {
        One(PathBuf),
        Many(Vec<PathBuf>),
        Empty(()),
    }

    match PathList::deserialize(deserializer)? {
        PathList::One(path) => Ok(if path.as_os_str().is_empty() {
            Vec::new()
        } else {
            vec![path]
        }),
        PathList::Many(paths) => Ok(paths
            .into_iter()
            .filter(|path| !path.as_os_str().is_empty())
            .collect()),
        PathList::Empty(()) => Ok(Vec::new()),
    }
}

/// Проект: общие инструкции, папка и память для группы чатов.
#[derive(Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Project {
    pub id: String,
    pub name: String,
    pub prompt: String,
    pub folder: Option<PathBuf>,
}

/// Один пользовательский пресет аргументов llama.cpp.
#[derive(Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Preset {
    pub name: String,
    pub args: String,
}

impl Default for Preset {
    fn default() -> Self {
        Self {
            name: "Default".to_owned(),
            args: String::new(),
        }
    }
}

/// Параметры агентного режима.
#[derive(Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AgentConfig {
    pub sandbox: Option<PathBuf>,
    #[serde(default = "default_max_agent_steps")]
    pub max_steps: usize,
    /// Запрашивать подтверждение перед изменением файлов.
    #[serde(default = "default_true")]
    pub approve_writes: bool,
    /// Запрашивать подтверждение перед запуском файлов/команд.
    #[serde(default = "default_true")]
    pub approve_runs: bool,
}

impl Default for AgentConfig {
    fn default() -> Self {
        Self {
            sandbox: None,
            max_steps: default_max_agent_steps(),
            approve_writes: true,
            approve_runs: true,
        }
    }
}

/// Полная конфигурация лаунчера.
///
/// `PathBuf` используется для всех файловых путей. Поля с `alias` читают
/// короткие имена из ранних/ручных конфигов, но при записи сохраняют точные
/// legacy-имена PowerShell-версии.
///
/// `extra_fields` сохраняет неизвестные ключи JSON, чтобы новая версия
/// лаунчера не уничтожала настройки, добавленные более поздней версией.
#[derive(Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    pub llama: PathBuf,

    #[serde(
        default,
        deserialize_with = "deserialize_path_list",
        alias = "folder"
    )]
    pub folders: Vec<PathBuf>,

    pub model: PathBuf,

    #[serde(default = "default_ctx")]
    pub ctx: u64,
    #[serde(default = "default_ngl")]
    pub ngl: i32,
    #[serde(default = "default_temp")]
    pub temp: f32,
    #[serde(default = "default_fa")]
    pub fa: String,
    pub threads: usize,
    #[serde(default = "default_port")]
    pub port: u16,

    #[serde(alias = "llamaArgs")]
    pub extra: String,

    pub order: Vec<String>,
    #[serde(default = "default_theme")]
    pub theme: String,
    #[serde(default = "default_true")]
    pub show_gpu: bool,

    #[serde(alias = "jinja")]
    pub flag_jinja: bool,
    #[serde(alias = "cpu_moe")]
    pub flag_cpu_moe: bool,
    #[serde(alias = "reasoning")]
    pub flag_reasoning: bool,
    #[serde(alias = "kv_cache")]
    pub flag_kv_cache: bool,
    #[serde(alias = "strip_think")]
    pub flag_strip_think: bool,
    #[serde(alias = "no_mmap")]
    pub flag_no_mmap: bool,
    #[serde(alias = "web")]
    pub flag_web: bool,
    pub search: String,
    pub lang: String,

    #[serde(rename = "modelPresets", alias = "model_presets")]
    pub model_presets: BTreeMap<String, String>,

    pub presets: Vec<Preset>,
    pub projects: Vec<Project>,
    #[serde(rename = "activePreset", alias = "active_preset")]
    pub active_preset: String,

    // Новые настройки интерфейса и агента.
    pub show_log_panel: bool,
    pub compact: bool,
    pub agent: AgentConfig,

    // Новые параметры llama-server.
    pub draft_model: Option<PathBuf>,
    pub grammar_file: Option<PathBuf>,
    /// Не выводить это значение в логи. Поле хранится в конфиге пользователя.
    pub api_key: Option<String>,
    #[serde(default = "default_parallel")]
    pub parallel: u32,
    pub slot_save_path: Option<PathBuf>,
    pub embeddings: bool,
    pub override_tensor: Vec<String>,
    pub lora_adapter: Vec<PathBuf>,
    pub rope_scaling: Option<String>,
    pub cache_type_k: String,
    pub cache_type_v: String,

    // Метки папок и избранное — хранятся отдельно, чтобы `folders` оставался
    // массивом строк и был совместим с исходным `llm.json`.
    pub folder_labels: BTreeMap<String, String>,
    pub favorite_models: BTreeSet<String>,

    #[serde(flatten)]
    pub extra_fields: BTreeMap<String, Value>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            llama: PathBuf::new(),
            folders: Vec::new(),
            model: PathBuf::new(),
            ctx: default_ctx(),
            ngl: default_ngl(),
            temp: default_temp(),
            fa: default_fa(),
            threads: 0,
            port: default_port(),
            extra: String::new(),
            order: Vec::new(),
            theme: default_theme(),
            show_gpu: true,
            flag_jinja: false,
            flag_cpu_moe: false,
            flag_reasoning: false,
            flag_kv_cache: false,
            flag_strip_think: true,
            flag_no_mmap: true,
            flag_web: true,
            search: String::new(),
            lang: String::new(),
            model_presets: BTreeMap::new(),
            presets: default_presets(),
            active_preset: "Default".to_owned(),
            show_log_panel: false,
            compact: false,
            agent: AgentConfig::default(),
            projects: Vec::new(),
            draft_model: None,
            grammar_file: None,
            api_key: None,
            parallel: default_parallel(),
            slot_save_path: None,
            embeddings: false,
            override_tensor: Vec::new(),
            lora_adapter: Vec::new(),
            rope_scaling: None,
            cache_type_k: String::new(),
            cache_type_v: String::new(),
            folder_labels: BTreeMap::new(),
            favorite_models: BTreeSet::new(),
            extra_fields: BTreeMap::new(),
        }
    }
}

impl Config {
    /// Нормализует значения после десериализации и сохраняет ожидаемые
    /// инварианты интерфейса. Не переписывает пользовательские пути.
    pub fn normalize(&mut self) {
        self.folders
            .retain(|path| !path.as_os_str().is_empty());

        if self.presets.is_empty() {
            self.presets = default_presets();
        }

        if !matches!(
            self.theme.as_str(),
            "cyberpunk" | "matrix" | "classic" | "nord" | "dracula" | "solarized-dark"
        ) {
            self.theme = default_theme();
        }

        if !matches!(self.fa.as_str(), "auto" | "on" | "off") {
            self.fa = default_fa();
        }

        if self.agent.max_steps == 0 {
            self.agent.max_steps = default_max_agent_steps();
        }

        if self.parallel == 0 {
            self.parallel = default_parallel();
        }
    }

    /// Возвращает путь к JSON-конфигурации рядом с исполняемым файлом.
    pub fn path_beside_executable(executable: &Path) -> PathBuf {
        executable
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join("llm.json")
    }

    /// Поддержка legacy-механизма `-Folder`: добавляет каталог без дублей.
    pub fn add_folder(&mut self, path: PathBuf) -> bool {
        if path.as_os_str().is_empty() || self.folders.iter().any(|item| item == &path) {
            return false;
        }
        self.folders.push(path);
        true
    }

    /// Переносит старый глобальный `activePreset` в привязку к выбранной
    /// модели, как это делал PowerShell-лаунчер при первом запуске.
    pub fn migrate_legacy_active_preset(&mut self, model_name: &str) -> bool {
        if model_name.is_empty()
            || !self.model_presets.is_empty()
            || self.active_preset.is_empty()
            || self.active_preset == "Default"
        {
            return false;
        }

        self.model_presets
            .insert(model_name.to_owned(), self.active_preset.clone());
        true
    }

    /// Удобная проверка выбранного пути модели.
    pub fn has_selected_model(&self) -> bool {
        !self.model.as_os_str().is_empty()
    }
}

/// Хранилище конфигурации. Временный файл создаётся в той же папке,
/// поэтому финальное переименование выполняется в пределах одного тома.
pub struct ConfigStore {
    path: PathBuf,
}

impl ConfigStore {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Загружает конфиг. Если файла ещё нет, возвращает defaults.
    /// Повреждённый JSON не маскируется: ошибка возвращается вызывающему коду.
    pub fn load_or_default(&self) -> Result<Config> {
        if !self.path.exists() {
            return Ok(Config::default());
        }
        self.load()
    }

    pub fn load(&self) -> Result<Config> {
        let bytes = fs::read(&self.path)
            .with_context(|| format!("could not read {}", self.path.display()))?;
        let mut config: Config = serde_json::from_slice(&bytes)
            .with_context(|| format!("invalid JSON in {}", self.path.display()))?;
        config.normalize();
        Ok(config)
    }

    /// Атомарная запись: JSON -> `llm.json.tmp` -> rename `llm.json`.
    pub fn save(&self, config: &Config) -> Result<()> {
        let parent = self
            .path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        fs::create_dir_all(parent)
            .with_context(|| format!("не удалось создать {}", parent.display()))?;

        let temp_path = append_suffix(&self.path, ".tmp");
        let bytes = serde_json::to_vec_pretty(config)
            .context("не удалось сериализовать конфигурацию")?;

        let write_result = (|| -> Result<()> {
            let mut file = OpenOptions::new()
                .create(true)
                .truncate(true)
                .write(true)
                .open(&temp_path)
                .with_context(|| format!("не удалось создать {}", temp_path.display()))?;
            file.write_all(&bytes)
                .with_context(|| format!("не удалось записать {}", temp_path.display()))?;
            file.write_all(b"\n")
                .with_context(|| format!("не удалось завершить {}", temp_path.display()))?;
            file.sync_all()
                .with_context(|| format!("не удалось синхронизировать {}", temp_path.display()))?;
            Ok(())
        })();

        if let Err(error) = write_result {
            let _ = fs::remove_file(&temp_path);
            return Err(error);
        }

        if let Err(error) = fs::rename(&temp_path, &self.path) {
            let _ = fs::remove_file(&temp_path);
            return Err(error).with_context(|| {
                format!(
                    "не удалось атомарно заменить {} файлом {}",
                    self.path.display(),
                    temp_path.display()
                )
            });
        }

        Ok(())
    }
}

fn append_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut value = path.as_os_str().to_os_string();
    value.push(suffix);
    PathBuf::from(value)
}

#[cfg(test)]
mod tests {
    use super::{AgentConfig, Config, ConfigStore, Preset};
    use std::path::PathBuf;

    #[test]
    fn defaults_match_powershell_launcher() {
        let config = Config::default();

        assert_eq!(config.ctx, 0);
        assert_eq!(config.ngl, -1);
        assert!((config.temp - 0.7).abs() < f32::EPSILON);
        assert_eq!(config.fa, "auto");
        assert_eq!(config.port, 8080);
        assert_eq!(config.theme, "cyberpunk");
        assert!(config.show_gpu);
        assert!(!config.flag_jinja);
        assert!(config.flag_strip_think);
        assert!(config.flag_no_mmap);
        assert!(config.flag_web);
        assert_eq!(config.presets.len(), 1);
        assert_eq!(config.presets[0].name, "Default");
        assert_eq!(config.agent.max_steps, 20);
        assert!(config.agent.approve_writes);
        assert!(config.agent.approve_runs);
    }

    #[test]
    fn reads_legacy_powershell_json_names() -> anyhow::Result<()> {
        let json = br#"
        {
          "llama": "C:\\llama",
          "folder": "D:\\Models",
          "model": "D:\\Models\\qwen.gguf",
          "ctx": 8192,
          "ngl": 24,
          "temp": 0.65,
          "fa": "on",
          "threads": 8,
          "port": 8090,
          "llamaArgs": "--batch-size 512",
          "theme": "matrix",
          "show_gpu": false,
          "flag_jinja": true,
          "flag_strip_think": false,
          "modelPresets": { "qwen": "Coder" },
          "presets": [{ "name": "Coder", "args": "--jinja" }],
          "activePreset": "Coder"
        }
        "#;

        let mut config: Config = serde_json::from_slice(json)?;
        config.normalize();

        assert_eq!(config.llama, PathBuf::from(r"C:\llama"));
        assert_eq!(config.folders, vec![PathBuf::from(r"D:\Models")]);
        assert_eq!(config.model, PathBuf::from(r"D:\Models\qwen.gguf"));
        assert_eq!(config.extra, "--batch-size 512");
        assert_eq!(config.model_presets.get("qwen").map(String::as_str), Some("Coder"));
        assert_eq!(config.active_preset, "Coder");
        assert!(config.flag_jinja);
        assert!(!config.flag_strip_think);
        assert!(!config.show_gpu);
        assert_eq!(config.theme, "matrix");
        Ok(())
    }

    #[test]
    fn reads_aliases_and_preserves_unknown_fields() -> anyhow::Result<()> {
        let json = br#"
        {
          "jinja": true,
          "cpu_moe": true,
          "reasoning": true,
          "kv_cache": true,
          "strip_think": false,
          "no_mmap": false,
          "web": false,
          "future_setting": { "enabled": true }
        }
        "#;

        let config: Config = serde_json::from_slice(json)?;

        assert!(config.flag_jinja);
        assert!(config.flag_cpu_moe);
        assert!(config.flag_reasoning);
        assert!(config.flag_kv_cache);
        assert!(!config.flag_strip_think);
        assert!(!config.flag_no_mmap);
        assert!(!config.flag_web);
        assert_eq!(
            config.extra_fields.get("future_setting").and_then(|v| v.get("enabled")),
            Some(&serde_json::Value::Bool(true))
        );
        Ok(())
    }

    #[test]
    fn empty_presets_and_invalid_theme_are_normalized() {
        let mut config = Config {
            theme: "unknown-theme".to_owned(),
            presets: Vec::<Preset>::new(),
            ..Config::default()
        };

        config.normalize();

        assert_eq!(config.theme, "cyberpunk");
        assert_eq!(config.presets.len(), 1);
        assert_eq!(config.presets[0].name, "Default");
    }

    #[test]
    fn agent_defaults_are_safe() {
        let agent = AgentConfig::default();
        assert_eq!(agent.max_steps, 20);
        assert!(agent.approve_writes);
        assert!(agent.approve_runs);
        assert!(agent.sandbox.is_none());
    }

    #[test]
    fn config_store_round_trip_and_atomic_temp_cleanup() -> anyhow::Result<()> {
        let temp = tempfile::tempdir()?;
        let path = temp.path().join("llm.json");
        let store = ConfigStore::new(&path);

        let mut config = Config::default();
        config.ctx = 16384;
        config.model = PathBuf::from(r"D:\Models\model.gguf");
        config.api_key = Some("test-secret-do-not-log".to_owned());
        store.save(&config)?;

        let loaded = store.load()?;
        assert_eq!(loaded.ctx, 16384);
        assert_eq!(loaded.model, config.model);
        assert_eq!(loaded.api_key.as_deref(), Some("test-secret-do-not-log"));
        assert!(path.exists());
        assert!(!temp.path().join("llm.json.tmp").exists());
        Ok(())
    }

    #[test]
    fn add_folder_rejects_duplicates_and_empty_paths() {
        let mut config = Config::default();
        assert!(!config.add_folder(PathBuf::new()));
        assert!(config.add_folder(PathBuf::from(r"D:\Models")));
        assert!(!config.add_folder(PathBuf::from(r"D:\Models")));
        assert_eq!(config.folders.len(), 1);
    }
}
