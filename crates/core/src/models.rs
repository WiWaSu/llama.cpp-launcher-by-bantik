//! Сканирование моделей GGUF, Ollama и каталогов LM Studio.
//!
//! Сканирование не следует по символическим ссылкам, обрабатывает shards как
//! одну модель и читает метаданные параллельно через Rayon. Метаданные
//! кэшируются по legacy-ключу `path|size|LastWriteTimeUtc.Ticks`.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::env;
use std::ffi::OsStr;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{anyhow, Context, Result};
use rayon::prelude::*;
use regex::Regex;
use serde::Deserialize;
use walkdir::WalkDir;

use crate::config::Config;
use crate::gguf::{self, Meta};

const OLLAMA_MODEL_MEDIA_TYPE: &str = "application/vnd.ollama.image.model";
const MAX_MANIFEST_BYTES: u64 = 8 * 1024 * 1024;

/// Источник модели. LM Studio хранит обычные GGUF-файлы в своей иерархии,
/// поэтому формат файла остаётся GGUF, а источник нужен для UI/импорта.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ModelSource {
    Gguf,
    Ollama,
    LmStudio,
}

/// Обнаруженный стандартный каталог приложения.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DetectedFolderKind {
    Ollama,
    LmStudio,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DetectedFolder {
    pub path: PathBuf,
    pub kind: DetectedFolderKind,
}

/// Запись модели для главного экрана и запуска llama-server.
#[derive(Clone, Debug)]
pub struct Model {
    pub name: String,
    /// Для GGUF/sharded — первый shard; для Ollama — blob из manifest.
    pub path: PathBuf,
    /// Размер всех частей модели, а не только первого shard.
    pub size: u64,
    pub modified: SystemTime,
    pub modified_ticks: u128,
    pub quant: Option<String>,
    pub source: ModelSource,
    pub shards: Vec<PathBuf>,
    pub expected_shards: u32,
    pub found_shards: u32,
    pub meta: Option<Meta>,
}

impl Model {
    pub fn is_sharded(&self) -> bool {
        self.expected_shards > 1
    }

    pub fn is_complete(&self) -> bool {
        self.found_shards == self.expected_shards
    }

    pub fn size_gib(&self) -> f64 {
        self.size as f64 / 1_073_741_824.0
    }
}

/// Параллельный сканер. Один экземпляр следует переиспользовать между
/// пересканированиями, чтобы повторно не читать GGUF metadata.
pub struct ModelScanner {
    cache: MetadataCache,
}

impl ModelScanner {
    /// Создаёт сканер с постоянным JSON-кэшем (обычно `llm-cache.json`).
    pub fn new(cache_path: impl Into<PathBuf>) -> Result<Self> {
        Ok(Self {
            cache: MetadataCache::load(cache_path.into())?,
        })
    }

    /// Создаёт сканер без записи кэша на диск. Полезно для тестов.
    pub fn in_memory() -> Self {
        Self {
            cache: MetadataCache::empty(),
        }
    }

    /// Сканирует только каталоги, перечисленные в `config.folders`.
    /// Ошибка одной недоступной папки не мешает сканированию остальных.
    pub fn scan(&self, config: &Config) -> Result<Vec<Model>> {
        let detected = detect_known_model_folders();
        let lm_studio_roots: Vec<PathBuf> = detected
            .iter()
            .filter(|folder| folder.kind == DetectedFolderKind::LmStudio)
            .map(|folder| canonical_or_original(&folder.path))
            .collect();

        // `par_iter` над Vec сохраняет порядок результатов, поэтому порядок
        // корневых папок остаётся детерминированным.
        let root_results: Vec<RootScan> = config
            .folders
            .par_iter()
            .map(|root| scan_root(root, &lm_studio_roots))
            .collect();

        let mut candidates = Vec::new();
        for result in root_results {
            candidates.extend(result.candidates);
        }

        // Один и тот же корень может быть добавлен несколько раз. На Windows
        // сравнение идентификаторов путей выполняем без учёта регистра.
        let mut seen_paths = HashSet::new();
        candidates.retain(|candidate| {
            let identity = path_identity(&candidate.path);
            seen_paths.insert(identity)
        });

        candidates.sort_by(|left, right| {
            left.name
                .to_lowercase()
                .cmp(&right.name.to_lowercase())
                .then_with(|| path_identity(&left.path).cmp(&path_identity(&right.path)))
        });

        // Чтение GGUF metadata — наиболее дорогая часть сканирования. Здесь
        // используем Rayon, не блокируя TUI-поток.
        let models: Result<Vec<Model>> = candidates
            .par_iter()
            .map(|candidate| {
                let meta = self.cache.get_or_read(candidate)?;
                Ok(Model {
                    name: candidate.name.clone(),
                    path: candidate.path.clone(),
                    size: candidate.size,
                    modified: candidate.modified,
                    modified_ticks: candidate.modified_ticks,
                    quant: candidate.quant.clone(),
                    source: candidate.source,
                    shards: candidate.shards.clone(),
                    expected_shards: candidate.expected_shards,
                    found_shards: candidate.found_shards,
                    meta,
                })
            })
            .collect();
        let mut models = models?;

        apply_configured_order(&mut models, &config.order);
        self.cache.save_if_persistent()?;
        Ok(models)
    }
}

/// Находит стандартные каталоги приложений и пользовательский `OLLAMA_MODELS`.
/// Возвращает только реально существующие директории без дубликатов.
pub fn detect_known_model_folders() -> Vec<DetectedFolder> {
    let home = user_home_dir();
    let ollama_override = env::var_os("OLLAMA_MODELS").map(PathBuf::from);
    detect_known_model_folders_at(home.as_deref(), ollama_override.as_deref())
}

/// Вынесено отдельно для детерминированного тестирования поиска каталогов.
pub fn detect_known_model_folders_at(
    home: Option<&Path>,
    ollama_override: Option<&Path>,
) -> Vec<DetectedFolder> {
    let mut candidates = Vec::new();

    if let Some(path) = ollama_override.filter(|path| path.is_dir()) {
        candidates.push(DetectedFolder {
            path: path.to_path_buf(),
            kind: DetectedFolderKind::Ollama,
        });
    }

    if let Some(home_dir) = home {
        candidates.push(DetectedFolder {
            path: home_dir.join(".ollama").join("models"),
            kind: DetectedFolderKind::Ollama,
        });
        candidates.push(DetectedFolder {
            path: home_dir.join(".lmstudio").join("models"),
            kind: DetectedFolderKind::LmStudio,
        });
        // Совместимость со старым расположением моделей LM Studio.
        candidates.push(DetectedFolder {
            path: home_dir.join(".cache").join("lm-studio").join("models"),
            kind: DetectedFolderKind::LmStudio,
        });
        // Пользовательский каталог может быть указан в settings.json.
        let settings_path = home_dir.join(".lmstudio").join("settings.json");
        if let Some(downloads_folder) = read_lmstudio_downloads_folder(&settings_path) {
            candidates.push(DetectedFolder {
                path: downloads_folder,
                kind: DetectedFolderKind::LmStudio,
            });
        }
    }

    let mut seen = HashSet::new();
    candidates
        .into_iter()
        .filter(|folder| folder.path.is_dir())
        .filter(|folder| seen.insert(path_identity(&canonical_or_original(&folder.path))))
        .collect()
}

/// Добавляет найденные каталоги в Config, не удаляя и не переупорядочивая
/// уже существующие папки. Возвращает только фактически добавленные записи.
pub fn auto_import_detected_folders(config: &mut Config) -> Vec<DetectedFolder> {
    let detected = detect_known_model_folders();
    let mut existing: HashSet<String> = config
        .folders
        .iter()
        .map(|path| path_identity(path))
        .collect();

    detected
        .into_iter()
        .filter(|folder| {
            let identity = path_identity(&folder.path);
            existing.insert(identity) && config.add_folder(folder.path.clone())
        })
        .collect()
}

fn read_lmstudio_downloads_folder(settings_path: &Path) -> Option<PathBuf> {
    let metadata = fs::metadata(settings_path).ok()?;
    if !metadata.is_file() || metadata.len() > 2 * 1024 * 1024 {
        return None;
    }
    let bytes = fs::read(settings_path).ok()?;
    let value: serde_json::Value = serde_json::from_slice(&bytes).ok()?;
    find_string_field(&value, "downloadsFolder").map(PathBuf::from)
}

fn find_string_field<'a>(value: &'a serde_json::Value, field_name: &str) -> Option<&'a str> {
    match value {
        serde_json::Value::Object(object) => {
            for (key, child) in object {
                if key.eq_ignore_ascii_case(field_name) {
                    if let Some(value) = child.as_str() {
                        return Some(value);
                    }
                }
                if let Some(value) = find_string_field(child, field_name) {
                    return Some(value);
                }
            }
            None
        }
        serde_json::Value::Array(items) => items
            .iter()
            .find_map(|child| find_string_field(child, field_name)),
        _ => None,
    }
}

fn user_home_dir() -> Option<PathBuf> {
    if let Some(path) = env::var_os("USERPROFILE") {
        return Some(PathBuf::from(path));
    }

    let drive = env::var_os("HOMEDRIVE")?;
    let home_path = env::var_os("HOMEPATH")?;
    let mut combined = PathBuf::from(drive);
    combined.push(home_path);
    Some(combined)
}

#[derive(Clone, Debug)]
struct Candidate {
    name: String,
    path: PathBuf,
    size: u64,
    modified: SystemTime,
    modified_ticks: u128,
    quant: Option<String>,
    source: ModelSource,
    shards: Vec<PathBuf>,
    expected_shards: u32,
    found_shards: u32,
}

#[derive(Default)]
struct RootScan {
    candidates: Vec<Candidate>,
}

fn scan_root(root: &Path, lm_studio_roots: &[PathBuf]) -> RootScan {
    if !root.is_dir() || is_reparse_point(root) {
        return RootScan::default();
    }

    let manifest_dirs = match direct_manifest_dirs(root) {
        Ok(directories) => directories,
        Err(error) => {
            tracing::warn!(path = %root.display(), %error, "не удалось прочитать корень моделей");
            return RootScan::default();
        }
    };

    // Повторяем структуру PS: если найдена пара manifests*/blobs, каталог
    // трактуется как Ollama store, а обычный GGUF-обход этого корня не делается.
    if !manifest_dirs.is_empty() && root.join("blobs").is_dir() {
        let mut candidates = Vec::new();
        for manifest_dir in manifest_dirs {
            candidates.extend(scan_ollama_manifest_dir(root, &manifest_dir));
        }
        return RootScan { candidates };
    }

    RootScan {
        candidates: scan_gguf_tree(root, lm_studio_roots),
    }
}

fn direct_manifest_dirs(root: &Path) -> Result<Vec<PathBuf>> {
    let entries = fs::read_dir(root)
        .with_context(|| format!("не удалось прочитать каталог {}", root.display()))?;
    let mut directories = Vec::new();
    for entry in entries {
        let entry = match entry {
            Ok(entry) => entry,
            Err(error) => {
                tracing::debug!(path = %root.display(), %error, "пропуск элемента каталога");
                continue;
            }
        };
        let file_type = match entry.file_type() {
            Ok(file_type) => file_type,
            Err(error) => {
                tracing::debug!(path = %entry.path().display(), %error, "не удалось получить тип файла");
                continue;
            }
        };
        if !file_type.is_dir() || is_reparse_point(&entry.path()) {
            continue;
        }
        let name = entry.file_name();
        if name.to_string_lossy().to_ascii_lowercase().starts_with("manifests") {
            directories.push(entry.path());
        }
    }
    directories.sort();
    Ok(directories)
}

fn scan_ollama_manifest_dir(root: &Path, manifest_dir: &Path) -> Vec<Candidate> {
    let mut manifests: Vec<PathBuf> = WalkDir::new(manifest_dir)
        .follow_links(false)
        .into_iter()
        .filter_entry(|entry| entry.depth() == 0 || !is_reparse_point(entry.path()))
        .filter_map(|entry| match entry {
            Ok(entry) if entry.file_type().is_file() => Some(entry.into_path()),
            Ok(_) => None,
            Err(error) => {
                tracing::debug!(path = %manifest_dir.display(), %error, "ошибка обхода Ollama manifests");
                None
            }
        })
        .collect();
    manifests.sort();

    let mut result = Vec::new();
    for manifest_path in manifests {
        match read_ollama_manifest(root, manifest_dir, &manifest_path) {
            Ok(Some(candidate)) => result.push(candidate),
            Ok(None) => {}
            Err(error) => tracing::debug!(path = %manifest_path.display(), %error, "пропуск Ollama manifest"),
        }
    }
    result
}

#[derive(Deserialize)]
struct OllamaManifest {
    #[serde(default)]
    layers: Vec<OllamaLayer>,
}

#[derive(Deserialize)]
struct OllamaLayer {
    #[serde(rename = "mediaType", default)]
    media_type: String,
    #[serde(default)]
    digest: String,
}

fn read_ollama_manifest(
    root: &Path,
    manifest_dir: &Path,
    manifest_path: &Path,
) -> Result<Option<Candidate>> {
    let metadata = fs::metadata(manifest_path)
        .with_context(|| format!("не удалось прочитать metadata {}", manifest_path.display()))?;
    if metadata.len() > MAX_MANIFEST_BYTES {
        return Ok(None);
    }

    let bytes = fs::read(manifest_path)
        .with_context(|| format!("не удалось прочитать manifest {}", manifest_path.display()))?;
    let manifest: OllamaManifest = serde_json::from_slice(&bytes)
        .with_context(|| format!("некорректный JSON manifest {}", manifest_path.display()))?;

    let layer = match manifest
        .layers
        .into_iter()
        .find(|layer| layer.media_type == OLLAMA_MODEL_MEDIA_TYPE)
    {
        Some(layer) => layer,
        None => return Ok(None),
    };

    if layer.digest.is_empty() {
        return Ok(None);
    }
    let blob_name = layer.digest.replace(':', "-");
    let blob_component = Path::new(&blob_name);
    if blob_component.components().count() != 1
        || blob_component
            .components()
            .any(|component| !matches!(component, Component::Normal(_)))
    {
        return Ok(None);
    }

    let blob_path = root.join("blobs").join(blob_component);
    if is_reparse_point(&blob_path) {
        return Ok(None);
    }
    let blob_metadata = match fs::metadata(&blob_path) {
        Ok(metadata) if metadata.is_file() => metadata,
        _ => return Ok(None),
    };

    let relative = manifest_path
        .strip_prefix(manifest_dir)
        .unwrap_or(manifest_path);
    let components: Vec<String> = relative
        .components()
        .filter_map(|component| component.as_os_str().to_str().map(str::to_owned))
        .collect();
    let name = ollama_model_name(&components, manifest_path);
    let (modified, modified_ticks) = modified_info(&blob_metadata);

    Ok(Some(Candidate {
        quant: quant_from_name(&name),
        name,
        path: blob_path.clone(),
        size: blob_metadata.len(),
        modified,
        modified_ticks,
        source: ModelSource::Ollama,
        shards: vec![blob_path],
        expected_shards: 1,
        found_shards: 1,
    }))
}

fn ollama_model_name(components: &[String], manifest_path: &Path) -> String {
    if components.len() != 4 {
        return manifest_path
            .file_name()
            .and_then(OsStr::to_str)
            .unwrap_or("ollama-model")
            .to_owned();
    }

    if components[1].eq_ignore_ascii_case("library") {
        return format!("{}:{}", components[2], components[3]);
    }

    if components[0].eq_ignore_ascii_case("registry.ollama.ai")
        || components[0].eq_ignore_ascii_case("ollama.com")
    {
        return format!("{}/{}:{}", components[1], components[2], components[3]);
    }

    format!("{}/{}/{}:{}", components[0], components[1], components[2], components[3])
}

fn scan_gguf_tree(root: &Path, lm_studio_roots: &[PathBuf]) -> Vec<Candidate> {
    let mut files: Vec<PathBuf> = WalkDir::new(root)
        .follow_links(false)
        .into_iter()
        .filter_entry(|entry| entry.depth() == 0 || !is_reparse_point(entry.path()))
        .filter_map(|entry| match entry {
            Ok(entry)
                if entry.file_type().is_file()
                    && entry
                        .path()
                        .extension()
                        .and_then(OsStr::to_str)
                        .map(|extension| extension.eq_ignore_ascii_case("gguf"))
                    .unwrap_or(false)
                    && !entry
                        .file_name()
                        .to_string_lossy()
                        .to_ascii_lowercase()
                        .contains("mmproj") =>
            {
                Some(entry.into_path())
            }
            Ok(_) => None,
            Err(error) => {
                tracing::debug!(path = %root.display(), %error, "ошибка обхода каталога GGUF");
                None
            }
        })
        .collect();
    files.sort();

    let mut ordinary = Vec::new();
    let mut shard_groups: HashMap<ShardKey, BTreeMap<u32, PathBuf>> = HashMap::new();

    for path in files {
        let stem = match path.file_stem().and_then(OsStr::to_str) {
            Some(stem) => stem,
            None => continue,
        };
        if let Some(shard) = parse_shard_name(stem) {
            let parent = path.parent().unwrap_or(root);
            let key = ShardKey {
                parent: path_identity(parent),
                base: shard.base.to_lowercase(),
                total: shard.total,
            };
            shard_groups
                .entry(key)
                .or_default()
                .insert(shard.index, path);
        } else {
            ordinary.push(path);
        }
    }

    let mut candidates = Vec::new();
    for path in ordinary {
        match candidate_from_files(
            path.file_stem().and_then(OsStr::to_str).unwrap_or("model"),
            vec![path.clone()],
            1,
            source_for_path(&path, lm_studio_roots),
        ) {
            Ok(candidate) => candidates.push(candidate),
            Err(error) => tracing::debug!(%error, "не удалось добавить GGUF-файл"),
        }
    }

    for (key, indexed_paths) in shard_groups {
        // PowerShell-версия создаёт запись только по shard 00001.
        let first = match indexed_paths.get(&1) {
            Some(path) => path,
            None => continue,
        };
        let first_path = first.clone();
        let name = parse_shard_name(
            first_path.file_stem().and_then(OsStr::to_str).unwrap_or_default(),
        )
        .map(|shard| shard.base)
        .unwrap_or_else(|| key.base.clone());
        let source = source_for_path(&first_path, lm_studio_roots);
        let paths: Vec<PathBuf> = indexed_paths.into_values().collect();
        match candidate_from_files(&name, paths, key.total, source) {
            Ok(candidate) => candidates.push(candidate),
            Err(error) => tracing::debug!(%error, "не удалось объединить GGUF shards"),
        }
    }

    candidates
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct ShardKey {
    parent: String,
    base: String,
    total: u32,
}

struct ShardName {
    base: String,
    index: u32,
    total: u32,
}

/// Разбирает только строгий формат `name-00001-of-00005.gguf`.
fn parse_shard_name(stem: &str) -> Option<ShardName> {
    let delimiter_start = stem
        .as_bytes()
        .windows(4)
        .rposition(|window| window.eq_ignore_ascii_case(b"-of-"))?;
    let prefix = &stem[..delimiter_start];
    let total_text = &stem[delimiter_start + 4..];
    if total_text.len() != 5 || !total_text.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    let (base, index_text) = prefix.rsplit_once('-')?;
    if base.is_empty()
        || index_text.len() != 5
        || !index_text.bytes().all(|byte| byte.is_ascii_digit())
    {
        return None;
    }
    let index = index_text.parse::<u32>().ok()?;
    let total = total_text.parse::<u32>().ok()?;
    if index == 0 || total == 0 || index > total {
        return None;
    }
    Some(ShardName {
        base: base.to_owned(),
        index,
        total,
    })
}

fn candidate_from_files(
    name: &str,
    mut paths: Vec<PathBuf>,
    expected_shards: u32,
    source: ModelSource,
) -> Result<Candidate> {
    paths.sort_by(|left, right| shard_index_from_path(left).cmp(&shard_index_from_path(right)));
    let first = paths
        .first()
        .cloned()
        .ok_or_else(|| anyhow!("пустой список файлов модели"))?;

    // Для shards путь должен указывать именно на 00001, иначе эта запись
    // не соответствует контракту загрузчика llama.cpp.
    if expected_shards > 1 {
        let first_index = shard_index_from_path(&first);
        if first_index != Some(1) {
            return Err(anyhow!("первый shard отсутствует"));
        }
    }

    let mut size = 0_u64;
    let mut valid_paths = Vec::new();

    for path in paths {
        let metadata = fs::metadata(&path)
            .with_context(|| format!("не удалось получить размер {}", path.display()))?;
        if !metadata.is_file() {
            continue;
        }
        size = size
            .checked_add(metadata.len())
            .ok_or_else(|| anyhow!("переполнение размера модели {name}"))?;
        valid_paths.push(path);
    }

    let first_path = valid_paths
        .first()
        .cloned()
        .ok_or_else(|| anyhow!("нет доступных файлов модели {name}"))?;
    // PS использует LastWriteTimeUtc первого shard. Сохраняем тот же ключ,
    // чтобы Rust мог прочитать существующий llm-cache.json без миграции.
    let first_metadata = fs::metadata(&first_path)
        .with_context(|| format!("не удалось получить mtime {}", first_path.display()))?;
    let (modified, modified_ticks) = modified_info(&first_metadata);

    Ok(Candidate {
        name: name.to_owned(),
        path: first_path,
        size,
        modified,
        modified_ticks,
        quant: quant_from_name(name),
        source,
        expected_shards,
        found_shards: u32::try_from(valid_paths.len()).unwrap_or(u32::MAX),
        shards: valid_paths,
    })
}

fn shard_index_from_path(path: &Path) -> Option<u32> {
    let stem = path.file_stem()?.to_str()?;
    parse_shard_name(stem).map(|shard| shard.index)
}

fn modified_info(metadata: &fs::Metadata) -> (SystemTime, u128) {
    // PowerShell `LastWriteTimeUtc.Ticks` — 100 ns ticks since 0001-01-01.
    // Так старые ключи llm-cache.json остаются совместимыми.
    const DOTNET_UNIX_EPOCH_TICKS: u128 = 621_355_968_000_000_000;
    let modified = metadata.modified().unwrap_or(UNIX_EPOCH);
    let modified_ticks = modified
        .duration_since(UNIX_EPOCH)
        .map(|duration| DOTNET_UNIX_EPOCH_TICKS + duration.as_nanos() / 100)
        .unwrap_or(DOTNET_UNIX_EPOCH_TICKS);
    (modified, modified_ticks)
}

fn quant_from_name(name: &str) -> Option<String> {
    static QUANT_REGEX: OnceLock<Option<Regex>> = OnceLock::new();
    let regex = QUANT_REGEX.get_or_init(|| {
        // Rust regex не поддерживает look-around; группы 1 и 4 — границы,
        // группа 2 — сам токен квантования.
        Regex::new(r"(?i)(^|[^a-z0-9])(I?Q\d(_[a-z0-9]+)*|BF16|F16|F32|MXFP4)([^a-z0-9]|$)").ok()
    });
    regex
        .as_ref()?
        .captures_iter(name)
        .filter_map(|captures| captures.get(2))
        .last()
        .map(|matched| matched.as_str().to_ascii_uppercase())
}

fn path_identity(path: &Path) -> String {
    path.to_string_lossy().replace('/', "\\").to_lowercase()
}

fn canonical_or_original(path: &Path) -> PathBuf {
    path.canonicalize().unwrap_or_else(|_| path.to_path_buf())
}

fn path_is_within(path: &Path, root: &Path) -> bool {
    let path = path_identity(&canonical_or_original(path));
    let root = path_identity(&canonical_or_original(root));
    path == root || path.starts_with(&format!("{}\\", root.trim_end_matches('\\')))
}

fn source_for_path(path: &Path, lm_studio_roots: &[PathBuf]) -> ModelSource {
    if lm_studio_roots
        .iter()
        .any(|studio_root| path_is_within(path, studio_root))
    {
        ModelSource::LmStudio
    } else {
        ModelSource::Gguf
    }
}

fn is_reparse_point(path: &Path) -> bool {
    let metadata = match fs::symlink_metadata(path) {
        Ok(metadata) => metadata,
        Err(_) => return true,
    };
    if metadata.file_type().is_symlink() {
        return true;
    }

    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0000_0400;
        return metadata.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0;
    }

    #[cfg(not(windows))]
    {
        false
    }
}

fn apply_configured_order(models: &mut Vec<Model>, order: &[String]) {
    if order.is_empty() || models.len() < 2 {
        return;
    }

    let mut remaining = std::mem::take(models);
    let mut ordered = Vec::with_capacity(remaining.len());
    let mut selected_paths = HashSet::new();

    for requested_name in order {
        if let Some(index) = remaining
            .iter()
            .position(|model| model.name.eq_ignore_ascii_case(requested_name))
        {
            let model = remaining.remove(index);
            selected_paths.insert(path_identity(&model.path));
            ordered.push(model);
        }
    }

    for model in remaining {
        if selected_paths.insert(path_identity(&model.path)) {
            ordered.push(model);
        }
    }

    *models = ordered;
}

/// Фильтрует модели. Поддерживаемые специальные запросы:
/// `\\q4` — квантование, `\\qwen` — архитектура, `\\>10g` — размер.
pub fn filter_models<'a>(models: &'a [Model], query: &str) -> Vec<&'a Model> {
    let query = query.trim();
    if query.is_empty() {
        return models.iter().collect();
    }

    let lower = query.to_lowercase();
    if let Some(filter) = lower.strip_prefix("\\q") {
        let is_integer_quant = filter
            .chars()
            .next()
            .map(|character| character.is_ascii_digit())
            .unwrap_or(false);
        let is_iq_quant = filter
            .strip_prefix("iq")
            .and_then(|value| value.chars().next())
            .map(|character| character.is_ascii_digit())
            .unwrap_or(false);
        let is_named_quant = ["f16", "f32", "bf16", "mxfp4"]
            .iter()
            .any(|prefix| filter.starts_with(prefix));

        if is_integer_quant || is_iq_quant || is_named_quant {
            let quant_prefix = if is_integer_quant {
                format!("q{filter}")
            } else {
                filter.to_owned()
            };
            return models
                .iter()
                .filter(|model| {
                    model
                        .quant
                        .as_deref()
                        .map(|quant| quant.to_lowercase().starts_with(&quant_prefix))
                        .unwrap_or(false)
                })
                .collect();
        }

        // Это не квантовый фильтр (например, `\qwen`), а поиск по
        // имени/архитектуре. Не отбрасываем начальную `q`: иначе `\qwen`
        // ошибочно совпадал бы с любым словом, содержащим `wen`.
        let search_filter = format!("q{filter}");
        return models
            .iter()
            .filter(|model| {
                let name_matches = model.name.to_lowercase().contains(&search_filter);
                let architecture_matches = model
                    .meta
                    .as_ref()
                    .and_then(|meta| meta.arch.as_deref())
                    .map(|arch| arch.to_lowercase().contains(&search_filter))
                    .unwrap_or(false);
                name_matches || architecture_matches
            })
            .collect();
    }

    if let Some(architecture_filter) = lower.strip_prefix("\\>") {
        if let Some(limit) = parse_size_bytes(architecture_filter) {
            return models
                .iter()
                .filter(|model| (model.size as f64) > limit)
                .collect();
        }
    }

    if let Some(architecture_filter) = lower.strip_prefix("\\arch:") {
        return models
            .iter()
            .filter(|model| {
                model
                    .meta
                    .as_ref()
                    .and_then(|meta| meta.arch.as_deref())
                    .map(|arch| arch.to_lowercase().contains(architecture_filter))
                    .unwrap_or(false)
            })
            .collect();
    }

    models
        .iter()
        .filter(|model| {
            model.name.to_lowercase().contains(&lower)
                || model
                    .meta
                    .as_ref()
                    .and_then(|meta| meta.arch.as_deref())
                    .map(|arch| arch.to_lowercase().contains(&lower))
                    .unwrap_or(false)
        })
        .collect()
}

fn parse_size_bytes(value: &str) -> Option<f64> {
    let value = value.trim();
    let split_at = value
        .find(|character: char| !(character.is_ascii_digit() || character == '.' ))?;
    let (number_text, unit_text) = value.split_at(split_at);
    let number = number_text.parse::<f64>().ok()?;
    if !number.is_finite() || number < 0.0 {
        return None;
    }
    let multiplier = match unit_text.trim().to_ascii_lowercase().as_str() {
        "b" => 1.0,
        "k" | "kb" | "kib" => 1024.0,
        "m" | "mb" | "mib" => 1024.0_f64.powi(2),
        "g" | "gb" | "gib" => 1024.0_f64.powi(3),
        "t" | "tb" | "tib" => 1024.0_f64.powi(4),
        _ => return None,
    };
    Some(number * multiplier)
}

struct MetadataCache {
    path: Option<PathBuf>,
    entries: Mutex<BTreeMap<String, Option<Meta>>>,
}

impl MetadataCache {
    fn empty() -> Self {
        Self {
            path: None,
            entries: Mutex::new(BTreeMap::new()),
        }
    }

    fn load(path: PathBuf) -> Result<Self> {
        let entries = if path.is_file() {
            let bytes = fs::read(&path)
                .with_context(|| format!("не удалось прочитать кэш {}", path.display()))?;
            match serde_json::from_slice::<BTreeMap<String, Option<Meta>>>(&bytes) {
                Ok(entries) => entries,
                Err(error) => {
                    tracing::warn!(path = %path.display(), %error, "кэш GGUF повреждён; будет создан заново");
                    BTreeMap::new()
                }
            }
        } else {
            BTreeMap::new()
        };
        Ok(Self {
            path: Some(path),
            entries: Mutex::new(entries),
        })
    }

    fn get_or_read(&self, candidate: &Candidate) -> Result<Option<Meta>> {
        let key = metadata_cache_key(
            &candidate.path,
            candidate.size,
            candidate.modified_ticks,
        );
        {
            let entries = self
                .entries
                .lock()
                .map_err(|_| anyhow!("mutex кэша GGUF отравлен"))?;
            if let Some(meta) = entries.get(&key) {
                return Ok((*meta).clone());
            }
        }

        let meta = match gguf::read_meta(&candidate.path) {
            Ok(meta) => meta,
            Err(error) => {
                tracing::debug!(path = %candidate.path.display(), %error, "не удалось прочитать GGUF metadata");
                None
            }
        };

        let key_without_fingerprint = metadata_cache_key(&candidate.path, candidate.size, candidate.modified_ticks);
        let key_prefix = key_without_fingerprint
            .rsplit_once('|')
            .and_then(|(path_and_size, _)| path_and_size.rsplit_once('|'))
            .map(|(path, _)| format!("{path}|"))
            .unwrap_or_else(|| format!("{}|", candidate.path.to_string_lossy()));
        let mut entries = self
            .entries
            .lock()
            .map_err(|_| anyhow!("mutex кэша GGUF отравлен"))?;
        // Удаляем старые ключи этого пути, когда изменился размер или mtime.
        entries.retain(|old_key, _| !old_key.starts_with(&key_prefix) || old_key == &key);
        entries.insert(key, meta.clone());
        Ok(meta)
    }

    fn save_if_persistent(&self) -> Result<()> {
        let path = match self.path.as_ref() {
            Some(path) => path,
            None => return Ok(()),
        };
        let entries = self
            .entries
            .lock()
            .map_err(|_| anyhow!("mutex кэша GGUF отравлен"))?;
        let parent = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        fs::create_dir_all(parent)
            .with_context(|| format!("не удалось создать {}", parent.display()))?;

        let temp_path = append_suffix(path, ".tmp");
        let bytes = serde_json::to_vec_pretty(&*entries)
            .context("не удалось сериализовать кэш GGUF")?;
        let write_result = (|| -> Result<()> {
            let mut file = OpenOptions::new()
                .create(true)
                .truncate(true)
                .write(true)
                .open(&temp_path)
                .with_context(|| format!("не удалось создать {}", temp_path.display()))?;
            file.write_all(&bytes)
                .with_context(|| format!("не удалось записать {}", temp_path.display()))?;
            file.write_all(b"\n")?;
            file.sync_all()?;
            Ok(())
        })();

        if let Err(error) = write_result {
            let _ = fs::remove_file(&temp_path);
            return Err(error);
        }
        if let Err(error) = fs::rename(&temp_path, path) {
            let _ = fs::remove_file(&temp_path);
            return Err(error).with_context(|| {
                format!("не удалось заменить кэш {}", path.display())
            });
        }
        Ok(())
    }
}

/// Формат ключа полностью совместим с PS `path|size|LastWriteTimeUtc.Ticks`.
pub fn metadata_cache_key(path: &Path, size: u64, modified_ticks: u128) -> String {
    let absolute_path = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map(|current| current.join(path))
            .unwrap_or_else(|_| path.to_path_buf())
    };
    format!("{}|{}|{}", absolute_path.to_string_lossy(), size, modified_ticks)
}

fn append_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.as_os_str().to_os_string();
    name.push(suffix);
    PathBuf::from(name)
}

#[cfg(test)]
mod tests {
    use super::{
        detect_known_model_folders_at, filter_models, metadata_cache_key, modified_info,
        parse_shard_name, quant_from_name, DetectedFolderKind, ModelScanner, ModelSource,
    };
    use crate::config::Config;
    use std::fs;
    use std::io::Write;
    use std::path::{Path, PathBuf};
    use tempfile::TempDir;

    fn put_u32(output: &mut Vec<u8>, value: u32) {
        output.extend_from_slice(&value.to_le_bytes());
    }

    fn put_u64(output: &mut Vec<u8>, value: u64) {
        output.extend_from_slice(&value.to_le_bytes());
    }

    fn minimal_gguf() -> Vec<u8> {
        let mut bytes = Vec::new();
        put_u32(&mut bytes, 0x4655_4747);
        put_u32(&mut bytes, 3);
        put_u64(&mut bytes, 0); // tensor count
        put_u64(&mut bytes, 0); // metadata count
        bytes
    }

    fn write_gguf(path: &Path, extra_bytes: usize) -> anyhow::Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut file = fs::File::create(path)?;
        file.write_all(&minimal_gguf())?;
        file.write_all(&vec![0x5a; extra_bytes])?;
        Ok(())
    }

    fn scanner_with_cache(temp: &TempDir) -> anyhow::Result<ModelScanner> {
        ModelScanner::new(temp.path().join("llm-cache.json"))
    }

    #[test]
    fn scans_recursively_and_skips_mmproj() -> anyhow::Result<()> {
        let temp = TempDir::new()?;
        let root = temp.path().join("models");
        let model_path = root.join("publisher").join("Qwen2.5-7B-Instruct-Q4_K_M.gguf");
        let mmproj_path = root.join("publisher").join("mmproj-model-f16.gguf");
        write_gguf(&model_path, 10)?;
        write_gguf(&mmproj_path, 10)?;

        let mut config = Config::default();
        config.folders.push(root);
        let scanner = scanner_with_cache(&temp)?;
        let models = scanner.scan(&config)?;

        assert_eq!(models.len(), 1);
        assert_eq!(models[0].name, "Qwen2.5-7B-Instruct-Q4_K_M");
        assert_eq!(models[0].quant.as_deref(), Some("Q4_K_M"));
        assert_eq!(models[0].source, ModelSource::Gguf);
        assert!(models[0].meta.is_some());
        Ok(())
    }

    #[test]
    fn combines_shards_into_one_model_and_sums_sizes() -> anyhow::Result<()> {
        let temp = TempDir::new()?;
        let root = temp.path().join("models");
        let first = root.join("demo-00001-of-00002.gguf");
        let second = root.join("demo-00002-of-00002.gguf");
        write_gguf(&first, 100)?;
        write_gguf(&second, 200)?;

        let mut config = Config::default();
        config.folders.push(root);
        let scanner = scanner_with_cache(&temp)?;
        let models = scanner.scan(&config)?;

        assert_eq!(models.len(), 1);
        assert_eq!(models[0].name, "demo");
        assert_eq!(models[0].path, first);
        assert_eq!(models[0].shards.len(), 2);
        assert_eq!(models[0].expected_shards, 2);
        assert!(models[0].is_complete());
        assert_eq!(models[0].size, fs::metadata(&models[0].shards[0])?.len() + fs::metadata(&models[0].shards[1])?.len());
        Ok(())
    }

    #[test]
    fn ignores_non_first_shard_without_first_part() -> anyhow::Result<()> {
        let temp = TempDir::new()?;
        let root = temp.path().join("models");
        write_gguf(&root.join("demo-00002-of-00002.gguf"), 100)?;

        let mut config = Config::default();
        config.folders.push(root);
        let scanner = scanner_with_cache(&temp)?;
        let models = scanner.scan(&config)?;
        assert!(models.is_empty());
        Ok(())
    }

    #[test]
    fn parses_ollama_manifest_and_resolves_blob() -> anyhow::Result<()> {
        let temp = TempDir::new()?;
        let root = temp.path().join("ollama-models");
        let manifest_dir = root
            .join("manifests")
            .join("registry.ollama.ai")
            .join("library")
            .join("qwen2.5");
        let manifest_path = manifest_dir.join("7b");
        let blob_path = root.join("blobs").join("sha256-abc123");
        write_gguf(&blob_path, 10)?;
        // При наличии manifests*/blobs PowerShell не делает обычный GGUF-обход
        // этого корня, даже если рядом лежит независимый GGUF.
        write_gguf(&root.join("ordinary-model.gguf"), 10)?;
        fs::create_dir_all(&manifest_dir)?;
        fs::write(
            &manifest_path,
            br#"{"layers":[{"mediaType":"application/vnd.ollama.image.model","digest":"sha256:abc123"}]}"#,
        )?;

        let mut config = Config::default();
        config.folders.push(root);
        let scanner = scanner_with_cache(&temp)?;
        let models = scanner.scan(&config)?;

        assert_eq!(models.len(), 1);
        assert_eq!(models[0].name, "qwen2.5:7b");
        assert_eq!(models[0].path, blob_path);
        assert_eq!(models[0].source, ModelSource::Ollama);
        Ok(())
    }

    #[test]
    fn cache_key_changes_when_file_fingerprint_changes() {
        let path = PathBuf::from(r"C:\models\qwen.gguf");
        let original = metadata_cache_key(&path, 100, 1234);
        let changed_size = metadata_cache_key(&path, 101, 1234);
        let changed_time = metadata_cache_key(&path, 100, 1235);
        assert_ne!(original, changed_size);
        assert_ne!(original, changed_time);
    }


    #[test]
    fn loads_legacy_powershell_cache_with_pascal_case_meta() -> anyhow::Result<()> {
        let temp = TempDir::new()?;
        let root = temp.path().join("models");
        let model_path = root.join("legacy-model.gguf");
        write_gguf(&model_path, 12)?;

        let file_metadata = fs::metadata(&model_path)?;
        let (_, modified_ticks) = modified_info(&file_metadata);
        let key = metadata_cache_key(&model_path, file_metadata.len(), modified_ticks);
        let cache_path = temp.path().join("llm-cache.json");
        let mut legacy_cache = serde_json::Map::new();
        legacy_cache.insert(
            key,
            serde_json::json!({
                "Name": "Legacy Model",
                "Arch": "qwen2",
                "Params": "7B",
                "Quant": "Q4_K_M",
                "Layers": 32,
                "CtxMax": 32768,
                "Experts": 0,
                "ExpertsUsed": 0,
                "KvTok": 1024.0
            }),
        );
        fs::write(&cache_path, serde_json::to_vec(&legacy_cache)?)?;

        let mut config = Config::default();
        config.folders.push(root);
        let scanner = ModelScanner::new(cache_path)?;
        let models = scanner.scan(&config)?;

        assert_eq!(models.len(), 1);
        let meta = models[0].meta.as_ref();
        assert_eq!(meta.and_then(|value| value.name.as_deref()), Some("Legacy Model"));
        assert_eq!(meta.and_then(|value| value.arch.as_deref()), Some("qwen2"));
        assert_eq!(meta.map(|value| value.layers), Some(32));
        assert_eq!(meta.map(|value| value.ctx_max), Some(32768));
        Ok(())
    }

    #[test]
    fn detects_existing_ollama_and_lm_studio_folders() -> anyhow::Result<()> {
        let temp = TempDir::new()?;
        let home = temp.path().join("home");
        let ollama = home.join(".ollama").join("models");
        let lm_studio = home.join(".lmstudio").join("models");
        let legacy_lm_studio = home.join(".cache").join("lm-studio").join("models");
        let custom_lm_studio = home.join("custom-lmstudio-downloads");
        fs::create_dir_all(&ollama)?;
        fs::create_dir_all(&lm_studio)?;
        fs::create_dir_all(&legacy_lm_studio)?;
        fs::create_dir_all(&custom_lm_studio)?;
        fs::write(
            home.join(".lmstudio").join("settings.json"),
            serde_json::json!({"downloadsFolder": custom_lm_studio.to_string_lossy() }).to_string(),
        )?;

        let detected = detect_known_model_folders_at(Some(&home), None);
        assert!(detected.iter().any(|folder| folder.kind == DetectedFolderKind::Ollama));
        assert!(detected.iter().any(|folder| folder.kind == DetectedFolderKind::LmStudio));
        assert!(detected.iter().any(|folder| folder.path == custom_lm_studio));
        Ok(())
    }

    #[test]
    fn shard_and_quant_parsers_follow_filename_conventions() {
        let shard = parse_shard_name("model-name-00001-of-00008");
        assert!(shard.is_some());
        assert_eq!(shard.map(|value| (value.base, value.index, value.total)), Some(("model-name".to_owned(), 1, 8)));
        assert!(parse_shard_name("model-name-00001-OF-00008").is_some());
        assert!(parse_shard_name("model-1-of-8").is_none());
        assert_eq!(quant_from_name("Qwen2.5-7B-Q4_K_M"), Some("Q4_K_M".to_owned()));
        assert_eq!(quant_from_name("model-F16.gguf"), Some("F16".to_owned()));
    }

    #[test]
    fn preserves_configured_model_order() -> anyhow::Result<()> {
        let temp = TempDir::new()?;
        let root = temp.path().join("models");
        write_gguf(&root.join("a-model.gguf"), 1)?;
        write_gguf(&root.join("b-model.gguf"), 1)?;

        let mut config = Config::default();
        config.folders.push(root);
        config.order = vec!["b-model".to_owned()];
        let scanner = scanner_with_cache(&temp)?;
        let models = scanner.scan(&config)?;

        assert_eq!(models.first().map(|model| model.name.as_str()), Some("b-model"));
        Ok(())
    }

    #[test]
    fn supports_special_search_filters() -> anyhow::Result<()> {
        let temp = TempDir::new()?;
        let root = temp.path().join("models");
        write_gguf(&root.join("qwen-Q4_K_M.gguf"), 10)?;
        write_gguf(&root.join("new-model.gguf"), 10)?;

        let mut config = Config::default();
        config.folders.push(root);
        let scanner = scanner_with_cache(&temp)?;
        let models = scanner.scan(&config)?;
        assert_eq!(filter_models(&models, "\\q4").len(), 1);
        assert_eq!(filter_models(&models, "\\qwen").len(), 1);
        assert_eq!(filter_models(&models, "\\>1g").len(), 0);
        assert_eq!(filter_models(&models, "\\>1b").len(), 2);
        Ok(())
    }
}
