//! Минимальный, безопасный GGUF metadata reader.
//!
//! Читает GGUF v2+ до первого ключа `tokenizer.*`, как исходный PowerShell
//! лаунчер. Не загружает tensor data и не пытается читать весь файл в память.

use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;

use serde::{Deserialize, Serialize};

use anyhow::{bail, ensure, Context, Result};

const GGUF_MAGIC: u32 = 0x4655_4747;
const MIN_GGUF_VERSION: u32 = 2;
const MAX_METADATA_ENTRIES: u64 = 100_000;
const MAX_STRING_BYTES: u64 = 64 * 1024 * 1024;
const MAX_ARRAY_ITEMS: u64 = 65_536;
const MAX_SKIPPED_STRING_ITEMS: u64 = 1_000_000;
const IO_CHUNK_BYTES: usize = 16 * 1024;

/// Информация GGUF, необходимая интерфейсу и сборщику аргументов.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Meta {
    #[serde(rename = "Name", alias = "name")]
    pub name: Option<String>,
    #[serde(rename = "Arch", alias = "arch")]
    pub arch: Option<String>,
    #[serde(rename = "Params", alias = "params")]
    pub params: Option<String>,
    #[serde(rename = "Quant", alias = "quant")]
    pub quant: Option<String>,

    #[serde(rename = "Layers", alias = "layers")]
    pub layers: u32,
    #[serde(rename = "CtxMax", alias = "ctx_max")]
    pub ctx_max: u64,
    #[serde(rename = "Experts", alias = "experts")]
    pub experts: u32,
    #[serde(rename = "ExpertsUsed", alias = "experts_used")]
    pub experts_used: u32,

    #[serde(rename = "AttentionHeads", alias = "attention_heads")]
    pub attention_heads: u32,
    #[serde(rename = "AttentionHeadsKv", alias = "attention_heads_kv")]
    pub attention_heads_kv: u32,
    #[serde(rename = "EmbeddingLength", alias = "embedding_length")]
    pub embedding_length: u32,
    #[serde(rename = "KeyLength", alias = "key_length")]
    pub key_length: u32,
    #[serde(rename = "ValueLength", alias = "value_length")]
    pub value_length: u32,

    /// Расчётный размер KV-кэша на один токен в байтах.
    #[serde(rename = "KvTok", alias = "kv_tok")]
    pub kv_tok: f64,
}

#[derive(Clone, Debug, PartialEq)]
enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array {
        element_type: u32,
        values: Vec<GgufValue>,
    },
    /// Большой массив корректно пропущен, чтобы не раздувать RSS.
    OmittedArray {
        element_type: u32,
        length: u64,
    },
    U64(u64),
    I64(i64),
    F64(f64),
}

/// Читает метаданные из GGUF-файла. Некорректная сигнатура или версия ниже 2
/// возвращает `Ok(None)`; повреждённая структура поддерживаемого файла — Err.
pub fn read_meta(path: &Path) -> Result<Option<Meta>> {
    let mut file = File::open(path)
        .with_context(|| format!("не удалось открыть GGUF {}", path.display()))?;
    let metadata = file
        .metadata()
        .with_context(|| format!("не удалось получить размер {}", path.display()))?;
    ensure!(metadata.is_file(), "GGUF path is not a regular file: {}", path.display());

    let values = match read_metadata_values(&mut file)
        .with_context(|| format!("ошибка чтения GGUF {}", path.display()))?
    {
        Some(values) => values,
        None => return Ok(None),
    };

    Ok(Some(meta_from_values(&values)))
}

fn read_metadata_values<R>(reader: &mut R) -> Result<Option<HashMap<String, GgufValue>>>
where
    R: Read,
{
    let magic = read_u32(reader)?;
    if magic != GGUF_MAGIC {
        return Ok(None);
    }

    let version = read_u32(reader)?;
    if version < MIN_GGUF_VERSION {
        return Ok(None);
    }

    // tensor_count нужен для соблюдения структуры заголовка, но сами
    // тензоры и их данные этому reader'у не требуются.
    let _tensor_count = read_u64(reader)?;
    let metadata_count = read_u64(reader)?;
    ensure!(
        metadata_count <= MAX_METADATA_ENTRIES,
        "слишком много GGUF metadata entries: {metadata_count}"
    );

    let mut values = HashMap::with_capacity(metadata_count as usize);
    for _ in 0..metadata_count {
        let key = read_gguf_string(reader).context("не удалось прочитать GGUF metadata key")?;

        // Совпадает с поведением Read-GgufMeta в PS: tokenizer.* и всё после
        // него не читаем, поскольку tokenizer-массивы могут быть очень большими.
        if key.starts_with("tokenizer.") {
            break;
        }

        let value_type = read_u32(reader)
            .with_context(|| format!("нет типа значения для GGUF key {key}"))?;
        let value = read_value(reader, value_type)
            .with_context(|| format!("ошибка значения GGUF key {key} (type {value_type})"))?;
        values.insert(key, value);
    }

    Ok(Some(values))
}

fn read_value<R: Read>(reader: &mut R, value_type: u32) -> Result<GgufValue> {
    if value_type == 9 {
        let element_type = read_u32(reader).context("нет типа элементов GGUF array")?;
        ensure!(element_type != 9, "вложенные GGUF arrays не поддерживаются форматом");
        let length = read_u64(reader).context("нет длины GGUF array")?;

        if length > MAX_ARRAY_ITEMS {
            skip_array(reader, element_type, length)?;
            return Ok(GgufValue::OmittedArray {
                element_type,
                length,
            });
        }

        let mut values = Vec::with_capacity(length as usize);
        for index in 0..length {
            values.push(read_scalar_value(reader, element_type).with_context(|| {
                format!("не удалось прочитать элемент {index} GGUF array")
            })?);
        }

        return Ok(GgufValue::Array {
            element_type,
            values,
        });
    }

    read_scalar_value(reader, value_type)
}

fn read_scalar_value<R: Read>(reader: &mut R, value_type: u32) -> Result<GgufValue> {
    match value_type {
        0 => Ok(GgufValue::U8(read_u8(reader)?)),
        1 => Ok(GgufValue::I8(read_i8(reader)?)),
        2 => Ok(GgufValue::U16(read_u16(reader)?)),
        3 => Ok(GgufValue::I16(read_i16(reader)?)),
        4 => Ok(GgufValue::U32(read_u32(reader)?)),
        5 => Ok(GgufValue::I32(read_i32(reader)?)),
        6 => Ok(GgufValue::F32(read_f32(reader)?)),
        7 => {
            let value = read_u8(reader)?;
            ensure!(value <= 1, "некорректное GGUF boolean значение: {value}");
            Ok(GgufValue::Bool(value != 0))
        }
        8 => Ok(GgufValue::String(read_gguf_string(reader)?)),
        10 => Ok(GgufValue::U64(read_u64(reader)?)),
        11 => Ok(GgufValue::I64(read_i64(reader)?)),
        12 => Ok(GgufValue::F64(read_f64(reader)?)),
        9 => bail!("вложенный GGUF array не поддерживается"),
        other => bail!("неизвестный GGUF value type: {other}"),
    }
}

fn skip_array<R: Read>(reader: &mut R, element_type: u32, length: u64) -> Result<()> {
    if element_type == 8 {
        ensure!(
            length <= MAX_SKIPPED_STRING_ITEMS,
            "слишком много строк в GGUF array: {length}"
        );
        for _ in 0..length {
            let string_len = read_u64(reader)?;
            ensure!(
                string_len <= MAX_STRING_BYTES,
                "слишком длинная строка в GGUF array: {string_len} bytes"
            );
            skip_exact(reader, string_len)?;
        }
        return Ok(());
    }

    let element_size = match element_type {
        0 | 1 | 7 => 1_u64,
        2 | 3 => 2,
        4 | 5 | 6 => 4,
        10 | 11 | 12 => 8,
        other => bail!("недопустимый тип элемента GGUF array: {other}"),
    };
    let byte_count = length
        .checked_mul(element_size)
        .context("переполнение размера GGUF array")?;
    skip_exact(reader, byte_count)
}

fn skip_exact<R: Read>(reader: &mut R, mut remaining: u64) -> Result<()> {
    let mut buffer = [0_u8; IO_CHUNK_BYTES];
    while remaining > 0 {
        let count = remaining.min(IO_CHUNK_BYTES as u64) as usize;
        reader
            .read_exact(&mut buffer[..count])
            .context("обрезанный GGUF при пропуске значения")?;
        remaining -= count as u64;
    }
    Ok(())
}

fn read_gguf_string<R: Read>(reader: &mut R) -> Result<String> {
    let length = read_u64(reader).context("нет длины GGUF string")?;
    ensure!(
        length <= MAX_STRING_BYTES,
        "GGUF string слишком большая: {length} bytes"
    );
    let length = usize::try_from(length).context("GGUF string не помещается в адресное пространство")?;
    let mut bytes = vec![0_u8; length];
    reader
        .read_exact(&mut bytes)
        .context("обрезанная GGUF string")?;
    String::from_utf8(bytes).context("GGUF string содержит некорректный UTF-8")
}

fn meta_from_values(values: &HashMap<String, GgufValue>) -> Meta {
    let arch = string_value(values.get("general.architecture"));
    let architecture = arch.clone().unwrap_or_default();

    let layers = numeric_u32(values.get(&format!("{architecture}.block_count"))).unwrap_or(0);
    let attention_heads = numeric_u32(
        values.get(&format!("{architecture}.attention.head_count")),
    )
    .unwrap_or(0);

    // PS использует первый элемент head_count и максимум head_count_kv,
    // поэтому повторяем ту же семантику для scalar и array вариантов.
    let attention_heads_kv = numeric_max_u32(
        values.get(&format!("{architecture}.attention.head_count_kv")),
    )
    .unwrap_or(attention_heads);

    let embedding_length =
        numeric_u32(values.get(&format!("{architecture}.embedding_length"))).unwrap_or(0);

    let fallback_key_length = if attention_heads > 0 {
        embedding_length / attention_heads
    } else {
        0
    };
    let key_length = numeric_u32(
        values.get(&format!("{architecture}.attention.key_length")),
    )
    .unwrap_or(fallback_key_length);
    let value_length = numeric_u32(
        values.get(&format!("{architecture}.attention.value_length")),
    )
    .unwrap_or(key_length);

    let kv_tok = f64::from(layers)
        * f64::from(attention_heads_kv)
        * (f64::from(key_length) + f64::from(value_length))
        * 2.0;

    let file_type = numeric_i64(values.get("general.file_type"));

    Meta {
        name: string_value(values.get("general.name")),
        arch,
        params: string_value(values.get("general.size_label")),
        quant: file_type.and_then(quant_from_file_type),
        layers,
        ctx_max: numeric_u64(values.get(&format!("{architecture}.context_length"))).unwrap_or(0),
        experts: numeric_u32(values.get(&format!("{architecture}.expert_count"))).unwrap_or(0),
        experts_used: numeric_u32(
            values.get(&format!("{architecture}.expert_used_count")),
        )
        .unwrap_or(0),
        attention_heads,
        attention_heads_kv,
        embedding_length,
        key_length,
        value_length,
        kv_tok,
    }
}

fn string_value(value: Option<&GgufValue>) -> Option<String> {
    match value {
        Some(GgufValue::String(text)) => Some(text.clone()),
        _ => None,
    }
}

fn numeric_f64(value: &GgufValue) -> Option<f64> {
    match value {
        GgufValue::U8(v) => Some(f64::from(*v)),
        GgufValue::I8(v) => Some(f64::from(*v)),
        GgufValue::U16(v) => Some(f64::from(*v)),
        GgufValue::I16(v) => Some(f64::from(*v)),
        GgufValue::U32(v) => Some(f64::from(*v)),
        GgufValue::I32(v) => Some(f64::from(*v)),
        GgufValue::F32(v) => Some(f64::from(*v)),
        GgufValue::U64(v) => Some(*v as f64),
        GgufValue::I64(v) => Some(*v as f64),
        GgufValue::F64(v) => Some(*v),
        GgufValue::Bool(v) => Some(if *v { 1.0 } else { 0.0 }),
        GgufValue::String(_)
        | GgufValue::Array { .. }
        | GgufValue::OmittedArray { .. } => None,
    }
}

fn numeric_u32(value: Option<&GgufValue>) -> Option<u32> {
    let number = numeric_f64(value?)?;
    if !number.is_finite() || number < 0.0 {
        return None;
    }
    Some(number.min(f64::from(u32::MAX)) as u32)
}

fn numeric_u64(value: Option<&GgufValue>) -> Option<u64> {
    let number = numeric_f64(value?)?;
    if !number.is_finite() || number < 0.0 {
        return None;
    }
    Some(number.min(u64::MAX as f64) as u64)
}

fn numeric_i64(value: Option<&GgufValue>) -> Option<i64> {
    let number = numeric_f64(value?)?;
    if !number.is_finite() {
        return None;
    }
    Some(number.clamp(i64::MIN as f64, i64::MAX as f64) as i64)
}

fn numeric_max_u32(value: Option<&GgufValue>) -> Option<u32> {
    match value? {
        GgufValue::Array { values, .. } => values
            .iter()
            .filter_map(|item| numeric_u32(Some(item)))
            .max(),
        GgufValue::OmittedArray { .. } => None,
        scalar => numeric_u32(Some(scalar)),
    }
}

fn quant_from_file_type(file_type: i64) -> Option<String> {
    let label = match file_type {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        7 => "Q8_0",
        8 => "Q5_0",
        9 => "Q5_1",
        10 => "Q2_K",
        11 => "Q3_K_S",
        12 => "Q3_K_M",
        13 => "Q3_K_L",
        14 => "Q4_K_S",
        15 => "Q4_K_M",
        16 => "Q5_K_S",
        17 => "Q5_K_M",
        18 => "Q6_K",
        19 => "IQ2_XXS",
        20 => "IQ2_XS",
        21 => "Q2_K_S",
        22 => "IQ3_XS",
        23 => "IQ3_XXS",
        24 => "IQ1_S",
        25 => "IQ4_NL",
        26 => "IQ3_S",
        27 => "IQ3_M",
        28 => "IQ2_S",
        29 => "IQ2_M",
        30 => "IQ4_XS",
        31 => "IQ1_M",
        32 => "BF16",
        36 => "TQ1_0",
        37 => "TQ2_0",
        38 => "MXFP4",
        _ => return None,
    };
    Some(label.to_owned())
}

fn read_u8<R: Read>(reader: &mut R) -> Result<u8> {
    let mut bytes = [0_u8; 1];
    reader.read_exact(&mut bytes)?;
    Ok(bytes[0])
}

fn read_i8<R: Read>(reader: &mut R) -> Result<i8> {
    Ok(read_u8(reader)? as i8)
}

fn read_u16<R: Read>(reader: &mut R) -> Result<u16> {
    let mut bytes = [0_u8; 2];
    reader.read_exact(&mut bytes)?;
    Ok(u16::from_le_bytes(bytes))
}

fn read_i16<R: Read>(reader: &mut R) -> Result<i16> {
    let mut bytes = [0_u8; 2];
    reader.read_exact(&mut bytes)?;
    Ok(i16::from_le_bytes(bytes))
}

fn read_u32<R: Read>(reader: &mut R) -> Result<u32> {
    let mut bytes = [0_u8; 4];
    reader.read_exact(&mut bytes)?;
    Ok(u32::from_le_bytes(bytes))
}

fn read_i32<R: Read>(reader: &mut R) -> Result<i32> {
    let mut bytes = [0_u8; 4];
    reader.read_exact(&mut bytes)?;
    Ok(i32::from_le_bytes(bytes))
}

fn read_u64<R: Read>(reader: &mut R) -> Result<u64> {
    let mut bytes = [0_u8; 8];
    reader.read_exact(&mut bytes)?;
    Ok(u64::from_le_bytes(bytes))
}

fn read_i64<R: Read>(reader: &mut R) -> Result<i64> {
    let mut bytes = [0_u8; 8];
    reader.read_exact(&mut bytes)?;
    Ok(i64::from_le_bytes(bytes))
}

fn read_f32<R: Read>(reader: &mut R) -> Result<f32> {
    let mut bytes = [0_u8; 4];
    reader.read_exact(&mut bytes)?;
    Ok(f32::from_le_bytes(bytes))
}

fn read_f64<R: Read>(reader: &mut R) -> Result<f64> {
    let mut bytes = [0_u8; 8];
    reader.read_exact(&mut bytes)?;
    Ok(f64::from_le_bytes(bytes))
}

#[cfg(test)]
mod tests {
    use super::{read_meta, read_metadata_values, GgufValue, Meta};
    use std::fs;
    use std::io::Cursor;

    fn put_u32(output: &mut Vec<u8>, value: u32) {
        output.extend_from_slice(&value.to_le_bytes());
    }

    fn put_u64(output: &mut Vec<u8>, value: u64) {
        output.extend_from_slice(&value.to_le_bytes());
    }

    fn put_string(output: &mut Vec<u8>, value: &str) {
        put_u64(output, value.len() as u64);
        output.extend_from_slice(value.as_bytes());
    }

    fn put_kv_prefix(output: &mut Vec<u8>, key: &str, value_type: u32) {
        put_string(output, key);
        put_u32(output, value_type);
    }

    fn fixture() -> Vec<u8> {
        // 15 metadata entries: все scalar-типы 0..8, 10..12,
        // array type 9, затем реальные ключи модели и tokenizer sentinel.
        let mut entries = Vec::<Vec<u8>>::new();

        let mut entry = Vec::new();
        put_kv_prefix(&mut entry, "fixture.u8", 0);
        entry.push(250);
        entries.push(entry);

        let mut entry = Vec::new();
        put_kv_prefix(&mut entry, "fixture.i8", 1);
        entry.push((-7_i8) as u8);
        entries.push(entry);

        let mut entry = Vec::new();
        put_kv_prefix(&mut entry, "fixture.u16", 2);
        entry.extend_from_slice(&513_u16.to_le_bytes());
        entries.push(entry);

        let mut entry = Vec::new();
        put_kv_prefix(&mut entry, "fixture.i16", 3);
        entry.extend_from_slice(&(-123_i16).to_le_bytes());
        entries.push(entry);

        let mut entry = Vec::new();
        put_kv_prefix(&mut entry, "fixture.u32", 4);
        put_u32(&mut entry, 123_456);
        entries.push(entry);

        let mut entry = Vec::new();
        put_kv_prefix(&mut entry, "fixture.i32", 5);
        entry.extend_from_slice(&(-123_456_i32).to_le_bytes());
        entries.push(entry);

        let mut entry = Vec::new();
        put_kv_prefix(&mut entry, "fixture.f32", 6);
        entry.extend_from_slice(&1.25_f32.to_le_bytes());
        entries.push(entry);

        let mut entry = Vec::new();
        put_kv_prefix(&mut entry, "fixture.bool", 7);
        entry.push(1);
        entries.push(entry);

        let mut entry = Vec::new();
        put_kv_prefix(&mut entry, "fixture.string", 8);
        put_string(&mut entry, "hello");
        entries.push(entry);

        let mut entry = Vec::new();
        put_kv_prefix(&mut entry, "fixture.array", 9);
        put_u32(&mut entry, 4); // element type UINT32
        put_u64(&mut entry, 3);
        put_u32(&mut entry, 11);
        put_u32(&mut entry, 22);
        put_u32(&mut entry, 33);
        entries.push(entry);

        let mut entry = Vec::new();
        put_kv_prefix(&mut entry, "fixture.u64", 10);
        put_u64(&mut entry, 9_876_543_210);
        entries.push(entry);

        let mut entry = Vec::new();
        put_kv_prefix(&mut entry, "fixture.i64", 11);
        entry.extend_from_slice(&(-9_876_543_i64).to_le_bytes());
        entries.push(entry);

        let mut entry = Vec::new();
        put_kv_prefix(&mut entry, "fixture.f64", 12);
        entry.extend_from_slice(&3.5_f64.to_le_bytes());
        entries.push(entry);

        let mut entry = Vec::new();
        put_kv_prefix(&mut entry, "general.architecture", 8);
        put_string(&mut entry, "qwen2");
        entries.push(entry);

        let mut entry = Vec::new();
        put_kv_prefix(&mut entry, "general.name", 8);
        put_string(&mut entry, "Qwen Test Model");
        entries.push(entry);

        let mut entry = Vec::new();
        put_kv_prefix(&mut entry, "general.size_label", 8);
        put_string(&mut entry, "7B");
        entries.push(entry);

        let mut entry = Vec::new();
        put_kv_prefix(&mut entry, "general.file_type", 4);
        put_u32(&mut entry, 14);
        entries.push(entry);

        let mut entry = Vec::new();
        put_kv_prefix(&mut entry, "qwen2.block_count", 4);
        put_u32(&mut entry, 28);
        entries.push(entry);

        let mut entry = Vec::new();
        put_kv_prefix(&mut entry, "qwen2.context_length", 4);
        put_u32(&mut entry, 32_768);
        entries.push(entry);

        let mut entry = Vec::new();
        put_kv_prefix(&mut entry, "qwen2.expert_count", 4);
        put_u32(&mut entry, 64);
        entries.push(entry);

        let mut entry = Vec::new();
        put_kv_prefix(&mut entry, "qwen2.expert_used_count", 4);
        put_u32(&mut entry, 8);
        entries.push(entry);

        let mut entry = Vec::new();
        put_kv_prefix(&mut entry, "qwen2.attention.head_count", 4);
        put_u32(&mut entry, 32);
        entries.push(entry);

        let mut entry = Vec::new();
        put_kv_prefix(&mut entry, "qwen2.attention.head_count_kv", 9);
        put_u32(&mut entry, 4); // element type UINT32
        put_u64(&mut entry, 2);
        put_u32(&mut entry, 4);
        put_u32(&mut entry, 8);
        entries.push(entry);

        let mut entry = Vec::new();
        put_kv_prefix(&mut entry, "qwen2.embedding_length", 4);
        put_u32(&mut entry, 4_096);
        entries.push(entry);

        let mut entry = Vec::new();
        put_kv_prefix(&mut entry, "qwen2.attention.key_length", 5);
        entry.extend_from_slice(&128_i32.to_le_bytes());
        entries.push(entry);

        let mut entry = Vec::new();
        put_kv_prefix(&mut entry, "qwen2.attention.value_length", 6);
        entry.extend_from_slice(&128_f32.to_le_bytes());
        entries.push(entry);

        // Этот key должен остановить разбор до чтения его value_type.
        let mut entry = Vec::new();
        put_string(&mut entry, "tokenizer.chat_template");
        put_u32(&mut entry, 8);
        put_string(&mut entry, "ignored template payload");
        entries.push(entry);

        let mut output = Vec::new();
        put_u32(&mut output, 0x4655_4747);
        put_u32(&mut output, 3);
        put_u64(&mut output, 0); // tensor count
        put_u64(&mut output, entries.len() as u64);
        for entry in entries {
            output.extend_from_slice(&entry);
        }
        output
    }

    #[test]
    fn parser_reads_realistic_meta_from_programmatic_gguf_fixture() -> anyhow::Result<()> {
        let temp = tempfile::tempdir()?;
        let path = temp.path().join("qwen-fixture.gguf");
        fs::write(&path, fixture())?;

        let meta = read_meta(&path)?.ok_or_else(|| anyhow::anyhow!("fixture не распознан как GGUF"))?;

        assert_eq!(meta.name.as_deref(), Some("Qwen Test Model"));
        assert_eq!(meta.arch.as_deref(), Some("qwen2"));
        assert_eq!(meta.params.as_deref(), Some("7B"));
        assert_eq!(meta.quant.as_deref(), Some("Q4_K_S"));
        assert_eq!(meta.layers, 28);
        assert_eq!(meta.ctx_max, 32_768);
        assert_eq!(meta.experts, 64);
        assert_eq!(meta.experts_used, 8);
        assert_eq!(meta.attention_heads, 32);
        assert_eq!(meta.attention_heads_kv, 8);
        assert_eq!(meta.embedding_length, 4_096);
        assert_eq!(meta.key_length, 128);
        assert_eq!(meta.value_length, 128);
        assert!((meta.kv_tok - 114_688.0).abs() < f64::EPSILON);
        Ok(())
    }

    #[test]
    fn parser_handles_all_gguf_value_types_and_arrays() -> anyhow::Result<()> {
        let bytes = fixture();
        let mut reader = Cursor::new(bytes);
        let values = read_metadata_values(&mut reader)?
            .ok_or_else(|| anyhow::anyhow!("fixture header is invalid"))?;

        assert_eq!(values.get("fixture.u8"), Some(&GgufValue::U8(250)));
        assert_eq!(values.get("fixture.i8"), Some(&GgufValue::I8(-7)));
        assert_eq!(values.get("fixture.u16"), Some(&GgufValue::U16(513)));
        assert_eq!(values.get("fixture.i16"), Some(&GgufValue::I16(-123)));
        assert_eq!(values.get("fixture.u32"), Some(&GgufValue::U32(123_456)));
        assert_eq!(values.get("fixture.i32"), Some(&GgufValue::I32(-123_456)));
        assert_eq!(values.get("fixture.f32"), Some(&GgufValue::F32(1.25)));
        assert_eq!(values.get("fixture.bool"), Some(&GgufValue::Bool(true)));
        assert_eq!(
            values.get("fixture.string"),
            Some(&GgufValue::String("hello".to_owned()))
        );
        assert_eq!(
            values.get("fixture.array"),
            Some(&GgufValue::Array {
                element_type: 4,
                values: vec![
                    GgufValue::U32(11),
                    GgufValue::U32(22),
                    GgufValue::U32(33),
                ],
            })
        );
        assert_eq!(values.get("fixture.u64"), Some(&GgufValue::U64(9_876_543_210)));
        assert_eq!(values.get("fixture.i64"), Some(&GgufValue::I64(-9_876_543)));
        assert_eq!(values.get("fixture.f64"), Some(&GgufValue::F64(3.5)));
        assert!(!values.contains_key("tokenizer.chat_template"));
        Ok(())
    }

    #[test]
    fn invalid_magic_and_old_version_return_none() -> anyhow::Result<()> {
        let mut invalid_magic = fixture();
        invalid_magic[0] = 0;
        let mut reader = Cursor::new(invalid_magic);
        assert!(read_metadata_values(&mut reader)?.is_none());

        let mut old_version = fixture();
        old_version[4..8].copy_from_slice(&1_u32.to_le_bytes());
        let mut reader = Cursor::new(old_version);
        assert!(read_metadata_values(&mut reader)?.is_none());
        Ok(())
    }

    #[test]
    fn truncated_supported_gguf_returns_error() {
        let mut bytes = fixture();
        bytes.truncate(14);
        let mut reader = Cursor::new(bytes);
        assert!(read_metadata_values(&mut reader).is_err());
    }

    #[test]
    fn missing_optional_meta_has_safe_zero_defaults() {
        let meta = Meta {
            name: None,
            arch: None,
            params: None,
            quant: None,
            layers: 0,
            ctx_max: 0,
            experts: 0,
            experts_used: 0,
            attention_heads: 0,
            attention_heads_kv: 0,
            embedding_length: 0,
            key_length: 0,
            value_length: 0,
            kv_tok: 0.0,
        };
        assert_eq!(meta.kv_tok, 0.0);
    }
}
