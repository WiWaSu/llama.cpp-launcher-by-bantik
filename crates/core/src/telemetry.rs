use std::{path::PathBuf, process::Stdio, time::Duration};
use anyhow::{Context, Result};
use tokio::{io::{AsyncBufReadExt, BufReader}, process::Command, time::timeout};

#[derive(Clone, Debug, Default)]
pub struct Telemetry { pub gpu_name: Option<String>, pub gpu_util: Option<u32>, pub vram_used_mib: Option<u64>, pub vram_total_mib: Option<u64>, pub temperature_c: Option<u32> }

pub async fn nvidia_smi(executable: Option<PathBuf>) -> Result<Telemetry> {
    let exe = executable.unwrap_or_else(|| PathBuf::from("nvidia-smi.exe"));
    let mut cmd = Command::new(exe);
    #[cfg(windows)] cmd.creation_flags(0x0800_0000);
    let mut child = cmd.args(["--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu", "--format=csv,noheader,nounits"]).stdout(Stdio::piped()).stderr(Stdio::null()).spawn().context("не удалось запустить nvidia-smi")?;
    let stdout = child.stdout.take().context("нет stdout у nvidia-smi")?;
    let mut lines = BufReader::new(stdout).lines();
    let line = timeout(Duration::from_secs(2), lines.next_line()).await.context("таймаут nvidia-smi")??.unwrap_or_default();
    let _ = timeout(Duration::from_millis(300), child.wait()).await;
    let fields: Vec<&str> = line.split(',').map(str::trim).collect();
    if fields.len() < 5 { anyhow::bail!("неожиданный формат nvidia-smi: {line}"); }
    Ok(Telemetry { gpu_name: Some(fields[0].to_owned()), gpu_util: fields[1].parse().ok(), vram_used_mib: fields[2].parse().ok(), vram_total_mib: fields[3].parse().ok(), temperature_c: fields[4].parse().ok() })
}
