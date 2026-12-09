use std::{path::Path, time::Duration};
use anyhow::{Context, Result};
use futures_util::StreamExt;
use tokio::{io::AsyncWriteExt, time::timeout};

pub async fn download_to(url: &str, destination: &Path) -> Result<u64> {
    let client = reqwest::Client::builder().connect_timeout(Duration::from_secs(15)).timeout(Duration::from_secs(3600)).build()?;
    let response = client.get(url).send().await.context("download request failed")?.error_for_status()?;
    if let Some(parent) = destination.parent() { tokio::fs::create_dir_all(parent).await?; }
    let temp = destination.with_extension("download.tmp");
    let mut file = tokio::fs::File::create(&temp).await?; let mut stream = response.bytes_stream(); let mut total = 0u64;
    while let Some(chunk) = stream.next().await { let bytes = chunk?; timeout(Duration::from_secs(30), file.write_all(&bytes)).await.context("download write timeout")??; total += bytes.len() as u64; }
    file.flush().await?; drop(file); tokio::fs::rename(temp, destination).await?; Ok(total)
}
