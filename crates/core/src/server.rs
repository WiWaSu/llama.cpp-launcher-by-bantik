//! Управление llama-server. Процесс и HTTP health-check не блокируют интерфейс.
use std::{path::{Path, PathBuf}, process::Stdio, time::Duration};
use anyhow::{Context, Result};
use reqwest::Client;
use tokio::{process::{Child, Command}, time::{sleep, timeout, Instant}};
use crate::{args, config::Config, models::Model};

pub struct ServerHandle { child: Child, pub base_url: String, pub log_path: PathBuf, pub model_name: String, pub args: Vec<String>, started: Instant }

impl ServerHandle {
    pub async fn start(executable: PathBuf, config: &Config, model: &Model, log_path: PathBuf, templates_dir: &Path) -> Result<Self> {
        let listener = std::net::TcpListener::bind(("127.0.0.1", config.port)).with_context(|| format!("port {} is busy", config.port))?;
        drop(listener);
        if let Some(parent) = log_path.parent() { tokio::fs::create_dir_all(parent).await?; }
        let _ = std::fs::remove_file(&log_path);
        let template = crate::launch::template_fix(model, templates_dir);
        let no_mmap = crate::launch::no_mmap_args(Some(&executable));
        let args = args::build_args(config, model, true, &log_path, template.as_deref(), no_mmap)?;
        let mut cmd = Command::new(executable);
        cmd.args(&args).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).kill_on_drop(true);
        #[cfg(windows)] cmd.creation_flags(0x0800_0000);
        let child = cmd.spawn().context("could not start llama-server")?;
        #[cfg(windows)] if let Some(handle) = child.raw_handle() { job::kill_with_parent(handle); }
        Ok(Self { child, base_url: format!("http://127.0.0.1:{}", config.port), log_path, model_name: model.name.clone(), args, started: Instant::now() })
    }

    pub async fn wait_ready(&mut self) -> Result<()> {
        let client = Client::builder().connect_timeout(Duration::from_secs(2)).timeout(Duration::from_secs(3)).build()?;
        let deadline = Instant::now() + Duration::from_secs(600); let mut delay = Duration::from_millis(200);
        loop {
            if Instant::now() >= deadline { anyhow::bail!("timed out waiting for llama-server"); }
            if let Some(status) = self.child.try_wait()? { anyhow::bail!("llama-server exited ({status}), see the log"); }
            if client.get(format!("{}/health", self.base_url)).send().await.is_ok_and(|r| r.status().is_success()) { return Ok(()); }
            sleep(delay).await; delay = (delay * 2).min(Duration::from_secs(1));
        }
    }

    pub fn exited(&mut self) -> bool { matches!(self.child.try_wait(), Ok(Some(_))) }

    pub async fn stop(&mut self) -> Result<()> {
        self.child.start_kill().context("could not stop llama-server")?;
        match timeout(Duration::from_secs(3), self.child.wait()).await { Ok(result) => { result?; }, Err(_) => { self.child.kill().await?; } }
        Ok(())
    }

    pub fn elapsed(&self) -> Duration { self.started.elapsed() }
}

#[cfg(windows)]
mod job {
    use std::sync::OnceLock;
    use windows::Win32::{Foundation::HANDLE, System::JobObjects::*};

    struct Job(HANDLE);
    unsafe impl Send for Job {}
    unsafe impl Sync for Job {}
    static JOB: OnceLock<Option<Job>> = OnceLock::new();

    /// Сервер умирает вместе с лаунчером, даже если окно закрыли крестиком.
    pub fn kill_with_parent(process: std::os::windows::io::RawHandle) {
        let job = JOB.get_or_init(|| unsafe {
            let handle = CreateJobObjectW(None, None).ok()?;
            let mut info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            SetInformationJobObject(handle, JobObjectExtendedLimitInformation, &info as *const _ as *const _, std::mem::size_of_val(&info) as u32).ok()?;
            Some(Job(handle))
        });
        if let Some(job) = job { unsafe { let _ = AssignProcessToJobObject(job.0, HANDLE(process)); } }
    }
}
