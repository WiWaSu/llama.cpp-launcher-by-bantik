#![windows_subsystem = "windows"]

use std::{
    cell::RefCell,
    collections::HashMap,
    io::{Read, Seek, SeekFrom},
    path::{Path, PathBuf},
    rc::Rc,
    sync::Arc,
    time::{Duration, Instant},
};

use anyhow::Result;
mod gpu;

use llm_core::{
    args::split_extra,
    assistant::{self, Event, Settings},
    config::{Config, ConfigStore, Preset, Project},
    history::{self, Chat, ChatMeta, ChatStore},
    launch,
    models::{filter_models, Model, ModelScanner, ModelSource},
    server::ServerHandle,
    telemetry,
};
use serde_json::{json, Value};
use slint::{ComponentHandle, Model as _, ModelRc, SharedString, Timer, TimerMode, VecModel};
use tokio::{
    runtime::Runtime,
    sync::{oneshot, Mutex},
    task::JoinHandle,
};

slint::include_modules!();

const CTX: [u64; 8] = [0, 2048, 4096, 8192, 16384, 32768, 65536, 131072];
const FA: [&str; 3] = ["auto", "on", "off"];
const GIB: f64 = 1_073_741_824.0;
const VRAM_RESERVE: u64 = 1 << 30;

#[derive(Default, Clone, Copy)]
struct Hw {
    vram_total: u64,
    ram_total: u64,
}

struct App {
    ui: slint::Weak<AppWindow>,
    rt: Arc<Runtime>,
    store: ConfigStore,
    cfg: Config,
    scanner: ModelScanner,
    models: Vec<Model>,
    view: Vec<usize>,
    query: String,
    templates: PathBuf,
    log_path: PathBuf,
    server: Arc<Mutex<Option<ServerHandle>>>,
    starting: Option<JoinHandle<()>>,
    state: i32,
    url: String,
    running: Option<PathBuf>,
    hw: Hw,
    presets_shown: Vec<String>,

    chats: ChatStore,
    metas: Vec<ChatMeta>,
    chat: Chat,
    needs_title: bool,
    items: Rc<VecModel<ChatItem>>,
    chat_task: Option<JoinHandle<()>>,
    chat_gen: u64,
    pending: Option<String>,
    approve_tx: Option<oneshot::Sender<bool>>,
    open_answer: Option<(usize, String)>,
    painted: Instant,
    open_reason: Option<(usize, String)>,
    open_tool: Option<usize>,

    preset_sel: usize,
    project_sel: usize,
    projects_dir: PathBuf,
}

thread_local! {
    static APP: RefCell<Option<Rc<RefCell<App>>>> = const { RefCell::new(None) };
}

fn with_app(f: impl FnOnce(&mut App)) {
    APP.with(|slot| {
        if let Some(app) = slot.borrow().as_ref() {
            if let Ok(mut a) = app.try_borrow_mut() {
                f(&mut a);
            }
        }
    });
}

fn with_app_ret<R>(f: impl FnOnce(&mut App) -> R) -> Option<R> {
    APP.with(|slot| {
        let app = slot.borrow().clone()?;
        let mut a = app.try_borrow_mut().ok()?;
        Some(f(&mut a))
    })
}

fn ram() -> (u64, u64) {
    #[repr(C)]
    struct MemoryStatusEx {
        length: u32,
        load: u32,
        total_phys: u64,
        avail_phys: u64,
        rest: [u64; 5],
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GlobalMemoryStatusEx(buffer: *mut MemoryStatusEx) -> i32;
    }
    let mut m = MemoryStatusEx { length: std::mem::size_of::<MemoryStatusEx>() as u32, load: 0, total_phys: 0, avail_phys: 0, rest: [0; 5] };
    if unsafe { GlobalMemoryStatusEx(&mut m) } == 0 {
        return (0, 0);
    }
    (m.total_phys, m.total_phys - m.avail_phys)
}

fn post(f: impl FnOnce(&mut App) + Send + 'static) {
    let _ = slint::invoke_from_event_loop(move || with_app(f));
}

static RU: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn ru() -> bool {
    RU.load(std::sync::atomic::Ordering::Relaxed)
}

fn t<'a>(en: &'a str, ru_text: &'a str) -> &'a str {
    if ru() { ru_text } else { en }
}

macro_rules! tf {
    ($en:literal, $ru:literal $(, $a:expr)* $(,)?) => {
        if ru() { format!($ru $(, $a)*) } else { format!($en $(, $a)*) }
    };
}

fn set_lang(code: &str) {
    RU.store(code == "ru", std::sync::atomic::Ordering::Relaxed);
    let _ = slint::select_bundled_translation(if code == "ru" { "ru" } else { "" });
}

fn gib(bytes: u64) -> String {
    tf!("{:.1} GB", "{:.1} ГБ", bytes as f64 / GIB)
}

fn strings(v: impl IntoIterator<Item = String>) -> ModelRc<SharedString> {
    ModelRc::new(VecModel::from(v.into_iter().map(SharedString::from).collect::<Vec<_>>()))
}

// ───────────────────────────── модели и сервер

impl App {
    fn ui(&self) -> AppWindow {
        self.ui.upgrade().expect("window alive")
    }

    fn save(&mut self) {
        if let Err(e) = self.store.save(&self.cfg) {
            self.ui().set_status(tf!("Could not save settings: {e:#}", "Не удалось сохранить настройки: {e:#}").into());
        }
    }

    fn selected(&self) -> Option<&Model> {
        self.models.iter().find(|m| m.path == self.cfg.model)
    }

    fn rescan(&mut self) {
        match self.scanner.scan(&self.cfg) {
            Ok(found) => self.models = found,
            Err(e) => self.ui().set_status(tf!("Model scan failed: {e:#}", "Ошибка поиска моделей: {e:#}").into()),
        }
        if let Some(name) = self.selected().map(|m| m.name.clone()) {
            if self.cfg.migrate_legacy_active_preset(&name) {
                self.save();
            }
        }
        self.refresh_list();
        let n = self.models.len();
        self.ui().set_status(tf!("{n} models in {} folders", "{n} моделей в {} папках", self.cfg.folders.len()).into());
    }

    fn effective_ctx(&self, model: &Model) -> u64 {
        let tokens = split_extra(launch::preset_args(&self.cfg, model)).unwrap_or_default();
        tokens
            .windows(2)
            .rev()
            .find(|w| w[0] == "-c" || w[0] == "--ctx-size")
            .and_then(|w| w[1].parse().ok())
            .unwrap_or(self.cfg.ctx)
    }

    /// (состояние, доля GPU, доля RAM, подпись, детали)
    fn fit(&self, model: &Model) -> (i32, f32, f32, String, String) {
        let ctx = self.effective_ctx(model);
        let fp = launch::footprint(model, ctx);
        let need = fp.weights + fp.kv;
        let Hw { vram_total, ram_total } = self.hw;
        if vram_total == 0 && ram_total == 0 {
            return (-1, 0.0, 0.0, String::new(), String::new());
        }
        let gpu = need.min(vram_total.saturating_sub(VRAM_RESERVE));
        let ram = need - gpu;
        let state = if ram == 0 { 0 } else if (ram as f64) < ram_total as f64 * 0.85 { 1 } else { 2 };
        let label = if ru() { ["Целиком в видеокарте", "Видеокарта + оперативка", "Не влезет"] } else { ["Fits in VRAM", "VRAM + RAM", "Won't fit"] }[state as usize];
        let scale = (vram_total + ram_total).max(1) as f32;
        let ctx_text = if ctx > 0 { ctx.to_string() } else { t("default", "по умолчанию").into() };
        let details = tf!(
            "Weights {} + KV cache {} (context {ctx_text})  →  VRAM {}, RAM {}",
            "Веса {} + KV-кэш {} (контекст {ctx_text})  →  видеокарта {}, оперативка {}",
            gib(fp.weights),
            gib(fp.kv),
            gib(gpu),
            gib(ram)
        );
        (state, gpu as f32 / scale, ram as f32 / scale, label.into(), details)
    }

    fn row(&self, m: &Model) -> ModelRow {
        let meta = m.meta.as_ref();
        let parts: Vec<String> = [
            meta.and_then(|x| x.params.clone()),
            m.quant.clone().or_else(|| meta.and_then(|x| x.quant.clone())),
            meta.and_then(|x| x.arch.clone()),
        ]
        .into_iter()
        .flatten()
        .collect();
        ModelRow {
            name: m.name.clone().into(),
            sub: parts.join("  ·  ").into(),
            size: tf!("{:.1} GB", "{:.1} ГБ", m.size_gib()).into(),
            fit: self.fit(m).0,
        }
    }

    fn refresh_list(&mut self) {
        let filtered = filter_models(&self.models, &self.query);
        self.view = filtered.iter().filter_map(|m| self.models.iter().position(|x| std::ptr::eq(x, *m))).collect();
        let rows: Vec<ModelRow> = self.view.iter().map(|&i| self.row(&self.models[i])).collect();
        let all: Vec<ModelRow> = self.models.iter().map(|m| self.row(m)).collect();
        let ui = self.ui();
        ui.set_models(ModelRc::new(VecModel::from(rows)));
        ui.set_all_models(ModelRc::new(VecModel::from(all)));
        ui.set_folder_count(self.cfg.folders.len() as i32);
        let sel = &self.cfg.model;
        let cur = self.view.iter().position(|&i| &self.models[i].path == sel).map(|p| p as i32).unwrap_or(-1);
        let cur_all = self.models.iter().position(|m| &m.path == sel).map(|p| p as i32).unwrap_or(-1);
        ui.set_current(cur);
        ui.set_current_all(cur_all);
        self.refresh_details();
    }

    fn refresh_details(&mut self) {
        let ui = self.ui();
        let ctx_names = CTX.iter().map(|&c| if c == 0 { t("default", "по умолчанию").to_owned() } else { c.to_string() });
        ui.set_ctx_options(strings(ctx_names));
        ui.set_ctx_index(CTX.iter().position(|&c| c == self.cfg.ctx).unwrap_or(0) as i32);
        let Some(m) = self.selected().cloned() else {
            ui.set_has_model(false);
            ui.set_model_label(t("Choose a model", "Выбери модель").into());
            return;
        };
        ui.set_has_model(true);
        ui.set_model_label(m.name.clone().into());
        let meta = m.meta.clone().unwrap_or_default();
        let or_dash = |v: Option<String>| v.filter(|s| !s.is_empty()).unwrap_or_else(|| "—".into());
        let num = |v: u64| if v > 0 { v.to_string() } else { "—".into() };
        ui.set_details(Details {
            name: m.name.clone().into(),
            arch: or_dash(meta.arch.clone()).into(),
            params: or_dash(meta.params.clone()).into(),
            quant: or_dash(m.quant.clone().or(meta.quant.clone())).into(),
            size: tf!("{:.2} GB", "{:.2} ГБ", m.size_gib()).into(),
            ctx_max: num(meta.ctx_max).into(),
            layers: num(meta.layers.into()).into(),
            experts: if meta.experts > 0 { tf!("{} ({} active)", "{} (активных {})", meta.experts, meta.experts_used) } else { "—".into() }.into(),
            source: match m.source {
                ModelSource::Gguf => "GGUF",
                ModelSource::Ollama => "Ollama",
                ModelSource::LmStudio => "LM Studio",
            }
            .into(),
            path: m.path.display().to_string().into(),
        });

        let current = launch::preset_name(&self.cfg, &m).to_owned();
        let mut names: Vec<String> = self.cfg.presets.iter().map(|p| p.name.clone()).collect();
        if current == "Custom" || !self.cfg.extra.is_empty() {
            names.push("Custom".into());
        }
        let idx = names.iter().position(|n| *n == current).unwrap_or(0);
        ui.set_presets(strings(names.clone()));
        ui.set_preset_index(idx as i32);
        ui.set_preset_args(launch::preset_args(&self.cfg, &m).into());
        self.presets_shown = names;

        let (state, gpu, ram, label, details) = self.fit(&m);
        ui.set_fit_state(state);
        ui.set_need_gpu(gpu);
        ui.set_need_ram(ram);
        ui.set_fit_text(label.into());
        ui.set_need_text(details.into());
    }

    fn select_model(&mut self, i: usize) {
        let Some(m) = self.models.get(i) else { return };
        self.cfg.model = m.path.clone();
        self.save();
        self.refresh_list();
        self.refresh_presets();
    }

    fn set_server(&mut self, state: i32, text: String) {
        self.state = state;
        let ui = self.ui();
        ui.set_server_state(state);
        ui.set_server_text(text.into());
        ui.set_server_url(if state == 2 { self.url.clone().into() } else { SharedString::new() });
    }

    fn server_start(&mut self) {
        let Some(model) = self.selected().cloned() else { return };
        let Some(exe) = launch::find_llama(&self.cfg, "llama-server.exe") else {
            self.set_server(3, t("llama-server.exe not found", "llama-server.exe не найден").into());
            self.start_failed(t("llama-server.exe not found: winget install llama.cpp", "llama-server.exe не найден: winget install llama.cpp").into());
            return;
        };
        if let Some(task) = self.starting.take() {
            task.abort();
        }
        self.running = Some(model.path.clone());
        self.set_server(1, tf!("Loading {}…", "Загружаю {}…", model.name));
        self.ui().set_server_args(SharedString::new());
        let (cfg, slot, log, tpl) = (self.cfg.clone(), self.server.clone(), self.log_path.clone(), self.templates.clone());
        let name = model.name.clone();
        self.starting = Some(self.rt.spawn(async move {
            if let Some(mut old) = slot.lock().await.take() {
                let _ = old.stop().await;
            }
            let result = async {
                let mut server = ServerHandle::start(exe, &cfg, &model, log, &tpl).await?;
                let args = server.args.join(" ");
                post(move |app| app.ui().set_server_args(args.into()));
                server.wait_ready().await?;
                Ok::<_, anyhow::Error>(server)
            }
            .await;
            match result {
                Ok(server) => {
                    let url = server.base_url.clone();
                    *slot.lock().await = Some(server);
                    post(move |app| {
                        app.starting = None;
                        app.url = url;
                        app.set_server(2, tf!("{name} is running", "{name} работает"));
                        if let Some(text) = app.pending.take() {
                            app.ui().set_chat_wait(SharedString::new());
                            app.chat_run(text);
                        }
                    });
                }
                Err(e) => post(move |app| {
                    app.starting = None;
                    app.running = None;
                    let msg = format!("{e:#}");
                    app.set_server(3, tf!("Failed to start: {msg}", "Не запустился: {msg}"));
                    app.start_failed(tf!("The model failed to start: {msg}", "Модель не запустилась: {msg}"));
                }),
            }
        }));
    }

    fn start_failed(&mut self, msg: String) {
        if self.pending.take().is_some() {
            self.chat_push(4, msg);
            let ui = self.ui();
            ui.set_chat_busy(false);
            ui.set_chat_wait(SharedString::new());
        }
    }

    fn server_stop(&mut self) {
        if let Some(task) = self.starting.take() {
            task.abort();
        }
        self.start_failed(t("Start cancelled", "Запуск отменён").into());
        let slot = self.server.clone();
        self.rt.spawn(async move {
            if let Some(mut server) = slot.lock().await.take() {
                let _ = server.stop().await;
            }
        });
        self.running = None;
        self.set_server(0, t("Server stopped", "Сервер остановлен").into());
        self.ui().set_server_args(SharedString::new());
    }

    fn tick(&mut self) {
        if self.state == 2 {
            let slot = self.server.clone();
            let died = match slot.try_lock() {
                Ok(mut guard) => {
                    let gone = guard.as_mut().is_some_and(|s| s.exited());
                    if gone {
                        guard.take();
                    }
                    gone
                }
                Err(_) => false,
            };
            if died {
                self.running = None;
                self.set_server(3, t("Server exited, see the log", "Сервер завершился, см. лог").into());
            }
        }
        if self.ui().get_show_log() {
            let text = tail(&self.log_path, 48 * 1024);
            self.ui().set_log_text(text.into());
        }
    }
}

// ───────────────────────────── чат

fn group_of(ts: i64) -> &'static str {
    let today = chrono::Local::now().date_naive();
    let day = chrono::DateTime::from_timestamp(ts, 0)
        .map(|d| d.with_timezone(&chrono::Local).date_naive())
        .unwrap_or(today);
    match (today - day).num_days() {
        0 => "",
        1 => t("Yesterday", "Вчера"),
        2..=7 => t("This week", "На этой неделе"),
        8..=31 => t("This month", "В этом месяце"),
        _ => t("Older", "Раньше"),
    }
}

fn clean_md(line: &str) -> String {
    let mut line = line.replace("**", "").replace('`', "");
    let tt = line.trim();
    if tt.len() > 2 && tt.starts_with('*') && tt.ends_with('*') && !tt.starts_with("* ") {
        line = tt.trim_matches('*').to_owned();
    }
    let t = line.trim_start();
    let hashes = t.chars().take_while(|&c| c == '#').count();
    if hashes > 0 && t[hashes..].starts_with(' ') {
        return t[hashes + 1..].to_owned();
    }
    for bullet in ["* ", "- "] {
        if let Some(rest) = t.strip_prefix(bullet) {
            let indent = &line[..line.len() - t.len()];
            return format!("{indent}• {rest}");
        }
    }
    line
}

fn table(rows: &[&str]) -> String {
    let cells: Vec<Vec<String>> = rows
        .iter()
        .map(|r| r.trim().trim_matches('|').split('|').map(|c| c.trim().replace("**", "").replace('`', "")).collect())
        .collect();
    let sep = |r: &Vec<String>| r.iter().all(|c| !c.is_empty() && c.chars().all(|ch| matches!(ch, '-' | ':' | ' ')));
    let cols = cells.iter().map(Vec::len).max().unwrap_or(0);
    let mut w = vec![0; cols];
    for r in cells.iter().filter(|r| !sep(r)) {
        for (i, c) in r.iter().enumerate() {
            w[i] = w[i].max(c.chars().count());
        }
    }
    let mut out = Vec::new();
    for r in &cells {
        if sep(r) {
            out.push(w.iter().map(|&n| "─".repeat(n)).collect::<Vec<_>>().join("──"));
            continue;
        }
        let line: Vec<String> = (0..cols)
            .map(|i| {
                let c = r.get(i).map(String::as_str).unwrap_or("");
                format!("{c}{}", " ".repeat(w[i] - c.chars().count()))
            })
            .collect();
        out.push(line.join("  ").trim_end().to_owned());
    }
    out.join("\n")
}

fn segments(text: &str) -> Vec<Seg> {
    fn flush(out: &mut Vec<Seg>, code: bool, cur: &mut String) {
        let t = cur.trim_end_matches('\n');
        let t = if code { t } else { t.trim() };
        if !t.is_empty() {
            out.push(Seg { code, text: t.into() });
        }
        cur.clear();
    }
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut code = false;
    let mut rows: Vec<&str> = Vec::new();
    for line in text.split('\n') {
        let is_row = !code && line.trim_start().starts_with('|') && line.trim().len() > 1;
        if !is_row && !rows.is_empty() {
            if rows.len() >= 2 {
                flush(&mut out, false, &mut cur);
                out.push(Seg { code: true, text: table(&rows).into() });
            } else {
                cur.push_str(&clean_md(rows[0]));
                cur.push('\n');
            }
            rows.clear();
        }
        if is_row {
            rows.push(line);
            continue;
        }
        if line.trim_start().starts_with("```") {
            flush(&mut out, code, &mut cur);
            code = !code;
            continue;
        }
        cur.push_str(&if code { line.to_owned() } else { clean_md(line) });
        cur.push('\n');
    }
    if rows.len() >= 2 {
        flush(&mut out, false, &mut cur);
        out.push(Seg { code: true, text: table(&rows).into() });
    } else if let Some(r) = rows.first() {
        cur.push_str(&clean_md(r));
    }
    flush(&mut out, code, &mut cur);
    out
}

fn answer_item(text: &str, done: bool) -> ChatItem {
    let text = assistant::strip_think(text);
    let text = text.trim();
    ChatItem {
        role: 1,
        segs: ModelRc::new(VecModel::from(segments(text))),
        title: text.into(),
        state: done as i32,
        ..Default::default()
    }
}

/// Восстанавливает ленту из сохранённых сообщений API.
fn rebuild(messages: &[Value]) -> Vec<ChatItem> {
    let mut items = Vec::new();
    let mut calls: HashMap<String, usize> = HashMap::new();
    let s = |v: &Value, k: &str| v.get(k).and_then(Value::as_str).unwrap_or_default().to_owned();
    for m in messages {
        match s(m, "role").as_str() {
            "user" => items.push(ChatItem { role: 0, title: s(m, "content").into(), ..Default::default() }),
            "assistant" => {
                let content = s(m, "content");
                if !assistant::strip_think(&content).is_empty() {
                    items.push(answer_item(&content, true));
                }
                for c in m.get("tool_calls").and_then(Value::as_array).into_iter().flatten() {
                    let name = c.pointer("/function/name").and_then(Value::as_str).unwrap_or_default();
                    let args: Value = c.pointer("/function/arguments").and_then(Value::as_str).and_then(|a| serde_json::from_str(a).ok()).unwrap_or_default();
                    let arg = ["path", "query", "url", "text"].iter().map(|k| s(&args, k)).find(|v| !v.is_empty()).unwrap_or_default();
                    calls.insert(s(c, "id"), items.len());
                    items.push(ChatItem { role: 3, title: format!("{name}  {arg}").into(), state: 2, ..Default::default() });
                }
            }
            "tool" => {
                if let Some(&i) = calls.get(&s(m, "tool_call_id")) {
                    let text = s(m, "content");
                    let ok = !(text.starts_with("ERROR") || text.starts_with("DENIED"));
                    let brief: Vec<&str> = text.lines().map(str::trim).filter(|l| !l.is_empty()).take(2).collect();
                    items[i].state = if ok { 1 } else { 2 };
                    items[i].sub = brief.join("  ·  ").chars().take(160).collect::<String>().into();
                }
            }
            _ => {}
        }
    }
    items
}

impl App {
    fn chat_header(&self) {
        let ui = self.ui();
        let name = self
            .chat
            .folder
            .as_ref()
            .map(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| p.display().to_string()))
            .unwrap_or_default();
        ui.set_folder_name(name.into());
        ui.set_web_on(self.cfg.flag_web);
        let index = self.cfg.projects.iter().position(|p| p.id == self.chat.project).map_or(0, |i| i as i32 + 1);
        ui.set_project_index(index);
    }

    fn touch_meta(&mut self, c: &Chat) {
        self.metas.retain(|m| m.id != c.id);
        if !c.id.is_empty() {
            self.metas.push(ChatMeta { id: c.id.clone(), title: c.title.clone(), updated: c.updated, project: c.project.clone() });
            self.metas.sort_by(|a, b| b.updated.cmp(&a.updated));
        }
    }

    fn refresh_chats(&self) {
        let mut last = "";
        let rows: Vec<ChatRow> = self
            .metas
            .iter()
            .map(|c| {
                let g = group_of(c.updated);
                let group = if g != last { g } else { "" };
                last = g;
                ChatRow { id: c.id.clone().into(), title: c.title.clone().into(), group: group.into() }
            })
            .collect();
        let ui = self.ui();
        ui.set_chats(ModelRc::new(VecModel::from(rows)));
        ui.set_chat_id(self.chat.id.clone().into());
        ui.set_chat_title(self.chat.title.clone().into());
    }

    fn chat_push(&mut self, role: i32, title: String) -> usize {
        self.items.push(ChatItem { role, title: title.into(), ..Default::default() });
        self.items.row_count() - 1
    }

    fn chat_update(&self, i: usize, f: impl FnOnce(&mut ChatItem)) {
        if let Some(mut item) = self.items.row_data(i) {
            f(&mut item);
            self.items.set_row_data(i, item);
        }
    }

    fn save_chat(&mut self) {
        if self.chat.id.is_empty() {
            return;
        }
        self.chat.updated = history::now();
        if let Err(e) = self.chats.save(&self.chat) {
            self.chat_push(4, tf!("Could not save the chat: {e:#}", "Не удалось сохранить чат: {e:#}"));
        }
        let c = std::mem::take(&mut self.chat);
        self.touch_meta(&c);
        self.chat = c;
        self.refresh_chats();
    }

    fn chat_send(&mut self, text: String) {
        let text = text.trim().to_owned();
        if text.is_empty() || self.chat_task.is_some() || self.pending.is_some() {
            return;
        }
        let Some(model) = self.selected().cloned() else {
            self.chat_push(4, t("No model selected", "Модель не выбрана").into());
            return;
        };
        if self.state == 2 && self.running.as_ref() == Some(&model.path) {
            self.chat_push(0, text.clone());
            self.chat_run(text);
            return;
        }
        self.chat_push(0, text.clone());
        self.pending = Some(text);
        let ui = self.ui();
        ui.set_chat_busy(true);
        ui.set_chat_wait(tf!("Loading {}", "Загружаю {}", model.name).into());
        if !(self.state == 1 && self.running.as_ref() == Some(&model.path)) {
            self.server_start();
        }
    }

    /// Отправка, когда сервер уже готов. Сообщение пользователя уже в ленте.
    fn chat_run(&mut self, text: String) {
        if self.chat.id.is_empty() {
            self.chat.id = history::new_id();
            self.chat.title = history::title_from(&text, 48);
            self.needs_title = true;
        }
        self.chat.model = self.selected().map(|m| m.name.clone()).unwrap_or_default();
        let project = self.cfg.projects.iter().find(|p| p.id == self.chat.project);
        let notes = project.map(|p| self.notes_path(&p.id));
        let mut context = String::new();
        if let (Some(p), Some(path)) = (project, &notes) {
            context = format!(" This chat is part of the project \"{}\".", p.name);
            if !p.prompt.trim().is_empty() {
                context.push_str(&format!("\n\nProject instructions:\n{}", p.prompt.trim()));
            }
            let mem = std::fs::read_to_string(path).unwrap_or_default();
            if !mem.trim().is_empty() {
                context.push_str(&format!("\n\nProject memory, saved in earlier chats:\n{}", mem.trim()));
            }
        }
        let folder = self.chat.folder.clone().or_else(|| project.and_then(|p| p.folder.clone()));
        let settings = Settings {
            base_url: self.url.clone(),
            temperature: self.cfg.temp,
            sandbox: folder.filter(|p| p.is_dir()),
            context,
            notes,
            web: self.cfg.flag_web,
            search_key: self.cfg.search.clone(),
            max_steps: self.cfg.agent.max_steps.max(3),
        };
        let sys = json!({ "role": "system", "content": assistant::system_prompt(&settings) });
        if self.chat.messages.first().is_some_and(|m| m["role"] == "system") {
            self.chat.messages[0] = sys;
        } else {
            self.chat.messages.insert(0, sys);
        }
        self.chat.messages.push(json!({ "role": "user", "content": text }));
        self.save_chat();
        let mut msgs = self.chat.messages.clone();
        self.chat_gen += 1;
        let gen = self.chat_gen;
        self.ui().set_chat_busy(true);
        self.ui().set_chat_wait(t("Thinking", "Думает").into());
        self.chat_task = Some(self.rt.spawn(async move {
            let emit = move |ev: Event| post(move |app| app.chat_event(gen, ev));
            let err = assistant::run(&settings, &mut msgs, &emit).await.err().map(|e| format!("{e:#}"));
            post(move |app| app.chat_done(gen, msgs, err));
        }));
    }

    fn chat_done(&mut self, gen: u64, msgs: Vec<Value>, err: Option<String>) {
        if gen != self.chat_gen {
            return;
        }
        let ok = err.is_none();
        self.chat.messages = msgs;
        self.save_chat();
        if self.cfg.projects.get(self.project_sel).is_some_and(|p| p.id == self.chat.project) {
            self.refresh_projects();
        }
        self.chat_finish(err);
        if ok && self.needs_title {
            self.needs_title = false;
            let question = self.chat.messages.iter().find(|m| m["role"] == "user").and_then(|m| m["content"].as_str()).unwrap_or_default().to_owned();
            let answer = self.chat.messages.iter().rev().find(|m| m["role"] == "assistant").and_then(|m| m["content"].as_str()).unwrap_or_default().to_owned();
            let (url, id) = (self.url.clone(), self.chat.id.clone());
            self.rt.spawn(async move {
                if let Ok(title) = assistant::make_title(&url, &question, &answer).await {
                    post(move |app| app.set_title(&id, title));
                }
            });
        }
    }

    fn set_title(&mut self, id: &str, title: String) {
        if self.chat.id == id {
            self.chat.title = title;
            let _ = self.chats.save(&self.chat);
            let c = std::mem::take(&mut self.chat);
            self.touch_meta(&c);
            self.chat = c;
        } else if let Ok(mut c) = self.chats.load(id) {
            c.title = title;
            let _ = self.chats.save(&c);
            self.touch_meta(&c);
        }
        self.refresh_chats();
        self.refresh_projects();
    }

    fn close_answer(&mut self) {
        if let Some((i, buf)) = self.open_answer.take() {
            let item = answer_item(&buf, true);
            self.chat_update(i, |it| *it = item);
        }
    }

    fn should_paint(&mut self) -> bool {
        let now = Instant::now();
        if now.duration_since(self.painted) < Duration::from_millis(60) {
            return false;
        }
        self.painted = now;
        true
    }

    fn close_reason(&mut self) {
        if let Some((i, buf)) = self.open_reason.take() {
            let n = buf.trim().chars().count();
            self.chat_update(i, |it| it.title = tf!("Thinking: {n} characters", "Размышления: {n} символов").into());
        }
    }

    fn chat_event(&mut self, gen: u64, ev: Event) {
        if gen != self.chat_gen {
            return;
        }
        match ev {
            Event::Reasoning(t) => {
                if self.cfg.flag_strip_think {
                    return;
                }
                let (i, mut buf) = self.open_reason.take().unwrap_or_else(|| (self.chat_push(2, String::new()), String::new()));
                buf.push_str(&t);
                if self.should_paint() {
                    let tail = buf.trim_end();
                    let from = tail.char_indices().rev().nth(299).map_or(0, |(k, _)| k);
                    let shown = tail[from..].trim_start();
                    self.chat_update(i, |it| it.title = shown.into());
                }
                self.open_reason = Some((i, buf));
            }
            Event::Token(t) => {
                if self.open_answer.is_none() {
                    self.ui().set_chat_wait(SharedString::new());
                }
                self.close_reason();
                let (i, mut buf) = self.open_answer.take().unwrap_or_else(|| (self.chat_push(1, String::new()), String::new()));
                buf.push_str(&t);
                if self.should_paint() {
                    let item = answer_item(&buf, false);
                    self.chat_update(i, |it| *it = item);
                }
                self.open_answer = Some((i, buf));
            }
            Event::StepDone => {
                self.ui().set_chat_wait(SharedString::new());
                self.close_reason();
                self.close_answer();
            }
            Event::Tool { name, arg } => {
                self.close_reason();
                self.close_answer();
                let i = self.chat_push(3, format!("{name}  {arg}"));
                self.open_tool = Some(i);
            }
            Event::ToolResult { ok, text } => {
                self.ui().set_chat_wait(t("Thinking", "Думает").into());
                if let Some(i) = self.open_tool.take() {
                    self.chat_update(i, |it| {
                        it.state = if ok { 1 } else { 2 };
                        it.sub = text.into();
                    });
                }
            }
            Event::Approve { what, reply } => {
                self.approve_tx = Some(reply);
                self.ui().set_approve_text(what.into());
            }
        }
    }

    fn chat_finish(&mut self, err: Option<String>) {
        self.chat_task = None;
        self.close_reason();
        self.close_answer();
        if let Some(i) = self.open_tool.take() {
            self.chat_update(i, |it| it.state = 2);
        }
        self.approve_tx = None;
        let ui = self.ui();
        ui.set_chat_busy(false);
        ui.set_chat_wait(SharedString::new());
        ui.set_approve_text(SharedString::new());
        if let Some(e) = err {
            self.chat_push(4, e);
        }
    }

    fn chat_stop(&mut self) {
        if self.pending.take().is_some() {
            self.ui().set_chat_busy(false);
            self.ui().set_chat_wait(SharedString::new());
            self.chat_push(5, t("Cancelled", "Отменено").into());
            return;
        }
        let Some(task) = self.chat_task.take() else { return };
        task.abort();
        self.chat_gen += 1;
        self.chat_finish(None);
        self.chat_push(5, t("Stopped", "Остановлено").into());
    }

    fn chat_new(&mut self) {
        self.chat_stop();
        self.chat_gen += 1;
        self.chat = Chat { folder: self.cfg.agent.sandbox.clone(), ..Default::default() };
        self.needs_title = false;
        self.items.set_vec(Vec::new());
        self.refresh_chats();
        self.chat_header();
    }

    fn chat_open(&mut self, id: &str) {
        if self.chat.id == id {
            return;
        }
        match self.chats.load(id) {
            Ok(chat) => {
                self.chat_stop();
                self.chat_gen += 1;
                self.items.set_vec(rebuild(&chat.messages));
                self.chat = chat;
                self.needs_title = false;
                self.refresh_chats();
                self.chat_header();
            }
            Err(e) => {
                self.chat_push(4, format!("{e:#}"));
            }
        }
    }

    fn chat_delete(&mut self, id: &str) {
        if self.chat.id == id {
            self.chat_new();
        }
        let _ = self.chats.delete(id);
        self.metas.retain(|m| m.id != id);
        self.refresh_chats();
        self.refresh_projects();
    }

    fn chat_set_folder(&mut self, dir: Option<PathBuf>) {
        self.cfg.agent.sandbox = dir.clone();
        self.save();
        self.chat.folder = dir;
        if !self.chat.id.is_empty() {
            let _ = self.chats.save(&self.chat);
        }
        self.chat_header();
    }

    fn chat_project(&mut self, i: usize) {
        match i.checked_sub(1).and_then(|k| self.cfg.projects.get(k)) {
            Some(p) => {
                self.chat.project = p.id.clone();
                if p.folder.is_some() {
                    self.chat.folder = p.folder.clone();
                }
            }
            None => self.chat.project.clear(),
        }
        if !self.chat.id.is_empty() {
            let _ = self.chats.save(&self.chat);
            let c = std::mem::take(&mut self.chat);
            self.touch_meta(&c);
            self.chat = c;
        }
        self.chat_header();
        self.refresh_projects();
    }

    fn chat_rename(&mut self, id: &str, title: &str) {
        let title = title.trim();
        if !title.is_empty() {
            self.needs_title &= self.chat.id != id;
            self.set_title(id, title.chars().take(80).collect());
        }
    }

    fn chat_approve(&mut self, ok: bool) {
        if let Some(tx) = self.approve_tx.take() {
            let _ = tx.send(ok);
        }
        self.ui().set_approve_text(SharedString::new());
    }
}

// ───────────────────────────── пресеты

impl App {
    fn preset_users(&self, name: &str) -> String {
        let users: Vec<&str> = self
            .models
            .iter()
            .filter(|m| self.cfg.model_presets.get(&m.name).map(String::as_str) == Some(name))
            .map(|m| m.name.as_str())
            .collect();
        match (name, users.len()) {
            ("Default", 0) => t("Models without a preset", "Модели без пресета").into(),
            (_, 0) => t("Not assigned to any model", "Не назначен моделям").into(),
            (_, n) if n <= 3 => users.join(", "),
            (_, n) => tf!("{} and {} more", "{}, ещё {}", users[..2].join(", "), n - 2),
        }
    }

    fn refresh_presets(&mut self) {
        self.refresh_preset_rows();
        let ui = self.ui();
        let p = &self.cfg.presets[self.preset_sel];
        ui.set_p_name(p.name.clone().into());
        ui.set_p_args(p.args.clone().into());
        ui.set_p_locked(p.name == "Default");
        let mut options = vec![SharedString::from("—")];
        options.extend(self.models.iter().map(|m| SharedString::from(m.name.as_str())));
        let index = self
            .models
            .iter()
            .position(|m| self.cfg.model_presets.get(&m.name) == Some(&p.name))
            .map_or(0, |i| i as i32 + 1);
        ui.set_p_model_options(ModelRc::new(VecModel::from(options)));
        ui.set_p_model_index(index);
    }

    fn refresh_preset_rows(&mut self) {
        if self.cfg.presets.is_empty() {
            self.cfg.presets.push(Preset { name: "Default".into(), args: String::new() });
        }
        self.preset_sel = self.preset_sel.min(self.cfg.presets.len() - 1);
        let rows: Vec<PresetRow> = self
            .cfg
            .presets
            .iter()
            .map(|p| PresetRow { name: p.name.clone().into(), users: self.preset_users(&p.name).into() })
            .collect();
        let ui = self.ui();
        ui.set_preset_rows(ModelRc::new(VecModel::from(rows)));
        ui.set_preset_sel(self.preset_sel as i32);
        let p = &self.cfg.presets[self.preset_sel];
        let users = self.preset_users(&p.name);
        ui.set_p_users(if p.name == "Default" { users } else { tf!("Used by: {users}", "Используют: {users}") }.into());
    }

    fn p_select(&mut self, i: usize) {
        self.preset_sel = i;
        self.ui().set_p_note(SharedString::new());
        self.refresh_presets();
    }

    fn p_note(&self, text: &str) {
        self.ui().set_p_err(false);
        self.ui().set_p_note(text.into());
    }

    fn p_error(&self, text: &str) {
        self.ui().set_p_err(true);
        self.ui().set_p_note(text.into());
    }

    fn p_save(&mut self) {
        let ui = self.ui();
        let name = ui.get_p_name().trim().to_owned();
        let args = ui.get_p_args().trim().to_owned();
        let i = self.preset_sel;
        let old = self.cfg.presets[i].name.clone();
        if name.is_empty() {
            return self.p_error(t("The name can't be empty", "Название не может быть пустым"));
        }
        if old == "Default" && name != "Default" {
            return self.p_error(t("Default can't be renamed", "Default нельзя переименовать"));
        }
        if name == "Custom" || self.cfg.presets.iter().enumerate().any(|(j, p)| j != i && p.name == name) {
            return self.p_error(t("A preset with this name already exists", "Пресет с таким названием уже есть"));
        }
        if let Err(e) = split_extra(&args) {
            return self.p_error(&format!("{e:#}"));
        }
        if self.cfg.presets[i].name == name && self.cfg.presets[i].args == args {
            return self.p_note("");
        }
        self.cfg.presets[i] = Preset { name: name.clone(), args };
        if old != name {
            for v in self.cfg.model_presets.values_mut() {
                if *v == old {
                    *v = name.clone();
                }
            }
            if self.cfg.active_preset == old {
                self.cfg.active_preset = name.clone();
            }
        }
        self.save();
        self.refresh_preset_rows();
        self.refresh_list();
        self.p_note("");
    }

    fn unique_name(&self, base: &str) -> String {
        (1..)
            .map(|n| if n == 1 { base.to_owned() } else { format!("{base} {n}") })
            .find(|c| !self.cfg.presets.iter().any(|p| &p.name == c))
            .unwrap_or_else(|| base.to_owned())
    }

    fn p_new(&mut self) {
        let name = self.unique_name(t("New preset", "Новый пресет"));
        self.cfg.presets.push(Preset { name, args: String::new() });
        self.preset_sel = self.cfg.presets.len() - 1;
        self.save();
        self.refresh_presets();
        self.p_note("");
    }

    fn p_copy(&mut self) {
        let src = self.cfg.presets[self.preset_sel].clone();
        let name = self.unique_name(&tf!("{} copy", "{} копия", src.name));
        self.cfg.presets.push(Preset { name, args: src.args });
        self.preset_sel = self.cfg.presets.len() - 1;
        self.save();
        self.refresh_presets();
    }

    fn p_delete(&mut self) {
        let name = self.cfg.presets[self.preset_sel].name.clone();
        if name == "Default" {
            return;
        }
        self.cfg.presets.remove(self.preset_sel);
        self.cfg.model_presets.retain(|_, v| *v != name);
        self.preset_sel = self.preset_sel.saturating_sub(1);
        self.save();
        self.refresh_presets();
        self.refresh_list();
        self.p_note(&tf!("Deleted “{name}”", "«{name}» удалён"));
    }

    fn p_model(&mut self, i: usize) {
        let name = self.cfg.presets[self.preset_sel].name.clone();
        match i.checked_sub(1).and_then(|k| self.models.get(k)) {
            Some(m) => {
                self.cfg.model_presets.insert(m.name.clone(), name);
            }
            None => self.cfg.model_presets.retain(|_, v| *v != name),
        }
        self.save();
        self.refresh_presets();
        self.refresh_list();
    }
}

// ───────────────────────────── настройки

impl App {
    fn fill_settings(&self) {
        let ui = self.ui();
        let c = &self.cfg;
        ui.set_s_llama(c.llama.display().to_string().into());
        ui.set_s_port(c.port.to_string().into());
        ui.set_s_ctx(CTX.iter().position(|&x| x == c.ctx).unwrap_or(0) as i32);
        ui.set_s_ngl(c.ngl.to_string().into());
        ui.set_s_fa(FA.iter().position(|&x| x == c.fa).unwrap_or(0) as i32);
        ui.set_s_lang(ru() as i32);
        ui.set_s_threads(c.threads.to_string().into());
        ui.set_s_temp(c.temp.to_string().into());
        ui.set_s_search(c.search.clone().into());
        ui.set_s_steps(c.agent.max_steps.to_string().into());
        ui.set_s_jinja(c.flag_jinja);
        ui.set_s_cpu_moe(c.flag_cpu_moe);
        ui.set_s_no_think(c.flag_reasoning);
        ui.set_s_kv(c.flag_kv_cache);
        ui.set_s_strip(c.flag_strip_think);
        ui.set_s_ram(c.flag_no_mmap);
        ui.set_s_folders(strings(c.folders.iter().map(|p| p.display().to_string())));
        ui.set_s_file(tf!("Settings: {}", "Настройки: {}", self.store.path().display()).into());
        let found = match launch::find_llama(c, "llama-server.exe") {
            Some(p) => tf!("Found: {}", "Найден: {}", p.display()),
            None => t("llama-server.exe not found", "llama-server.exe не найден").into(),
        };
        ui.set_s_llama_found(found.into());
    }

    fn set(&mut self, key: &str, value: &str) {
        let v = value.trim();
        let on = v == "1";
        let c = &mut self.cfg;
        match key {
            "llama" => c.llama = PathBuf::from(v),
            "port" => match v.parse() {
                Ok(p) => c.port = p,
                Err(_) => return,
            },
            "ctx" => c.ctx = v.parse::<usize>().ok().and_then(|i| CTX.get(i)).copied().unwrap_or(0),
            "ngl" => match v.parse() {
                Ok(n) => c.ngl = n,
                Err(_) => return,
            },
            "fa" => c.fa = v.parse::<usize>().ok().and_then(|i| FA.get(i)).unwrap_or(&"auto").to_string(),
            "threads" => match v.parse() {
                Ok(n) => c.threads = n,
                Err(_) => return,
            },
            "temp" => match v.replace(',', ".").parse::<f32>() {
                Ok(t) if (0.0..=5.0).contains(&t) => c.temp = t,
                _ => return,
            },
            "search" => c.search = v.to_owned(),
            "steps" => match v.parse::<usize>() {
                Ok(n) if n > 0 => c.agent.max_steps = n,
                _ => return,
            },
            "jinja" => c.flag_jinja = on,
            "cpu_moe" => c.flag_cpu_moe = on,
            "reasoning" => c.flag_reasoning = on,
            "kv" => c.flag_kv_cache = on,
            "strip_think" => c.flag_strip_think = on,
            "no_mmap" => c.flag_no_mmap = on,
            "web" => c.flag_web = on,
            "lang" => c.lang = if v == "1" { "ru" } else { "en" }.to_owned(),
            _ => return,
        }
        self.save();
        match key {
            "ctx" | "kv" => self.refresh_list(),
            "web" => self.chat_header(),
            "llama" => self.fill_settings(),
            "lang" => self.relang(),
            _ => {}
        }
    }
}

impl App {
    fn set_hw(&mut self, ram_used: u64, ram_total: u64, vram: Option<(u64, u64)>, name: Option<String>) {
        let ui = self.ui();
        let mut hw = self.hw;
        hw.ram_total = ram_total;
        ui.set_ram(ram_used as f32 / ram_total.max(1) as f32);
        ui.set_ram_text(tf!("{:.1}/{:.1} GB", "{:.1}/{:.1} ГБ", ram_used as f64 / GIB, ram_total as f64 / GIB).into());
        if let Some(name) = name {
            ui.set_gpu_name(name.replace("NVIDIA GeForce ", "").into());
        }
        if let Some((used, total)) = vram {
            hw.vram_total = total;
            ui.set_vram(used as f32 / total.max(1) as f32);
            ui.set_vram_text(tf!("{:.1}/{:.1} GB", "{:.1}/{:.1} ГБ", used as f64 / GIB, total as f64 / GIB).into());
        }
        let changed = hw.vram_total != self.hw.vram_total || hw.ram_total != self.hw.ram_total;
        self.hw = hw;
        if changed {
            self.refresh_list();
        }
    }

    fn notes_path(&self, id: &str) -> PathBuf {
        let safe: String = id.chars().filter(|c| c.is_ascii_alphanumeric() || *c == '-').collect();
        self.projects_dir.join(format!("{safe}.md"))
    }

    fn refresh_projects(&mut self) {
        let ui = self.ui();
        let mut names = vec![SharedString::from(t("No project", "Без проекта"))];
        names.extend(self.cfg.projects.iter().map(|p| SharedString::from(p.name.as_str())));
        ui.set_projects(ModelRc::new(VecModel::from(names)));
        let list = &self.metas;
        let rows: Vec<PresetRow> = self
            .cfg
            .projects
            .iter()
            .map(|p| {
                let n = list.iter().filter(|c| c.project == p.id).count();
                PresetRow { name: p.name.clone().into(), users: tf!("Chats: {n}", "Чатов: {n}").into() }
            })
            .collect();
        ui.set_project_rows(ModelRc::new(VecModel::from(rows)));
        self.project_sel = self.project_sel.min(self.cfg.projects.len().saturating_sub(1));
        ui.set_project_sel(self.project_sel as i32);
        let Some(p) = self.cfg.projects.get(self.project_sel) else {
            ui.set_j_name(SharedString::new());
            return;
        };
        ui.set_j_name(p.name.clone().into());
        ui.set_j_prompt(p.prompt.clone().into());
        ui.set_j_notes(std::fs::read_to_string(self.notes_path(&p.id)).unwrap_or_default().into());
        ui.set_j_folder(p.folder.as_ref().map(|f| f.display().to_string()).unwrap_or_default().into());
        let chats: Vec<ChatRow> = list
            .iter()
            .filter(|c| c.project == p.id)
            .map(|c| ChatRow { id: c.id.clone().into(), title: c.title.clone().into(), group: SharedString::new() })
            .collect();
        ui.set_j_chats(ModelRc::new(VecModel::from(chats)));
    }

    fn project_new(&mut self) {
        let base = t("New project", "Новый проект");
        let mut name = base.to_owned();
        let mut n = 2;
        while self.cfg.projects.iter().any(|p| p.name == name) {
            name = format!("{base} {n}");
            n += 1;
        }
        self.cfg.projects.push(Project { id: history::new_id(), name, ..Default::default() });
        self.project_sel = self.cfg.projects.len() - 1;
        self.save();
        self.refresh_projects();
    }

    fn project_save(&mut self) {
        let ui = self.ui();
        let Some(p) = self.cfg.projects.get_mut(self.project_sel) else { return };
        let name = ui.get_j_name().trim().to_owned();
        if !name.is_empty() {
            p.name = name;
        }
        p.prompt = ui.get_j_prompt().to_string();
        let id = p.id.clone();
        self.save();
        let path = self.notes_path(&id);
        let notes = ui.get_j_notes();
        if notes.is_empty() {
            let _ = std::fs::remove_file(&path);
        } else if std::fs::create_dir_all(&self.projects_dir).is_ok() {
            let _ = std::fs::write(&path, notes.as_bytes());
        }
        let mut names = vec![SharedString::from(t("No project", "Без проекта"))];
        names.extend(self.cfg.projects.iter().map(|p| SharedString::from(p.name.as_str())));
        ui.set_projects(ModelRc::new(VecModel::from(names)));
        if let Some(mut row) = ui.get_project_rows().row_data(self.project_sel) {
            row.name = self.cfg.projects[self.project_sel].name.clone().into();
            ui.get_project_rows().set_row_data(self.project_sel, row);
        }
    }

    fn project_folder(&mut self, dir: Option<PathBuf>) {
        let Some(p) = self.cfg.projects.get_mut(self.project_sel) else { return };
        p.folder = dir.clone();
        let id = p.id.clone();
        self.save();
        if self.chat.project == id {
            self.chat.folder = dir;
            if !self.chat.id.is_empty() {
                let _ = self.chats.save(&self.chat);
            }
            self.chat_header();
        }
        self.refresh_projects();
    }

    fn project_delete(&mut self) {
        if self.project_sel >= self.cfg.projects.len() {
            return;
        }
        let p = self.cfg.projects.remove(self.project_sel);
        let _ = std::fs::remove_file(self.notes_path(&p.id));
        self.project_sel = self.project_sel.saturating_sub(1);
        self.save();
        self.chat_header();
        self.refresh_projects();
    }

    fn project_chat(&mut self) {
        let Some(p) = self.cfg.projects.get(self.project_sel).cloned() else { return };
        self.chat_new();
        self.chat.project = p.id;
        if p.folder.is_some() {
            self.chat.folder = p.folder;
        }
        self.chat_header();
    }

    fn relang(&mut self) {
        set_lang(&self.cfg.lang);
        self.refresh_projects();
        self.refresh_list();
        self.refresh_chats();
        self.refresh_presets();
        self.fill_settings();
        if self.state == 0 {
            self.ui().set_server_text(t("Server not running", "Сервер не запущен").into());
        }
        let n = self.models.len();
        self.ui().set_status(tf!("{n} models in {} folders", "{n} моделей в {} папках", self.cfg.folders.len()).into());
    }
}

fn tail(path: &Path, max: u64) -> String {
    let Ok(mut file) = std::fs::File::open(path) else { return t("No log yet", "Лога пока нет").into() };
    let len = file.metadata().map(|m| m.len()).unwrap_or(0);
    let from = len.saturating_sub(max);
    if file.seek(SeekFrom::Start(from)).is_err() {
        return String::new();
    }
    let mut buf = Vec::new();
    let _ = file.read_to_end(&mut buf);
    let text = String::from_utf8_lossy(&buf);
    let text = if from > 0 { text.split_once('\n').map(|x| x.1).unwrap_or(&text) } else { &text };
    text.to_owned()
}

fn locate_templates(exe_dir: &Path) -> PathBuf {
    let candidates = [
        exe_dir.join("templates"),
        exe_dir.join("..").join("..").join("templates"),
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..").join("templates"),
    ];
    candidates.into_iter().find(|p| p.join("qwen.jinja").is_file()).unwrap_or_else(|| exe_dir.join("templates"))
}

fn main() -> Result<()> {
    let exe_dir = std::env::current_exe()?.parent().map(Path::to_path_buf).unwrap_or_default();
    let mut argv = std::env::args().skip(1);
    let mut cfg_path = exe_dir.join("llm.json");
    while let Some(a) = argv.next() {
        if a == "--config" {
            if let Some(p) = argv.next() {
                cfg_path = PathBuf::from(p);
            }
        }
    }
    let base = cfg_path.parent().map(Path::to_path_buf).unwrap_or_default();
    let store = ConfigStore::new(&cfg_path);
    let mut cfg = store.load_or_default()?;
    cfg.normalize();
    let scanner = ModelScanner::new(base.join("llm-cache.json"))?;
    let rt = Arc::new(tokio::runtime::Builder::new_multi_thread().worker_threads(1).enable_all().build()?);
    // Рантайм не должен уничтожаться при выходе: к этому моменту Windows уже остановила его потоки, и ожидание их завершения вешает процесс.
    static KEEP: std::sync::OnceLock<Arc<Runtime>> = std::sync::OnceLock::new();
    let _ = KEEP.set(rt.clone());

    let ui = AppWindow::new()?;
    let app = Rc::new(RefCell::new(App {
        ui: ui.as_weak(),
        rt: rt.clone(),
        store,
        chat: Chat { folder: cfg.agent.sandbox.clone(), ..Default::default() },
        cfg,
        scanner,
        models: Vec::new(),
        view: Vec::new(),
        query: String::new(),
        templates: locate_templates(&exe_dir),
        log_path: base.join("server.log"),
        server: Arc::new(Mutex::new(None)),
        starting: None,
        state: 0,
        url: String::new(),
        running: None,
        hw: Hw::default(),
        presets_shown: Vec::new(),
        chats: ChatStore::new(base.join("chats")),
        metas: Vec::new(),
        projects_dir: base.join("projects"),
        project_sel: 0,
        needs_title: false,
        items: Rc::new(VecModel::default()),
        chat_task: None,
        chat_gen: 0,
        pending: None,
        approve_tx: None,
        open_answer: None,
        painted: Instant::now(),
        open_reason: None,
        open_tool: None,
        preset_sel: 0,
    }));
    APP.with(|slot| *slot.borrow_mut() = Some(app.clone()));
    set_lang(&app.borrow().cfg.lang);

    ui.on_select(|row| with_app(|a| {
        if let Some(&i) = a.view.get(row as usize) {
            a.select_model(i);
        }
    }));
    ui.on_chat_model(|i| with_app(|a| a.select_model(i as usize)));
    ui.on_search(|q| with_app(|a| {
        a.query = q.to_string();
        a.refresh_list();
    }));
    ui.on_rescan(|| with_app(App::rescan));
    ui.on_add_folder(|| {
        let Some(dir) = rfd::FileDialog::new().set_title(t("Model folder", "Папка с моделями")).pick_folder() else { return };
        with_app(|a| {
            if a.cfg.add_folder(dir) {
                a.save();
                a.rescan();
                a.fill_settings();
            }
        });
    });
    ui.on_remove_folder(|i| with_app(|a| {
        if (i as usize) < a.cfg.folders.len() {
            a.cfg.folders.remove(i as usize);
            a.save();
            a.rescan();
            a.fill_settings();
        }
    }));
    ui.on_preset_changed(|i| with_app(|a| {
        let Some(name) = a.presets_shown.get(i as usize).cloned() else { return };
        let Some(model) = a.selected().map(|m| m.name.clone()) else { return };
        a.cfg.model_presets.insert(model, name);
        a.save();
        a.refresh_list();
        a.refresh_presets();
    }));
    ui.on_ctx_changed(|i| with_app(|a| {
        a.cfg.ctx = CTX.get(i as usize).copied().unwrap_or(0);
        a.save();
        a.refresh_list();
        a.fill_settings();
    }));
    ui.on_server_start(|| with_app(App::server_start));
    ui.on_server_stop(|| with_app(App::server_stop));
    ui.on_open_browser(|| with_app(|a| {
        let _ = open::that(&a.url);
    }));
    ui.on_toggle_log(|| with_app(|a| {
        let ui = a.ui();
        ui.set_show_log(!ui.get_show_log());
        a.tick();
    }));

    ui.set_chat_items(ModelRc::from(app.borrow().items.clone()));
    ui.on_chat_new(|| with_app(App::chat_new));
    ui.on_chat_open(|id| with_app(|a| a.chat_open(&id)));
    ui.on_chat_delete(|id| with_app(|a| a.chat_delete(&id)));
    ui.on_chat_send(|t| with_app(|a| a.chat_send(t.to_string())));
    ui.on_chat_stop(|| with_app(App::chat_stop));
    ui.on_chat_approve(|ok| with_app(|a| a.chat_approve(ok)));
    ui.on_chat_folder(|| {
        let Some(dir) = rfd::FileDialog::new().set_title(t("Agent working folder", "Рабочая папка агента")).pick_folder() else { return };
        with_app(|a| a.chat_set_folder(Some(dir)));
    });
    ui.on_chat_folder_clear(|| with_app(|a| a.chat_set_folder(None)));
    ui.on_chat_rename(|id, t| with_app(|a| a.chat_rename(&id, &t)));
    ui.on_chat_web(|| with_app(|a| {
        a.cfg.flag_web = !a.cfg.flag_web;
        a.save();
        a.chat_header();
    }));

    ui.on_p_select(|i| with_app(|a| a.p_select(i as usize)));
    ui.on_p_save(|| with_app(App::p_save));
    ui.on_p_new(|| with_app(App::p_new));
    ui.on_p_copy(|| with_app(App::p_copy));
    ui.on_p_delete(|| with_app(App::p_delete));
    ui.on_p_model(|i| with_app(|a| a.p_model(i as usize)));
    ui.on_chat_project(|i| with_app(|a| a.chat_project(i as usize)));
    ui.on_project_new(|| with_app(App::project_new));
    ui.on_project_select(|i| with_app(|a| {
        a.project_sel = i as usize;
        a.refresh_projects();
    }));
    ui.on_project_save(|| with_app(App::project_save));
    ui.on_project_delete(|| with_app(App::project_delete));
    ui.on_project_chat(|| with_app(App::project_chat));
    ui.on_project_folder(|| {
        let Some(dir) = rfd::FileDialog::new().set_title(t("Project folder", "Папка проекта")).pick_folder() else { return };
        with_app(|a| a.project_folder(Some(dir)));
    });
    ui.on_project_folder_clear(|| with_app(|a| a.project_folder(None)));

    ui.on_set(|k, v| with_app(|a| a.set(&k, &v)));
    ui.on_browse_llama(|| {
        let Some(dir) = rfd::FileDialog::new().set_title(t("Folder with llama-server.exe", "Папка с llama-server.exe")).pick_folder() else { return };
        with_app(|a| {
            a.cfg.llama = dir;
            a.save();
            a.fill_settings();
        });
    });
    ui.on_open_config(|| with_app(|a| {
        if let Some(dir) = a.store.path().parent() {
            let _ = open::that(dir);
        }
    }));

    ui.set_server_text(t("Server not running", "Сервер не запущен").into());
    {
        let mut a = app.borrow_mut();
        a.rescan();
        a.chat_header();
        a.metas = a.chats.list();
        a.refresh_chats();
        a.refresh_projects();
        a.refresh_presets();
        a.fill_settings();
    }

    let ticker = Timer::default();
    ticker.start(TimerMode::Repeated, Duration::from_millis(1000), || with_app(App::tick));

    let tele = Timer::default();
    let mut gpu = gpu::Gpu::open();
    let rt_tele = rt.clone();
    let mut n = 0u32;
    let mut poll = move || {
        n = n.wrapping_add(1);
        let minimized = with_app_ret(|a| a.ui().window().is_minimized()).unwrap_or(false);
        if minimized && n > 1 {
            return;
        }
        let (ram_total, ram_used) = ram();
        match &mut gpu {
            Some(g) => {
                let mem = g.used().map(|u| (u, g.total));
                let name = (n == 1).then(|| g.name.clone());
                with_app(|a| a.set_hw(ram_used, ram_total, mem, name));
            }
            None => {
                with_app(|a| a.set_hw(ram_used, ram_total, None, None));
                if n % 5 == 1 {
                    rt_tele.spawn(async move {
                        if let Ok(g) = telemetry::nvidia_smi(None).await {
                            let mib = 1024 * 1024;
                            let mem = Some((g.vram_used_mib.unwrap_or(0) * mib, g.vram_total_mib.unwrap_or(0) * mib));
                            post(move |a| a.set_hw(ram_used, ram_total, mem, g.gpu_name));
                        }
                    });
                }
            }
        }
    };
    poll();
    tele.start(TimerMode::Repeated, Duration::from_secs(2), poll);

    ui.run()?;

    let slot = app.borrow().server.clone();
    rt.block_on(async move {
        if let Some(mut server) = slot.lock().await.take() {
            let _ = server.stop().await;
        }
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn markdown_table_becomes_aligned_block() {
        let segs = segments("Итог:\n| Модель | VRAM |\n|---|---|\n| **qwen3 4b** | 3 ГБ |\n| deepseek | 10 ГБ |\nКонец");
        assert_eq!(segs.len(), 3);
        assert!(segs[1].code);
        let rule = "─".repeat(15);
        assert_eq!(segs[1].text.as_str(), format!("Модель    VRAM\n{rule}\nqwen3 4b  3 ГБ\ndeepseek  10 ГБ"));
        assert_eq!(segs[2].text.as_str(), "Конец");
    }

    #[test]
    fn single_pipe_line_stays_text() {
        let segs = segments("a | b\n| только одна");
        assert_eq!(segs.len(), 1);
        assert!(!segs[0].code);
    }
}
