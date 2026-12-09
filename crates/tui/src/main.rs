use std::{io, panic, path::PathBuf, time::Duration};
use anyhow::Result;
use clap::Parser;
use crossterm::{event::{self, Event, KeyCode, KeyModifiers}, execute, terminal::{disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen}};
use ratatui::{backend::CrosstermBackend, layout::{Constraint, Direction, Layout}, style::{Color, Modifier, Style}, widgets::{Block, Borders, List, ListItem, ListState, Paragraph}, Terminal};
use llm_core::{config::ConfigStore, models::ModelScanner};

#[derive(Parser)] #[command(version, about = "Windows llama.cpp TUI launcher")]
struct Cli { #[arg(long)] config: Option<PathBuf>, #[arg(long)] folder: Option<PathBuf> }
struct TerminalGuard;
impl TerminalGuard { fn enter() -> Result<Self> { enable_raw_mode()?; execute!(io::stdout(), EnterAlternateScreen)?; Ok(Self) } }
impl Drop for TerminalGuard { fn drop(&mut self) { let _ = disable_raw_mode(); let _ = execute!(io::stdout(), LeaveAlternateScreen); } }

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    let exe = std::env::current_exe()?;
    let cfg_path = cli.config.unwrap_or_else(|| exe.with_file_name("llm.json"));
    let store = ConfigStore::new(cfg_path); let mut config = store.load_or_default()?;
    if let Some(folder) = cli.folder { config.add_folder(folder); store.save(&config)?; }
    let cache = store.path().with_file_name("llm-cache.json");
    let scanner = ModelScanner::new(cache)?;
    let mut models = scanner.scan(&config)?;
    let _guard = TerminalGuard::enter()?;
    panic::set_hook(Box::new(|_| { let _ = disable_raw_mode(); let _ = execute!(io::stdout(), LeaveAlternateScreen); }));
    let backend = CrosstermBackend::new(io::stdout()); let mut terminal = Terminal::new(backend)?;
    let mut selected = 0usize; let mut message = String::from("↑↓ выбор · R пересканировать · F добавить папку через конфиг · Q выход");
    loop {
        terminal.draw(|frame| {
            let chunks = Layout::default().direction(Direction::Vertical).constraints([Constraint::Length(3), Constraint::Min(5), Constraint::Length(3)]).split(frame.area());
            let title = Paragraph::new(" llama.cpp launcher · Rust / Windows ").style(Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD)).block(Block::default().borders(Borders::ALL).title("LLM Launcher")); frame.render_widget(title, chunks[0]);
            let items: Vec<ListItem> = models.iter().map(|m| ListItem::new(format!("{}   {:.1} GiB   {}", m.name, m.size_gib(), m.quant.as_deref().unwrap_or("unknown")))).collect();
            let list = List::new(items).block(Block::default().borders(Borders::ALL).title(format!("Models ({})", models.len()))).highlight_style(Style::default().bg(Color::DarkGray).fg(Color::White).add_modifier(Modifier::BOLD));
            let mut state = ListState::default(); if !models.is_empty() { state.select(Some(selected.min(models.len()-1))); } frame.render_stateful_widget(list, chunks[1], &mut state);
            frame.render_widget(Paragraph::new(message.as_str()).block(Block::default().borders(Borders::ALL).title("Status")), chunks[2]);
        })?;
        if event::poll(Duration::from_millis(100))? { if let Event::Key(key) = event::read()? {
            match (key.code, key.modifiers) {
                (KeyCode::Char('q'), _) | (KeyCode::Esc, _) => break,
                (KeyCode::Down, _) => { if !models.is_empty() { selected = (selected + 1).min(models.len()-1); } },
                (KeyCode::Up, _) => { selected = selected.saturating_sub(1); },
                (KeyCode::Char('r'), _) => match scanner.scan(&config) { Ok(found) => { models = found; selected = selected.min(models.len().saturating_sub(1)); message = format!("Найдено моделей: {}", models.len()); }, Err(e) => message = format!("Ошибка сканирования: {e:#}") },
                (KeyCode::Char('s'), _) => message = "Запуск сервера подключается через llm-core; проверь путь llama-server.exe и параметры модели.".into(),
                (KeyCode::Char('c'), KeyModifiers::CONTROL) => break,
                _ => {}
            }
        }}
    }
    Ok(())
}
