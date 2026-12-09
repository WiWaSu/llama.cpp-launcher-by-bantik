use std::path::PathBuf;
use anyhow::Result;
use clap::{Parser, Subcommand};
use llm_core::{config::ConfigStore, models::{filter_models, ModelScanner}};

#[derive(Parser)] #[command(version, about = "Headless llama.cpp launcher tools")]
struct Cli { #[arg(long)] config: Option<PathBuf>, #[command(subcommand)] command: Command }
#[derive(Subcommand)] enum Command { Scan { #[arg(default_value = "")] query: String }, DetectFolders, ValidateConfig }
#[tokio::main] async fn main() -> Result<()> {
    let cli = Cli::parse(); let path = match cli.config { Some(p) => p, None => std::env::current_exe()?.with_file_name("llm.json") };
    let store = ConfigStore::new(path); let mut config = store.load_or_default()?;
    match cli.command {
        Command::Scan { query } => { let scanner = ModelScanner::new(store.path().with_file_name("llm-cache.json"))?; let models = scanner.scan(&config)?; for model in filter_models(&models, &query) { println!("{}\t{}\t{}", model.name, model.size, model.path.display()); } }
        Command::DetectFolders => { let added = llm_core::models::auto_import_detected_folders(&mut config); for folder in added { println!("{:?}\t{}", folder.kind, folder.path.display()); } store.save(&config)?; }
        Command::ValidateConfig => { config.normalize(); store.save(&config)?; println!("configuration OK: {}", store.path().display()); }
    }
    Ok(())
}
