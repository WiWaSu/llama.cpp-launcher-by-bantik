# LLM Launcher

[Русский](README.ru.md)

Windows app for local GGUF models on llama.cpp: model list with a VRAM fit estimate, llama-server presets, and a chat with an agent that works in a folder and reads the web.

English by default, Russian in Settings.

## Download

[Releases](../../releases): `LLM-Launcher-windows-x64.zip`.

| File | What it is |
|---|---|
| `llm-gui.exe` | the app |
| `llm-launcher.exe` | terminal UI |
| `llm-cli.exe` | model scan and config check |
| `templates/` | chat templates for llama-server |

## Requirements

- Windows 10/11 x64
- llama.cpp: `winget install llama.cpp`, or a folder with `llama-server.exe` set in Settings

## Models

Add folders on the Models page. Read without extra setup:

- `.gguf` files, including split models
- the Ollama `models` folder (Ollama does not need to run)
- LM Studio folders

Dot colors: green fits in VRAM, yellow VRAM + RAM, red won't fit.

## Chat and agent

The model starts on the first message. If another model is running, the server restarts with the chosen one.

- **Folder**: the agent gets `list_dir`, `read_file`, `write_file`, `run_file`. Paths outside the folder are rejected. `run_file` runs `.py` and `.ps1` only after you confirm.
- **Web**: `fetch_url`. With a search key, also `web_search`: Brave API key, Tavily key (`tvly-…`) or a SearXNG URL.

Chats are saved one file each in `chats/`. Titles come from the model; rename with the pencil icon. Each chat keeps its own folder.

## Projects

A project groups chats and gives them:

- instructions, added to the system prompt of every chat in the project;
- a working folder for the agent;
- memory: the model saves facts with the `remember` tool, and every chat in the project reads them. The memory is a plain list on the Projects page; edit it by hand if needed.

Pick the project for a chat with the button in the input box, or start a chat from the Projects page.

## Presets

A preset is a set of llama-server arguments. Pick the model it applies to from the list; changes save as you type. `Default` is used for models without a preset.

## Files

Next to the exe:

| File | Contents |
|---|---|
| `llm.json` | settings and presets |
| `llm-cache.json` | GGUF metadata cache |
| `chats/` | chat history |
| `projects/` | project memory, one `.md` per project |
| `server.log` | llama-server log |

## Resource use

Measured on the release build: about 16 MB private memory idle, no CPU use idle, the UI uses no GPU memory (software renderer). VRAM and RAM are read through Windows performance counters, without starting `nvidia-smi`.

## Build

Rust stable, MSVC or GNU toolchain.

```powershell
cargo test --workspace
cargo build --workspace --release
```

`scripts\build.ps1` runs the tests, builds, and packs `dist\LLM-Launcher-windows-x64.zip`. Pushing a `v*` tag builds the same zip in GitHub Actions and attaches it to a release.

## CLI

```powershell
llm-cli.exe scan
llm-cli.exe scan "\qwen"
llm-cli.exe detect-folders
llm-cli.exe validate-config
```

## License

MIT
