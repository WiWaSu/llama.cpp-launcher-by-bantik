# llm-launcher

[Русский](README.ru.md)

A terminal launcher for local models on llama.cpp for Windows. One PowerShell script: it lists the `.gguf` files from your folders, estimates whether a model fits in VRAM, starts a chat or a server, and includes a simple agent with file access.

Ollama is not required, but its model store is read directly: add Ollama's `models` folder and its models show up in the list without starting Ollama.

The interface is in Russian.

## Requirements

- Windows 10/11
- PowerShell 7 (`winget install Microsoft.PowerShell`)
- llama.cpp: `winget install llama.cpp` or a folder with a build (`llama-server.exe`, `llama-cli.exe`). Set the build path in the `llama` field of `llm.json`; otherwise the launcher looks in PATH and in winget packages.
- Optional: `nvidia-smi` for the GPU monitor.

`install.bat` installs PowerShell 7 and llama.cpp through winget, skipping what is already installed.

## Running

```
llm.cmd
```

On first run the folders screen opens: add the folder with your models. Settings are saved to `llm.json` next to the script.

## Keys

| Key | Action |
|---|---|
| Enter / → | chat in the console (`llama-cli`) |
| S | start the server (`llama-server`, web UI and OpenAI API) |
| O | open the server in a browser |
| X | stop the server |
| A | agent (needs a running server) |
| C / Tab | settings |
| P | argument presets |
| F | model folders |
| / | search by name |
| Shift+↑↓ | move a model in the list |
| R | rescan folders |
| K | kill leftover llama processes from earlier runs |
| Q | quit |

## The model list

The launcher reads each model's GGUF header: architecture, parameter count, quantization, max context, layer count. From that it estimates the KV cache size at the chosen context, and a bar shows whether the model plus cache fits in free VRAM (with a 1 GB margin).

## Settings

- **Context**: `-c`; 0 means the llama.cpp default.
- **GPU layers**: `-ngl`; "by memory" lets llama.cpp decide, 999 puts everything on the GPU.
- **Temperature, flash attention, threads, port**: the matching flags.
- **Extra arguments**: any string, appended to the command.
- **Jinja**: `--jinja`; tool calls, and so the agent, don't work without it.
- **CPU MoE**: `--cpu-moe`; MoE experts go to system RAM.
- **Disable reasoning**: `--reasoning off` for models that use `<think>`.
- **Compress KV cache**: `-ctk q8_0 -ctv q8_0`; the cache takes half the memory. Turns on flash attention, since llama.cpp rejects this cache type without it.
- **Strip `<think>`**: removes the model's reasoning from agent replies.

## Presets

A preset is a named argument string. It's appended at the end of the command, and in llama.cpp a repeated flag overrides the earlier one, so a preset wins over settings. Space enables a preset, Enter edits, A creates, Del removes.

Qwen3 8B fully on the GPU:

```
-ngl auto -c 16384 -fa on -ctk q8_0 -ctv q8_0 --temp 0.7 --top-p 0.8 --top-k 20 --min-p 0
```

Qwen3 30B-A3B (MoE) when the whole model doesn't fit in VRAM:

```
-ngl all --n-cpu-moe 42 -c 16384 -fa on -ctk q8_0 -ctv q8_0 --temp 0.7 --top-p 0.8 --top-k 20 --min-p 0 --repeat-penalty 1.05
```

`-ngl all` puts everything on the GPU, and `--n-cpu-moe N` moves the experts of the first N layers to RAM. Attention and shared weights stay on the GPU, and those are used for every token, so speed drops less than with regular layer offload. Lower N means more VRAM used and faster generation. Tune it for your card: lower N until the server stops failing with out-of-memory.

## Agent

The agent works through the server using OpenAI API tool calls. On start you pick a sandbox folder; the agent can't go outside it. Tools:

- `list_dir`: list files
- `read_file`: read a file
- `write_file`: write a file
- `run_file`: run a `.py` or `.ps1` from the sandbox

Before each script run the launcher asks whether to run that file and waits for `y`. The sandbox only limits read and write paths. A script you run has your permissions and can do anything, so open the file and check what the agent wrote first.

Agent chat commands: `/clear` clears history, `/folder` changes the sandbox, `/exit` quits.

Models from the Ollama store have no chat template inside the GGUF, and without it llama.cpp can't parse tool calls. For Qwen models the launcher substitutes `templates/qwen.jinja` automatically. For other architectures pass a template with `--chat-template-file` in extra arguments.

## Behavior

- The server runs in the background and dies with the launcher window, even if you close it with the X button.
- If the port is busy, the server won't start and the launcher tells you.
- Ctrl+C doesn't close the launcher.
- The server log goes to `server.log`, the model header cache to `llm-cache.json`.

## Files

- `llm.ps1`: the whole launcher
- `llm.cmd`: starts it with PowerShell 7
- `install.bat`: installs PowerShell 7 and llama.cpp
- `templates/qwen.jinja`: Qwen chat template with tool support

## License

MIT
