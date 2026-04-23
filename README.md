# chat-res

Standalone extraction of the `chat-res.py` Responses API chatbot.

## What is included

- `chat-res.py`: entrypoint for the chatbot
- `chat_base.py`: shared CLI/chat runtime
- `mcp_*.py`: optional MCP client support
- `openai_models.py`: local model metadata
- `chat_config.json`, `mcp_config.json`, `prompts.json`: runtime configuration

## What changed from the parent repo

- The extracted project no longer depends on the missing local callback tool implementations from the original repo.
- Built-in tool support is intentionally minimal by default. MCP tools still work when configured.
- The default conversation file is empty.

## Requirements

- Python 3.11+
- `OPENAI_API_KEY` set in your environment

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run

```powershell
python .\chat-res.py
```

Or send a one-off prompt:

```powershell
python .\chat-res.py "Explain how the Responses API streams tool calls."
```

## Notes

- `chat_config.json` controls the default model and conversation file behavior.
- `mcp_config.json` is empty by default. Add servers there if you want MCP tool support.
- The chatbot uses the OpenAI Responses API, so the installed `openai` package must be a recent 1.x release.
