# Open Aeon

Open Jarvis agent framework with Aeon V1 as the memory and reasoning brain.

## What this is

Open Aeon combines two open-source systems:

- **[Open Jarvis](https://github.com/open-jarvis/OpenJarvis)** — a local-first AI agent framework with composable inference backends (Ollama, OpenAI, Anthropic, Gemini, LiteLLM), a skills system, and eight built-in agent types.
- **[Aeon V1](https://github.com/jessedaustin93/aeon-v1)** — a local-first AI memory system with layered persistence (raw → episodic → semantic → reflections → consolidations), Obsidian vault sync, and a background maintenance loop.

The result: Open Jarvis's agent routing, cloud escalation, and skills system — all backed by Aeon's persistent, structured, local-first memory.

## Architecture

```
┌────────────────────────────────────────────────────┐
│  open-aeon CLI  /  OpenAeonSystem                  │
├──────────────────────────┬─────────────────────────┤
│  Open Jarvis             │  Aeon V1                │
│  ─ Jarvis.ask()          │  ─ MemoryStore          │
│  ─ AgentRegistry         │  ─ Orchestrator.tick()  │
│  ─ OllamaEngine          │  ─ ingest / search      │
│  ─ CloudEngine           │  ─ background runner    │
└──────────┬───────────────┴─────────────┬───────────┘
           │  src/open_aeon/bridge/      │
           │  memory_backend.py  ────────┘  AeonMemoryBackend
           │  llm_router.py                 HybridLLMRouter
           │  orchestrator_agent.py         AeonOrchestratorAgent
```

**Memory flow**: All OJ memory reads and writes go through `AeonMemoryBackend`, registered as the `"aeon"` backend in OJ's `MemoryRegistry`. This means every OJ agent automatically queries Aeon's persistent memory layers.

**LLM routing**: `HybridLLMRouter` keeps simple tasks local (Aeon → LM Studio / Ollama) and escalates complex tasks to cloud models (OpenAI, Anthropic) via OJ's `CloudEngine`. Cloud escalation is **off by default**.

## Quick Start

```bash
# Install (requires uv)
uv sync

# Or with cloud LLM support:
uv sync --extra full

# Initialize workspace
open-aeon init

# Configure LLM connections
cp .env.template .env
# Edit .env with your LM Studio URL and model names

# Interactive chat
open-aeon chat

# One-shot query through OJ agent routing
open-aeon ask "What do I know about my current projects?"

# Show memory counts and system config
open-aeon status
```

## CLI Commands

| Command | Description |
|---|---|
| `open-aeon init` | Create workspace dirs and `.env.template` |
| `open-aeon chat` | Interactive chat session |
| `open-aeon ask <query>` | One-shot query with `--agent` and `--task-type` options |
| `open-aeon status` | Memory counts, LLM config, engine info |
| `open-aeon ingest [text]` | Store text (arg, `--file`, or stdin) into memory |
| `open-aeon search <query>` | Search memory with `--top-k` |
| `open-aeon tick` | Run one Orchestrator maintenance cycle |
| `open-aeon runner` | Start background maintenance loop in foreground |

## Configuration

Key environment variables (see `.env.template` for full list):

| Variable | Default | Purpose |
|---|---|---|
| `AEON_V1_LLM` | `0` | Enable local LM Studio connection |
| `AEON_V1_LLM_BASE_URL` | `http://localhost:1234/v1` | LM Studio server URL |
| `AEON_V1_LLM_CHAT_MODEL` | `local-model` | Model for chat turns |
| `OPEN_AEON_CLOUD_ENABLED` | `0` | Enable cloud LLM escalation |
| `OPEN_AEON_CLOUD_MODEL` | `claude-sonnet-4-6` | Cloud model for complex tasks |
| `OPEN_AEON_ENGINE` | `ollama` | OJ inference engine |
| `ANTHROPIC_API_KEY` | — | Required if cloud enabled |

## Programmatic Use

```python
from open_aeon import OpenAeonSystem

with OpenAeonSystem.from_env() as system:
    # Query through OJ agents with Aeon memory
    response = system.ask("What do I know about my goals?")

    # Ingest text directly
    system.ingest("Started new project: Open Aeon integration")

    # Search memory
    results = system.search("project goals", top_k=5)

    # Run one maintenance cycle
    tick_summary = system.tick()
```

## Project Structure

```
open-aeon/
├── src/open_aeon/
│   ├── config.py               # UnifiedConfig — merges both systems' settings
│   ├── system.py               # OpenAeonSystem — main bootstrap class
│   ├── cli.py                  # open-aeon CLI commands
│   └── bridge/
│       ├── memory_backend.py   # AeonMemoryBackend → OJ MemoryRegistry["aeon"]
│       ├── llm_router.py       # HybridLLMRouter — local-first, cloud escalation
│       └── orchestrator_agent.py  # AeonOrchestratorAgent → OJ AgentRegistry
├── tests/
├── memory/                     # gitignored — Aeon JSON memory store
├── vault/                      # gitignored — Obsidian vault mirror
└── .env.template
```

## Phase 1 Scope

This release delivers the integration framework:

- `open-aeon` CLI with all commands
- `AeonMemoryBackend` wired into OJ's `MemoryRegistry` as `"aeon"`
- `AeonOrchestratorAgent` registered in OJ's `AgentRegistry` as `"aeon_orchestrator"`
- `HybridLLMRouter` for local-first LLM calls with optional cloud escalation
- `UnifiedConfig` merging Aeon's and OJ's environment variables

Phase 2 will add: OJ skills mapped to Aeon tools, FAISS/ColBERT search on top of Aeon's JSON store, OJ learning loops fed by Aeon's reflection and consolidation outputs.
