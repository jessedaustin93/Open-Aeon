"""open-aeon CLI — entry point for the integrated Open Aeon system.

Commands:
  open-aeon init     Initialize workspace (create dirs, write .env.template)
  open-aeon chat     Interactive chat using Aeon's terminal app
  open-aeon ask      One-shot query through OJ agent routing
  open-aeon status   Show memory counts and LLM/engine config
  open-aeon ingest   Store text (from arg, file, or stdin) into Aeon memory
  open-aeon search   Search Aeon memory
  open-aeon tick     Run one Orchestrator maintenance cycle
  open-aeon runner   Start Aeon background runner in the foreground
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import click

from .config import UnifiedConfig


@click.group()
@click.option(
    "--base-path",
    default=".",
    show_default=True,
    help="Workspace root (memory/ and vault/ live here).",
)
@click.option("--verbose", is_flag=True, help="Enable verbose output.")
@click.pass_context
def cli(ctx: click.Context, base_path: str, verbose: bool) -> None:
    """Open Aeon — Open Jarvis agent framework with Aeon V1 persistent memory."""
    ctx.ensure_object(dict)
    ctx.obj["base_path"] = Path(base_path).resolve()
    ctx.obj["verbose"] = verbose


@cli.command()
@click.pass_context
def init(ctx: click.Context) -> None:
    """Initialize a new Open Aeon workspace."""
    base_path: Path = ctx.obj["base_path"]
    config = UnifiedConfig.from_env(base_path=base_path)
    aeon_config = config.to_aeon_config()
    aeon_config.ensure_dirs()

    env_template = base_path / ".env.template"
    if not env_template.exists():
        _write_env_template(env_template)
        click.echo(f"Created {env_template}")

    click.echo(f"Open Aeon workspace initialized at {base_path}")
    click.echo(f"  memory/  →  {aeon_config.memory_path}")
    click.echo(f"  vault/   →  {aeon_config.vault_path}")
    click.echo("")
    click.echo("Next: copy .env.template → .env and fill in your LLM settings.")


@cli.command()
@click.pass_context
def chat(ctx: click.Context) -> None:
    """Start an interactive chat session (uses Aeon's terminal app)."""
    base_path: Path = ctx.obj["base_path"]
    config = UnifiedConfig.from_env(base_path=base_path)
    aeon_config = config.to_aeon_config()

    from aeon_v1.chat_cli import main as aeon_chat_main
    sys.argv = ["aeon-chat"]
    aeon_chat_main()


@cli.command()
@click.argument("query")
@click.option(
    "--agent",
    default="aeon_orchestrator",
    show_default=True,
    help="OJ agent key (aeon_orchestrator, simple, react, …).",
)
@click.option(
    "--task-type",
    default="chat",
    show_default=True,
    help="LLM routing hint: chat | research | code_act | agent | reflect",
)
@click.pass_context
def ask(ctx: click.Context, query: str, agent: str, task_type: str) -> None:
    """Send a one-shot query through OJ agent routing with Aeon memory."""
    from .system import OpenAeonSystem

    base_path: Path = ctx.obj["base_path"]
    config = UnifiedConfig.from_env(base_path=base_path)
    with OpenAeonSystem(config) as system:
        response = system.ask(query, agent=agent, task_type=task_type)
        click.echo(response)


@cli.command()
@click.pass_context
def status(ctx: click.Context) -> None:
    """Show system status: memory counts, LLM config, OJ engine."""
    import json
    from .bridge.memory_backend import AeonMemoryBackend

    base_path: Path = ctx.obj["base_path"]
    config = UnifiedConfig.from_env(base_path=base_path)
    aeon_config = config.to_aeon_config()
    backend = AeonMemoryBackend(aeon_config)
    out = {
        "base_path": str(base_path),
        "memory": backend.stats(),
        "llm": {
            "local_enabled": config.local_llm_enabled,
            "local_base_url": config.local_llm_base_url,
            "local_chat_model": config.local_chat_model,
            "cloud_enabled": config.cloud_escalation_enabled,
            "cloud_model": config.cloud_model,
            "cloud_threshold_tokens": config.cloud_escalation_threshold_tokens,
        },
        "jarvis_engine": config.jarvis_engine_key,
    }
    click.echo(json.dumps(out, indent=2))


@cli.command()
@click.argument("text", required=False)
@click.option("--file", "input_file", type=click.Path(), help="File path to ingest.")
@click.option("--source", default="open-aeon-ingest", show_default=True, help="Memory source label.")
@click.pass_context
def ingest(ctx: click.Context, text: Optional[str], input_file: Optional[str], source: str) -> None:
    """Ingest text or a file into Aeon's memory layers."""
    from .system import OpenAeonSystem

    base_path: Path = ctx.obj["base_path"]

    if input_file:
        content = Path(input_file).read_text(encoding="utf-8")
    elif text:
        content = text
    else:
        content = sys.stdin.read()

    if not content.strip():
        click.echo("Nothing to ingest.", err=True)
        sys.exit(1)

    config = UnifiedConfig.from_env(base_path=base_path)
    system = OpenAeonSystem(config)
    result = system.ingest(content, source=source)

    raw_id = (result.get("raw") or {}).get("id", "?")
    click.echo(f"Stored raw/{raw_id}")
    if result.get("episodic"):
        click.echo(f"  → promoted to episodic/{result['episodic']['id']}")
    if result.get("semantic"):
        click.echo(f"  → promoted to semantic/{result['semantic']['id']}")


@cli.command()
@click.argument("query")
@click.option("--top-k", default=5, show_default=True, help="Number of results to return.")
@click.pass_context
def search(ctx: click.Context, query: str, top_k: int) -> None:
    """Search Aeon memory and print matching results."""
    from .bridge.memory_backend import AeonMemoryBackend

    base_path: Path = ctx.obj["base_path"]
    config = UnifiedConfig.from_env(base_path=base_path)
    backend = AeonMemoryBackend(config.to_aeon_config())
    results = backend.retrieve(query, top_k=top_k)

    if not results:
        click.echo("No results found.")
        return

    for r in results:
        mtype = r.metadata.get("type", "memory")
        click.echo(f"[{mtype}] score={r.score:.2f}  {r.content[:120]}")


@cli.command()
@click.pass_context
def tick(ctx: click.Context) -> None:
    """Run one Aeon Orchestrator maintenance cycle (reflection, consolidation, …)."""
    import json
    from .system import OpenAeonSystem

    base_path: Path = ctx.obj["base_path"]
    config = UnifiedConfig.from_env(base_path=base_path)
    system = OpenAeonSystem(config)
    summary = system.tick()
    click.echo(json.dumps(summary, indent=2, default=str))


@cli.command()
@click.option("--poll-seconds", default=5.0, show_default=True)
@click.pass_context
def runner(ctx: click.Context, poll_seconds: float) -> None:
    """Run Aeon's background maintenance loop in the foreground (Ctrl+C to stop)."""
    from aeon_v1.runner import run_forever

    base_path: Path = ctx.obj["base_path"]
    config = UnifiedConfig.from_env(base_path=base_path)
    aeon_config = config.to_aeon_config()
    click.echo(f"Starting Aeon runner at {base_path}  (poll={poll_seconds}s)  Ctrl+C to stop.")
    try:
        run_forever(config=aeon_config, poll_seconds=poll_seconds)
    except KeyboardInterrupt:
        click.echo("\nRunner stopped.")


def _write_env_template(path: Path) -> None:
    path.write_text(
        """\
# Open Aeon — environment configuration
# Copy this file to .env and fill in your values.

# ── Aeon V1: local LM Studio ────────────────────────────────────────────────
AEON_V1_LLM=1
AEON_V1_LLM_BASE_URL=http://localhost:1234/v1
AEON_V1_LLM_CHAT_MODEL=your-fast-chat-model-id
AEON_V1_LLM_MODEL=your-general-model-id
AEON_V1_LLM_DEEP_MODEL=your-deep-reasoning-model-id
AEON_V1_LLM_SEARCH_MODEL=your-memory-search-model-id
AEON_V1_LLM_MAX_TOKENS=700
AEON_V1_LLM_TIMEOUT=120
AEON_V1_LLM_CHAT_TIMEOUT=35

# ── Open Aeon ────────────────────────────────────────────────────────────────
# Workspace root — memory/ and vault/ are created here
OPEN_AEON_BASE_PATH=.

# OJ inference engine: "ollama" (local) or "cloud"
OPEN_AEON_ENGINE=ollama

# Cloud escalation — set to 1 and provide an API key to enable
OPEN_AEON_CLOUD_ENABLED=0
OPEN_AEON_CLOUD_MODEL=claude-sonnet-4-6

# ── Cloud API keys (only needed if OPEN_AEON_CLOUD_ENABLED=1) ───────────────
# ANTHROPIC_API_KEY=sk-ant-...
# OPENAI_API_KEY=sk-...
""",
        encoding="utf-8",
    )


def main() -> None:
    cli()


if __name__ == "__main__":
    main()
