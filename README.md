# Wairu

**Agentic CLI for the Darwin Cognitive Cycle**

Wairu is a command-line interface for interacting with AI agents powered by llmcore's Darwin cognitive cycle. It provides both interactive REPL mode for conversational assistance and autonomous "fly" mode for goal-driven execution.

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Features

- **Interactive REPL Mode** (`wairu run`): Natural conversation with an AI agent using the Darwin cognitive cycle
- **Autonomous Mode** (`wairu fly`): Goal-driven autonomous execution with resource constraints
- **Goal Management** (`wairu goal`): Set, track, and manage goals for autonomous operation
- **Rich TUI**: Beautiful terminal interface with progress indicators and formatted output
- **Session Persistence**: Save and restore conversation sessions
- **Plugin Architecture**: Extensible via plugins for custom tools and commands

## Installation

```bash
# From source (development)
pip install -e .

# With llmcore (required)
pip install llmcore>=0.30.0
```

## Quick Start

### Interactive Mode

Start an interactive REPL session:

```bash
wairu run
```

Or with specific provider/model:

```bash
wairu run --provider anthropic --model claude-sonnet-4-20250514
```

### Autonomous Mode

Run an autonomous agent with a goal:

```bash
wairu fly "Research and summarize recent AI developments"
```

With resource constraints:

```bash
wairu fly "Analyze the codebase and suggest improvements" \
    --max-iterations 20 \
    --max-cost 5.0 \
    --max-hours 2.0
```

Dry run (plan only, no execution):

```bash
wairu fly "Refactor the test suite" --dry-run
```

### Goal Management

```bash
# List active goals
wairu goal list

# Set a new primary goal
wairu goal set "Complete the quarterly report"

# Show detailed progress
wairu goal progress

# Clear all goals
wairu goal clear
```

### System Status

```bash
wairu status           # Basic status
wairu status --verbose # Detailed status
```

## REPL Commands

When in interactive mode, use these slash commands:

| Command | Aliases | Description |
|---------|---------|-------------|
| `/help` | `/h`, `/?` | Show help |
| `/quit` | `/exit`, `/q` | Exit REPL |
| `/goal [text]` | `/g` | Show or set goal |
| `/status` | `/s` | Show session status |
| `/clear` | `/cls` | Clear screen |
| `/history` | | Show command history |
| `/session` | | Show session info |
| `/save` | | Save current session |
| `/model [name]` | | Show or change model |

## Configuration

Wairu uses a TOML configuration file. Default location: `~/.config/wairu/config.toml`

```toml
[wairu]
provider = "anthropic"
model = "claude-sonnet-4-20250514"
tui_enabled = true

[wairu.autonomous]
execution_engine = "lite"
warm_up = false
max_iterations = 10
max_cost_usd = 10.0
max_hours = 24.0

[wairu.session]
data_dir = "~/.local/share/wairu"
auto_save = true
```

Environment variables:

```bash
export WAIRU_CONFIG=/path/to/config.toml
export ANTHROPIC_API_KEY=your-key
export OPENAI_API_KEY=your-key
```

## Architecture

Wairu is a thin CLI wrapper around llmcore's cognitive infrastructure:

```
┌─────────────────────────────────────────────────────┐
│                     Wairu CLI                       │
├─────────────────────────────────────────────────────┤
│  ┌──────────┐  ┌──────────┐  ┌──────────────────┐  │
│  │   run    │  │   fly    │  │ goal / status    │  │
│  │  (REPL)  │  │  (Auto)  │  │   (Mgmt)         │  │
│  └────┬─────┘  └────┬─────┘  └────────┬─────────┘  │
│       │             │                  │            │
│  ┌────┴─────────────┴──────────────────┴─────┐     │
│  │           Session Manager                  │     │
│  └────────────────────┬──────────────────────┘     │
└───────────────────────┼─────────────────────────────┘
                        │
┌───────────────────────┼─────────────────────────────┐
│                    llmcore                          │
├───────────────────────┼─────────────────────────────┤
│  ┌────────────────────┴────────────────────────┐   │
│  │         Darwin Cognitive Cycle              │   │
│  │  PERCEIVE→PLAN→THINK→VALIDATE→ACT→         │   │
│  │  OBSERVE→REFLECT→UPDATE                     │   │
│  └─────────────────────────────────────────────┘   │
│                                                     │
│  ┌─────────────┐  ┌─────────────┐  ┌───────────┐   │
│  │  Providers  │  │   Storage   │  │   Goals   │   │
│  └─────────────┘  └─────────────┘  └───────────┘   │
└─────────────────────────────────────────────────────┘
```

## Development

```bash
# Clone and setup
git clone https://github.com/your-org/wairu.git
cd wairu
python -m venv .venv
source .venv/bin/activate

# Install with dev dependencies
pip install -e ".[dev]"

# Run tests
pytest tests/

# Run with coverage
pytest tests/ --cov=wairu --cov-report=html

# Type checking
mypy src/wairu

# Linting
ruff check src/wairu
```

## Project Structure

```
wairu/
├── src/wairu/
│   ├── __init__.py          # Package version
│   ├── exceptions.py        # Exception hierarchy
│   ├── cli/
│   │   ├── main.py          # CLI entry point
│   │   └── commands/        # CLI commands
│   ├── repl/
│   │   ├── session.py       # REPL session manager
│   │   └── commands.py      # REPL command handlers
│   ├── tui/
│   │   └── components.py    # Rich UI components
│   ├── sessions/
│   │   └── manager.py       # Session management
│   ├── plugins/
│   │   └── base.py          # Plugin base classes
│   └── daemon/              # (Phase 5: Background daemon)
└── tests/
    ├── unit/
    └── integration/
```

## Requirements

- Python 3.11+
- llmcore >= 0.30.0
- typer >= 0.12.0
- rich >= 13.0.0
- prompt_toolkit >= 3.0.0

## License

MIT License - see [LICENSE](LICENSE) for details.

## See Also

- [llmcore](https://github.com/your-org/llmcore) - Core LLM infrastructure
- [UNIFIED_ECOSYSTEM_SPECIFICATION.md](docs/UNIFIED_ECOSYSTEM_SPECIFICATION.md) - Full system specification
