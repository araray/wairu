# Wairu Usage Guide

Comprehensive guide for using Wairu's interactive and autonomous modes.

## Table of Contents

1. [Getting Started](#getting-started)
2. [Interactive Mode (REPL)](#interactive-mode-repl)
3. [Autonomous Mode (Fly)](#autonomous-mode-fly)
4. [Headless Mode](#headless-mode)
5. [Goal Management](#goal-management)
6. [Configuration](#configuration)
7. [Common Workflows](#common-workflows)
8. [Troubleshooting](#troubleshooting)

## Getting Started

### Prerequisites

1. Python 3.11 or later
2. llmcore >= 0.49.14 installed
3. At least one LLM provider configured (API key set)

### First Run

```bash
# Check system status
wairu status

# Start interactive mode
wairu run
```

### Provider Configuration

Set up your preferred LLM provider:

```bash
# Anthropic (Claude)
export ANTHROPIC_API_KEY=sk-ant-...

# OpenAI
export OPENAI_API_KEY=sk-...

# Google AI
export GOOGLE_API_KEY=...

# Local Ollama (no key needed)
ollama serve  # Run in separate terminal
```

## Interactive Mode (REPL)

Interactive mode provides a conversational interface powered by the Darwin cognitive cycle.

### Starting a Session

```bash
# Default settings
wairu run

# Specify provider and model
wairu run --provider anthropic --model claude-sonnet-4-20250514

# Resume previous session
wairu run --session abc123

# Disable Rich TUI (plain text mode)
wairu run --no-tui
```

### REPL Commands

All commands start with `/`:

```
/help           - Show available commands
/quit or /exit  - Exit the REPL
/status         - Show session statistics
/goal           - Show current goal
/goal <text>    - Set a new goal
/clear          - Clear the screen
/history        - Show command history
/session        - Show session details
/save           - Save current session
/model          - Show current model
/model <name>   - Change model
/model auto     - Toggle smart routing (per-turn model tiering)
```

Smart routing classifies each turn heuristically (no extra LLM call) and
runs it on the model configured for the suggested tier in
`[wairu.model_tiers]` (`fast`/`balanced`/`capable`). It is disabled by
default; enable per session with `/model auto`, per run with
`--model auto` (`wairu run`/`wairu fly`), or persistently with
`[wairu.router] enabled = true`. An explicit `--model NAME` always wins.

### Example Session

```
wairu » Hello! I need help with my Python project.

Claude: Hello! I'd be happy to help with your Python project. What are 
you working on and what specific assistance do you need?

wairu » /goal Help refactor the database module

Goal set: Help refactor the database module

wairu » Can you explain best practices for database connection pooling?

Claude: [Provides detailed explanation with Darwin cognitive cycle]

wairu » /status

Session Status
  Session ID: a1b2c3d4
  Turns: 3
  Tokens: 1,247
  Provider: anthropic
  Model: claude-sonnet-4-20250514

wairu » /save

Session saved to ~/.local/share/wairu/sessions/a1b2c3d4.json

wairu » /quit

Goodbye!
```

## Autonomous Mode (Fly)

Autonomous mode executes goals with minimal human intervention.

### Basic Usage

```bash
# Simple goal
wairu fly "Write unit tests for the utils module"

# With resource limits
wairu fly "Research competitor products" \
    --max-iterations 50 \
    --max-cost 20.0 \
    --max-hours 4.0

# Dry run (show plan without executing)
wairu fly "Refactor the entire codebase" --dry-run
```

### Resource Constraints

| Option | Default | Description |
|--------|---------|-------------|
| `--max-iterations` / `-n` | 10 | Maximum cognitive cycle iterations |
| `--max-cost` | $10.00 | Maximum spending in USD |
| `--max-hours` | 24.0 | Maximum runtime in hours |
| `--dry-run` | false | Plan only, no execution |

### Escalation Handling

When the agent encounters situations requiring human input:

```
[ESCALATION REQUIRED]
The agent needs your decision:

I found two potential approaches to solve this problem:
1. Rewrite the module from scratch (faster but loses history)
2. Incremental refactoring (safer but takes longer)

Which approach would you prefer? [1/2/skip/abort]: 
```

Options:
- `1` or `2`: Choose the specified option
- `skip`: Skip this decision, let agent choose
- `abort`: Stop autonomous execution

### Example Fly Session

```bash
$ wairu fly "Analyze the test coverage and add missing tests" --max-iterations 5

Wairu Autonomous Mode

Goal: Analyze the test coverage and add missing tests
Max iterations: 5
Max cost: $10.00
Deadline: 24 hours

Starting autonomous execution...

[Iteration 1/5] ━━━━━━━━━━━━━━━━━━━━ PERCEIVE
  Analyzing current test coverage...

[Iteration 2/5] ━━━━━━━━━━━━━━━━━━━━ PLAN
  Identified 12 functions without tests

[Iteration 3/5] ━━━━━━━━━━━━━━━━━━━━ ACT
  Creating tests for utils.py...

[Iteration 4/5] ━━━━━━━━━━━━━━━━━━━━ OBSERVE
  Running new tests...

[Iteration 5/5] ━━━━━━━━━━━━━━━━━━━━ REFLECT
  All new tests passing

Autonomous execution complete!
  Iterations: 5
  Duration: 2m 34s
  Cost: $0.42
  
Summary:
  - Added 12 new test functions
  - Coverage increased from 67% to 89%
  - All tests passing
```

## Headless Mode

Headless mode (`-p`/`--print`) runs ONE agentic turn — chat, tool calls,
tool results, final answer — without any interactive UI, then exits.
Built for CI pipelines and shell scripting.

### Basic Usage

```bash
# One-shot prompt, plain-text answer on stdout
wairu -p "summarize the failing tests"

# Read the whole prompt from stdin
wairu -p - < prompt.txt

# Piped stdin is appended to the prompt as context
git diff | wairu -p "review this diff"

# Machine-readable output
wairu -p "list the TODOs in src/" --output-format json
```

JSON output is a single object:

```json
{
  "response": "…final assistant text…",
  "session_id": "headless-1a2b3c4d",
  "turns": 1,
  "tokens_used": 1234,
  "tool_calls": [{"name": "run_command", "approved": true, "ok": true}]
}
```

### Tool Approval Policy

There is no human to approve tools, so approval-gated tools
(`requires_approval=True`) are decided by policy:

```bash
# Default: approve tools that are low-risk OR named in --allowed-tools
wairu -p "fix the lint errors" --allowed-tools run_command,write_file

# Modes: default | allow-low | deny-all | approve-all
wairu -p "audit this repo" --permission-mode deny-all      # gated tools never run
wairu -p "run the build" --permission-mode approve-all     # trust the sandbox (CI)
```

Denied tools do not crash the run — the model receives the standard
"not approved" tool result and still produces a final answer.

### Provider Selection and Exit Codes

```bash
wairu -p "explain this error" --provider anthropic --model claude-sonnet-4-20250514
```

| Exit code | Meaning |
|-----------|---------|
| 0 | Success |
| 1 | Fatal error (bad flags, empty prompt, turn failure) |
| 3 | Provider / llmcore unavailable |

```bash
# CI example: fail the job only on real errors
wairu -p "review this diff for bugs" --output-format json > review.json || exit 1
```

## Goal Management

Goals persist across sessions and guide autonomous behavior.

### Commands

```bash
# List all active goals
wairu goal list

# Set a primary goal
wairu goal set "Complete the API documentation"

# Show detailed progress
wairu goal progress

# Clear all goals
wairu goal clear
```

### Goal List Output

```
Active Goals

#  Goal                                   Progress  Status
1  Complete the API documentation         45%       active
2  Add integration tests                  0%        pending
3  Review PR #123                         100%      completed
```

### Goal Progress Output

```
Goal Progress

Complete the API documentation
Progress ━━━━━━━━━━━━━━━━━━━━ 45%

Sub-goals:
  ✓ Document core module
  ✓ Document utilities
  ○ Document plugins
  ○ Add examples
```

## Configuration

### Config File Locations

1. `$WAIRU_CONFIG` (environment variable)
2. `./wairu.toml` (current directory)
3. `~/.config/wairu/config.toml` (user config)

### Full Configuration Example

```toml
[wairu]
# Default LLM provider
provider = "anthropic"

# Default model (provider-specific)
model = "claude-sonnet-4-20250514"

# Enable Rich TUI
tui_enabled = true

# Log level (debug, info, warning, error)
log_level = "info"

[wairu.autonomous]
# Default resource limits for fly mode
max_iterations = 10
max_cost_usd = 10.0
max_hours = 24.0

# Require confirmation for destructive actions
confirm_destructive = true

# Auto-save progress
checkpoint_interval = 5  # iterations

[wairu.session]
# Data directory for sessions and state
data_dir = "~/.local/share/wairu"

# Auto-save sessions on exit
auto_save = true

# History file
history_file = "~/.local/share/wairu/history"

# Maximum history entries
max_history = 1000

[wairu.providers]
# Provider-specific settings

[wairu.providers.anthropic]
# Custom API URL (for proxies)
# api_url = "https://api.anthropic.com"

# Default model for this provider
default_model = "claude-sonnet-4-20250514"

[wairu.providers.openai]
default_model = "gpt-4-turbo"

[wairu.providers.ollama]
# Local Ollama server
api_url = "http://localhost:11434"
default_model = "llama3.2"
```

### Environment Variables

| Variable | Description |
|----------|-------------|
| `WAIRU_CONFIG` | Path to config file |
| `ANTHROPIC_API_KEY` | Anthropic API key |
| `OPENAI_API_KEY` | OpenAI API key |
| `GOOGLE_API_KEY` | Google AI API key |
| `OLLAMA_HOST` | Ollama server URL |

## Common Workflows

### Research and Summarize

```bash
# Start research goal
wairu fly "Research recent developments in quantum computing and summarize key findings" \
    --max-iterations 20 \
    --max-cost 5.0
```

### Code Review Assistant

```bash
# Interactive code review
wairu run --provider anthropic

wairu » /goal Review the PR at github.com/org/repo/pull/123
wairu » What are the main changes in this PR?
wairu » Are there any potential issues or improvements?
```

### Documentation Generation

```bash
# Autonomous documentation
wairu fly "Generate API documentation for the src/api/ module" \
    --dry-run  # Preview plan first

# If plan looks good, run without --dry-run
wairu fly "Generate API documentation for the src/api/ module"
```

### Test Generation

```bash
# Set goal in interactive mode
wairu run
wairu » /goal Generate comprehensive tests for the database module
wairu » Let's start by analyzing the current test coverage
wairu » Generate tests for the missing functions
wairu » /save

# Or autonomously
wairu fly "Achieve 90% test coverage for src/database.py" --max-iterations 30
```

## Troubleshooting

### Common Issues

**"No LLM providers configured"**
```bash
# Set at least one API key
export ANTHROPIC_API_KEY=sk-ant-...
wairu status  # Verify provider is detected
```

**"Connection refused to Ollama"**
```bash
# Start Ollama server
ollama serve

# Verify it's running
curl http://localhost:11434/api/tags
```

**"Session not found"**
```bash
# List available sessions
ls ~/.local/share/wairu/sessions/

# Start fresh
wairu run  # Creates new session
```

**"GoalManager not available"**
```bash
# Install llmcore with full dependencies
pip install "llmcore[full]>=0.49.14"
```

### Debug Mode

```bash
# Enable debug logging
wairu --debug run

# Or via environment
export WAIRU_LOG_LEVEL=debug
wairu run
```

### Getting Help

```bash
# General help
wairu --help

# Command-specific help
wairu run --help
wairu fly --help
wairu goal --help
```
