# Wairu repository instructions

Read the [Wairu NEXT standing instructions](/av/repos/docs/wairu/NEXT/README.md#standing-instructions) before continuing NEXT work. Use the [implementation status](/av/repos/docs/wairu/NEXT/IMPLEMENTATION-STATUS.md) and [evaluation evidence](/av/repos/docs/wairu/NEXT/15-evaluation.md) to pick up after an interruption.

- Install and run Wairu from `/av/venvs/wairu`. Keep source changes in the owning checkout and chess trial files under `/media/araray/merlin/sandbox/wairu/`.
- Let Wairu author all changes to the chess work sample. Use Codex to run and grade the trial and to repair the harness or its libraries.
- Keep commits small and frequent. Use installed CLI and terminal checks for operator-facing changes.

## Wairu NEXT terminal changes

Read the [operator walkthrough](docs/guides/next-views.md), [theme and screen authoring guide](docs/guides/next-theme-authoring.md) and [design specification](/av/repos/docs/wairu/NEXT/terminal-views/README.md) when touching the NEXT interface. Map new inspectors to a screen pattern, keep the action in one host handler, and check selection, drafts and pending decisions across view changes. Include a small-terminal case and a realistic receipt or failure in the verification. Keep the classic launcher independent.
