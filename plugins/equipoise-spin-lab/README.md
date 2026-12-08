# Equipoise Quantum Spin Lab — Antigravity / MCP Plugin

This plugin bundles:
- **`mcp_config.json` + `scripts/mcp_entry.py`**: Zero-dependency `stdio` MCP JSON-RPC 2.0 server (`equipoise_spin_lab`) exposing `list_models`, `analyze_model`, `estimate_resources`, `run_experiment`, `compare_solvers`, `scan_parameter`, `start_async_job`, and `get_job_status`.
- **`skills/equipoise_spin_lab/SKILL.md`**: Structured 4-stage scientific investigation workflow (`analyze` -> `estimate` -> `run/compare/scan` -> `ValidationCertificate` audit).
- **`rules/AGENTS.md`**: Always-on scientific guardrails separating exact algebraic symmetries, numerical error bars (`sigma_H^2 / P^2`), and finite-size boundary effects.

## Local Installation into Antigravity

Symlink or copy this directory into `~/.gemini/config/plugins/equipoise-spin-lab`:

```bash
mkdir -p ~/.gemini/config/plugins
ln -s "$(pwd)/plugins/equipoise-spin-lab" ~/.gemini/config/plugins/equipoise-spin-lab
```

All functionality is equally available without any server or plugin via the standalone CLI:

```bash
PYTHONPATH=src:cpp python3 -m equipoise models
PYTHONPATH=src:cpp python3 -m equipoise analyze --model jkgamma_j3 --l1 3 --l2 3 --J 0.4 --K 0.6 --h111 0.2
```
