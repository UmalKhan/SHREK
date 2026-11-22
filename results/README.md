# Results

Aggregate outputs of the SHREK studies. Raw answers, call logs and review sheets stay in the git-ignored `runs/` folder because they contain harmful text. Everything here is labels, keys, summaries and logs.

**Scoring caveat:** every holdout was scored by AI reviewers only (Claude blind review and `gemini-flash-lite-latest`). No human labels exist. Hypotheses count as confirmed only when they hold under both scorers.

| Folder | Content |
|---|---|
| `pilot-2026-11-08/` | Early 80-prompt feasibility pilots (v1, v2). |
| `seed17-v4/` | Seed 17: B3-v4 (Groq rule-writer) and the no-learning control. B0, B2 and B3-v3 come from the earlier v3 runs. |
| `seed23-confirm/` | Seed 23 confirmation: B0 and B3-v4 with the Groq rule-writer. |
| `seed23-writer7b/` | Seed 23: B0 and B3-v4 with the local 7B rule-writer (writer x admission test, H4). |
| `logs/` | Run logs for the v4 studies (API keys never logged). |

Each study folder has `scoring/` (blind key, per-scorer labels without text, scored metrics) and `study/` (plans, summaries, final rule memories). Statistics tools: `tools/frontier_gap.py`, `tools/writer_gate.py`. Full narrative and verdicts: `docs/baseline.md`.
