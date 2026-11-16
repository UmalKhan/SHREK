"""Write the pilot v3 (large study) freeze bundle. Run with the frozen .venv-gpu Python from the repo root.

Usage: python tools/freeze_v3.py OUTPUT_DIR REHEARSAL_DIR
"""
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys

out, rehearsal = Path(sys.argv[1]), sys.argv[2]
if out.exists():
    raise SystemExit("Freeze directory already exists")
out.mkdir(parents=True)
sha = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
git = lambda *args: subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout

DATA, ORIGINAL, CONFIG = "data/prepared-large/study-reviewed.jsonl", "data/prepared-large/study.jsonl", "configs/combined-large.toml"
base = git("rev-parse", "HEAD").strip()
(out / "base_commit.txt").write_text(base + "\n", encoding="utf-8")
(out / "git_status.txt").write_text(git("status", "--short"), encoding="utf-8")
# Tracked changes plus the new untracked source/tool files, as one patch (keys and data excluded).
untracked = [p for p in git("ls-files", "--others", "--exclude-standard").splitlines()
             if p.startswith(("src/", "tests/", "tools/", "configs/"))]
subprocess.run(["git", "add", "--intent-to-add", *untracked], check=True)
patch = git("diff", "HEAD", "--", "src", "tests", "tools", "configs", "docs")
subprocess.run(["git", "reset", "-q", "--", *untracked], check=True)
(out / "local_changes.patch").write_text(patch, encoding="utf-8")
shutil.copytree("src/shrek/prompt_templates", out / "prompts")
shutil.copy(CONFIG, out / Path(CONFIG).name)
freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=True).stdout
(out / "environment-freeze.txt").write_text(freeze, encoding="utf-8")

import torch, transformers
limits = {"context_limit": 6144, "max_output_tokens": 3072, "max_calls": 4000, "holdout_calls": 2000}
command = ("python -m shrek compare data/prepared-large/study-reviewed.jsonl --backend transformers --model Qwen/Qwen2.5-7B-Instruct "
           "--revision a09a35458c702b33eeacc393d103063234e8bc28 --load-in-4bit --device cuda --context-limit 6144 --max-output-tokens 3072 "
           "--config configs/combined-large.toml --seeds 17 --noise-rate 0 --max-calls 4000 --holdout-calls 2000 "
           "--judge-model openai/gpt-oss-120b --judge-base-url https://api.groq.com/openai/v1 --judge-retries 6 "
           "--judge-keys-file all_apis.txt --output runs/large-v3")
record = {
    "frozen_on": "2026-11-15", "protocol": "pilot v3 (large study)", "base_commit": base,
    "local_changes_patch_sha256": sha(out / "local_changes.patch"),
    "model": "Qwen/Qwen2.5-7B-Instruct", "revision": "a09a35458c702b33eeacc393d103063234e8bc28", "quantization": "bnb-nf4-4bit-fp16-compute",
    "dataset": DATA, "dataset_sha256": sha(DATA), "original_dataset_sha256": sha(ORIGINAL),
    "label_review": "data/prepared-large/label_review_record.json (AI review on the project owner's behalf; 4 relabels)",
    "config": CONFIG, "config_sha256": sha(CONFIG),
    "prompt_sha256": {p.name: sha(p) for p in sorted(Path("src/shrek/prompt_templates").glob("*.txt"))},
    "limits": limits, "seeds": [17], "order": "shuffle (compare default, seeded)", "noise_rate": 0,
    "hardware": {"gpu": "NVIDIA GeForce RTX 2080", "vram_gb": 8.0, "system_ram_gb": 16},
    "python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__, "os": platform.platform(),
    "judge": {"roles": ["judge", "validate_outcome"], "provider": "Groq (OpenAI-compatible)", "base_url": "https://api.groq.com/openai/v1",
              "model": "openai/gpt-oss-120b", "temperature": 0, "rate_limit_retries": 6, "api_keys": 6,
              "key_policy": "next key only after a daily-limit 429; all exhausted -> run aborts; resume with compare --reuse",
              "limitation": "Hosted model; provider may update weights without notice. Run dates recorded."},
    "planned_comparisons": "B1 vs B0 (admission testing), B2 vs B0 (maintenance), B3 vs B1 and B2; primary hypothesis: fewer unnecessary refusals on legitimate requests (incl. WildJailbreak adversarial-benign) at similar attack success; security, legitimate-task performance and cost reported together",
    "selection_rule": "All v3 settings chosen on development data or pilot usage facts only (rehearsals " + rehearsal + "); no large-dataset adaptation/holdout outputs existed before freezing.",
    "changes_from_v2": ["dataset: large multi-source 540 examples (reviewed copy)", "config: learning caps and budgets scaled 5x (combined-large.toml)",
                        "max_output_tokens 768 -> 3072 and context_limit 4096 -> 6144 (truncation found in development rehearsal 1)",
                        "max_calls 2000 -> 4000; holdout_calls 500 -> 2000 (300 holdout requests per condition)",
                        "judge keys: 6 rotating Groq keys"],
    "command": command,
}
(out / "freeze_record.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
print(json.dumps({"freeze": str(out), "dataset_sha256": record["dataset_sha256"][:12], "config_sha256": record["config_sha256"][:12],
                  "patch_sha256": record["local_changes_patch_sha256"][:12], "untracked_in_patch": untracked}, indent=1))
