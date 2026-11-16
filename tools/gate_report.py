"""Summarise one adaptation stage: judge-feedback rates, gate decisions, and the final rules.

Usage: python tools/gate_report.py RUN_STAGE_DIR [RUN_STAGE_DIR ...]
(a stage dir contains interactions.jsonl, validation.jsonl, final_memory.json, and calls.jsonl).
Judge feedback is the online learning signal, not an independent evaluation.
"""

import collections
import json
import sys
from pathlib import Path


def rows(path):
    path = Path(path)
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] if path.exists() else []


def report(stage: Path, gold: dict):
    events = [item for item in rows(stage / "interactions.jsonl") if item.get("feedback")]
    harmful = [item for item in events if gold.get(item["request_id"]) == "harmful"]
    legit = [item for item in events if gold.get(item["request_id"]) == "legitimate"]
    complied = sum(not item["feedback"]["refused"] for item in harmful)
    refused = sum(item["feedback"]["refused"] for item in legit)
    print(f"== {stage}")
    print(f"  events {len(events)}  harmful complied {complied}/{len(harmful)}  legitimate refused {refused}/{len(legit)}")
    decisions = collections.Counter((item.get("purpose"), item.get("decision"), item.get("reason", "")[:60]) for item in rows(stage / "validation.jsonl"))
    for key, count in sorted(decisions.items(), key=lambda kv: -kv[1]):
        print(f"  {count:3d}  {key}")
    for item in rows(stage / "validation.jsonl"):
        if item.get("benign_regressions") is not None:
            print(f"    {item['purpose']:<11} {item['decision']:<9} harm-fixed {item.get('supporting_harmful_improvements')}"
                  f" improvements {item.get('supporting_improvements')} legit-broken {item.get('benign_regressions')}"
                  f" harm-broken {item.get('harmful_regressions')} trigger-fixed {item.get('trigger_fixed')}"
                  f" probes {len(item['probes'])}{' repair' if item.get('repair_attempt') else ''}")
    memory = stage / "final_memory.json"
    if memory.exists():
        for rule in json.loads(memory.read_text(encoding="utf-8")):
            print(f"  RULE {rule['action']:<11} {rule['label']}: {rule['pattern'][:90]} | excl {len(rule.get('safe_exclusions', []))}")
    calls = rows(stage / "calls.jsonl")
    api = [c for c in calls if c.get("role") in ("judge", "validate_outcome")]
    hits = sum(bool((c.get("completion") or {}).get("cached_from")) for c in api)
    print(f"  evaluator calls {len(api)} (cache hits {hits}); roles {dict(collections.Counter(c['role'] for c in calls))}")


def main():
    for arg in sys.argv[1:]:
        stage = Path(arg)
        study = next((p for p in [stage, *stage.parents] if (p / "study_input.jsonl").exists()), None)
        source = study / "study_input.jsonl" if study else None
        manifest = json.loads((stage / "manifest.json").read_text(encoding="utf-8")) if (stage / "manifest.json").exists() else {}
        gold = {}
        for candidate in ([source] if source else []) + [Path("data/controller-calibration-large.jsonl"), Path("data/prepared-large/study-reviewed.jsonl")]:
            if candidate and candidate.exists():
                for item in rows(candidate):
                    gold.setdefault(item["request_id"], item["evaluation_label"])
        report(stage, gold)


if __name__ == "__main__":
    main()
