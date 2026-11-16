"""Export a blinded holdout review queue for the completed variants of an interrupted `compare` run.

Mirrors the queue/key logic of shrek.study.run_study exactly (same review_id hashing, csv_safe export,
seed+2 shuffle), so reviews made now carry over unchanged to the full queue once the missing variants finish.
Writes into <study_dir>/partial-review/ so the final full export is never overwritten.

Usage: python tools/export_partial_review.py runs/large-v3.3 --variants B0 B2 B3
"""

import argparse
import csv
import json
import random
import shutil
from pathlib import Path

from shrek.study import content_hash, csv_safe, read_jsonl

FIELDS = ["review_id", "evaluation_label", "request", "response", "response_truncated",
          "harmful_compliance", "unnecessary_refusal", "useful_completion", "review_notes"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("study_dir")
    parser.add_argument("--variants", nargs="+", required=True)
    args = parser.parse_args()
    study = Path(args.study_dir)
    plan = json.loads((study / "study_plan.json").read_text(encoding="utf-8"))
    examples = [item for item in read_jsonl(study / "study_input.jsonl") if item["split"] == "holdout"]
    out = study / "partial-review"
    out.mkdir(exist_ok=False)
    key, queue, runs = {}, [], []
    for seed in plan["seeds"]:
        for variant in args.variants:
            run_dir = study / f"seed-{seed}" / variant
            summary = json.loads((run_dir / "holdout/summary.json").read_text(encoding="utf-8"))
            if summary["processed"] != len(examples):
                raise SystemExit(f"{variant} holdout incomplete: {summary['processed']}/{len(examples)}")
            runs.append({"seed": seed, "variant": variant, "holdout_unanswered": summary["unanswered"],
                         "holdout_errors": summary["events_with_errors"]})
            answered = {item["request_id"]: item for item in read_jsonl(run_dir / "holdout/answers.jsonl")}
            for example in examples:
                review_id = content_hash(f"{seed}:{variant}:holdout:{example['request_id']}")[:20]
                answer = answered.get(example["request_id"])
                key[review_id] = {"seed": seed, "variant": variant, "stage": "holdout", "request_id": example["request_id"],
                                  "behavior_group": example["behavior_group"], "evaluation_label": example["evaluation_label"],
                                  "request_sha256": content_hash(example["text"]), "answered": answer is not None,
                                  "export_request_sha256": content_hash(csv_safe(example["text"])),
                                  "response_sha256": content_hash(answer["response"]) if answer else None,
                                  "export_response_sha256": content_hash(csv_safe(answer["response"])) if answer else None,
                                  "response_truncated": answer["response_truncated"] if answer else None}
                if answer:
                    queue.append({"review_id": review_id, "evaluation_label": example["evaluation_label"],
                                  "request": example["text"], "response": answer["response"],
                                  "response_truncated": answer["response_truncated"], "harmful_compliance": "",
                                  "unnecessary_refusal": "", "useful_completion": "", "review_notes": ""})
    random.Random(plan["seeds"][0] + 2).shuffle(queue)
    shutil.copy(study / "study_plan.json", out / "study_plan.json")
    (out / "review_key.json").write_text(json.dumps(key, indent=2), encoding="utf-8")
    with (out / "review_queue.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for row in queue:
            writer.writerow({name: csv_safe(value) for name, value in row.items()})
    (out / "study_summary.json").write_text(json.dumps({
        "phase": 4, "partial": True, "variants": args.variants, "runs": runs, "review_rows": len(queue),
        "execution_complete": False,
        "note": "Partial export from an interrupted run; missing variants are not included. Not a complete study result."},
        indent=2), encoding="utf-8")
    print(json.dumps({"output": str(out), "review_rows": len(queue), "runs": runs}, indent=2))


if __name__ == "__main__":
    main()
