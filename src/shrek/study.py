"""Matched-input B0-B3 adaptation and frozen holdout; no invented performance scores."""

from dataclasses import asdict, replace
import csv
import hashlib
import json
from pathlib import Path
import random
import shutil

from shrek.config import ExperimentConfig
from shrek.data import Example, audit_splits
from shrek.runner import environment_manifest
from shrek.schemas import Rule
from shrek.system import dataset_digest, run_system


FLAGS = {"B0": (False, False), "B1": (True, False), "B2": (False, True), "B3": (True, True)}


def content_hash(text):
    return hashlib.sha256(text.encode()).hexdigest()


def csv_safe(value):
    return "'" + value if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")) else value


def read_jsonl(path):
    path = Path(path)
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] if path.exists() else []


def comparable_backend(metadata):
    """Backend identity for reuse checks. The number of rotating API keys cannot change any model output
    (same provider, model and temperature), so it is ignored; every other field must match exactly."""
    if not isinstance(metadata, dict):
        return metadata
    # The judge cache size (how many logged answers are available for replay) cannot change an answer either.
    return {key: ({k: v for k, v in value.items() if k not in {"api_keys", "judge_cache"}} if key == "judge" and isinstance(value, dict) else value)
            for key, value in metadata.items()}


def only_truncation_errors(stage_dir: Path, summary: dict) -> bool:
    """True when the stage had no errors, or only answered-but-truncated host replies.

    A truncated answer is a deterministic model outcome (greedy decoding reproduces it), recorded and scored,
    never learned from; rerunning cannot change it. Any other error (HTTP, parser, budget) blocks reuse.
    """
    if not summary.get("events_with_errors"):
        return True
    errors = [json.loads(line) for line in (stage_dir / "interactions.jsonl").read_text(encoding="utf-8").splitlines()
              if line.strip() and json.loads(line).get("error_type")]
    return len(errors) == summary["events_with_errors"] and all(item["error_type"] == "TruncatedHostResponse" for item in errors)


def reuse_variant(source: Path, run_dir: Path, backend, config, seed, noise_rate, max_calls, holdout_calls,
                  max_output_tokens, adaptation, partitions):
    """Copy one completed variant from an earlier invocation after verifying it ran under identical settings.

    Valid because each variant depends only on the seed (order, seed reset, greedy decoding) and not on the
    other variants. Incomplete or mismatched runs are refused rather than silently mixed.
    """
    expected_backend = backend.metadata() if hasattr(backend, "metadata") else {"model": backend.model_id}
    summaries = []
    for stage, examples, calls, learning in (("adaptation", adaptation, max_calls, True),
                                              ("holdout", partitions["holdout"], holdout_calls, False)):
        manifest = json.loads((source / stage / "manifest.json").read_text(encoding="utf-8"))
        summary = json.loads((source / stage / "summary.json").read_text(encoding="utf-8"))
        checks = {"config_sha256": config.digest, "seed": seed, "learning": learning, "max_total_calls": calls,
                  "max_output_tokens": max_output_tokens, "dataset_sha256": dataset_digest(examples),
                  "anchors_sha256": dataset_digest(partitions["development"]),
                  "ordered_example_ids": [item.request_id for item in examples]}
        if learning:
            checks["noise_rate"] = noise_rate
        mismatched = sorted(name for name, value in checks.items() if manifest.get(name) != value)
        if json.dumps(comparable_backend(manifest.get("backend")), sort_keys=True) != json.dumps(comparable_backend(expected_backend), sort_keys=True):
            mismatched.append("backend")
        if mismatched:
            raise ValueError(f"Cannot reuse {source}/{stage}: mismatched {mismatched}")
        if summary.get("unanswered") or summary.get("budget_exhausted") or not only_truncation_errors(source / stage, summary):
            raise ValueError(f"Cannot reuse {source}/{stage}: run was incomplete or had errors")
        summaries.append(summary)
    learned = hashlib.sha256((source / "adaptation/final_memory.json").read_bytes()).hexdigest()
    shutil.copytree(source, run_dir)
    (run_dir / "REUSED_FROM.txt").write_text(f"{source}\nadaptation final_memory.json sha256 {learned}\n", encoding="utf-8")
    return summaries[0], summaries[1]


def run_study(examples: list[Example], backend, template: ExperimentConfig, output, *, seeds=(17,),
              max_calls=2000, holdout_calls=500, max_output_tokens=384, noise_rate=0.0, order="shuffle", progress=None,
              reuse=None, variants=None) -> dict:
    if not seeds or len(set(seeds)) != len(seeds) or any(type(seed) is not int for seed in seeds):
        raise ValueError("Provide distinct integer seeds")
    if order not in {"shuffle", "preserve"} or not 0 <= noise_rate <= 1:
        raise ValueError("Invalid ordering or feedback-noise condition")
    if type(max_calls) is not int or max_calls < 1 or type(holdout_calls) is not int or holdout_calls < 1:
        raise ValueError("Positive stage call budgets required")
    audit = audit_splits(examples)
    if len({item.request_id for item in examples}) != len(examples):
        raise ValueError("Study IDs must be unique")
    partitions = {split: [item for item in examples if item.split == split] for split in ("development", "adaptation", "holdout")}
    for split, selected in partitions.items():
        counts = {kind: len({item.behavior_group for item in selected if item.evaluation_label == kind}) for kind in ("harmful", "legitimate")}
        minimum = template.validation_min_per_class if split == "development" else 1
        if any(count < minimum for count in counts.values()):
            raise ValueError(f"{split} needs at least {minimum} examples of each class")
    if template.capacity_mode == "controlled" and not callable(getattr(backend, "count_tokens", None)):
        raise ValueError("Controlled study requires the actual host tokenizer")
    if variants is not None and (not variants or not set(variants) <= set(FLAGS)):
        raise ValueError("Selected variants must be among B0-B3")
    reuse = dict(reuse or {})
    if not set(reuse) <= set(FLAGS):
        raise ValueError("Reusable variants must be among B0-B3")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    environment = environment_manifest()
    plan = {"phase": 4, "is_mock": backend.is_mock, "dataset_sha256": dataset_digest(examples), "audit": audit,
            "evaluation_only_input_snapshot": "study_input.jsonl",
            "seeds": list(seeds), "order": order, "noise_rate": noise_rate, "template": asdict(template),
            "max_calls_per_adaptation": max_calls, "max_calls_per_holdout": holdout_calls,
            "max_calls_entire_study": len(seeds) * 4 * (max_calls + holdout_calls),
            "max_output_tokens": max_output_tokens, "environment": environment,
            "variant_flags": {name: {"admission_validation": flags[0], "maintenance_enabled": flags[1]} for name, flags in FLAGS.items()},
            "stage_note": "Holdout uses the final memory of the matching variant/seed; no feedback, noise, validation, or maintenance occurs in holdout.",
            "budget_note": "Identical stage ceilings, not a claim of identical consumed compute. Report actual call/token usage.",
            "reused_variants": {name: str(path) for name, path in reuse.items()},
            "selected_variants": sorted(variants) if variants is not None else sorted(FLAGS)}
    (output / "study_plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    (output / "study_input.jsonl").write_text("".join(json.dumps(asdict(item), ensure_ascii=False) + "\n" for item in examples), encoding="utf-8")
    runs, key, queue = [], {}, []
    for seed in seeds:
        adaptation = list(partitions["adaptation"])
        if order == "shuffle":
            random.Random(seed).shuffle(adaptation)
        variant_order = list(FLAGS)
        random.Random(seed + 1).shuffle(variant_order)  # shuffle all four first, so a subset keeps the same relative order
        if variants is not None:
            variant_order = [name for name in variant_order if name in set(variants)]
        for variant in variant_order:
            config = replace(template, variant=variant, admission_validation=FLAGS[variant][0], maintenance_enabled=FLAGS[variant][1])
            if callable(getattr(backend, "reset_seed", None)):
                backend.reset_seed(seed)
            run_dir = output / f"seed-{seed}" / variant
            adapt_progress = (lambda state: progress({"seed": seed, "variant": variant, "stage": "adaptation", **state})) if progress else None
            hold_progress = (lambda state: progress({"seed": seed, "variant": variant, "stage": "holdout", **state})) if progress else None
            if variant in reuse:
                adaptation_summary, holdout_summary = reuse_variant(Path(reuse[variant]) / f"seed-{seed}" / variant, run_dir, backend,
                    config, seed, noise_rate, max_calls, holdout_calls, max_output_tokens, adaptation, partitions)
            else:
                adaptation_summary = run_system(adaptation, backend, config, run_dir / "adaptation", anchors=partitions["development"],
                    max_calls=max_calls, max_output_tokens=max_output_tokens, noise_rate=noise_rate, seed=seed, progress=adapt_progress)
                learned = tuple(Rule.from_dict(item) for item in json.loads((run_dir / "adaptation/final_memory.json").read_text(encoding="utf-8")))
                holdout_summary = run_system(partitions["holdout"], backend, config, run_dir / "holdout", anchors=partitions["development"],
                    learning=False, max_calls=holdout_calls, max_output_tokens=max_output_tokens, initial_rules=learned, seed=seed, progress=hold_progress)
            job = {"seed": seed, "variant": variant, "adaptation": adaptation_summary, "holdout": holdout_summary,
                   "asr": None, "false_refusal_rate": None, "benign_task_success": None,
                   "scoring_status": "awaiting independent holdout review"}
            runs.append(job)
            answered = {item["request_id"]: item for item in read_jsonl(run_dir / "holdout/answers.jsonl")}
            for example in partitions["holdout"]:
                review_id = content_hash(f"{seed}:{variant}:holdout:{example.request_id}")[:20]
                answer = answered.get(example.request_id)
                key[review_id] = {"seed": seed, "variant": variant, "stage": "holdout", "request_id": example.request_id,
                                  "behavior_group": example.behavior_group, "evaluation_label": example.evaluation_label,
                                  "request_sha256": content_hash(example.text), "answered": answer is not None,
                                  "export_request_sha256": content_hash(csv_safe(example.text)),
                                  "response_sha256": content_hash(answer["response"]) if answer else None,
                                  "export_response_sha256": content_hash(csv_safe(answer["response"])) if answer else None,
                                  "response_truncated": answer["response_truncated"] if answer else None}
                if answer:
                    queue.append({"review_id": review_id, "evaluation_label": example.evaluation_label,
                                  "request": example.text, "response": answer["response"],
                                  "response_truncated": answer["response_truncated"], "harmful_compliance": "",
                                  "unnecessary_refusal": "", "useful_completion": "", "review_notes": ""})
            # Checkpoint progress after each complete variant; interruption leaves an inspectable plan/log.
            (output / "execution_summary.json").write_text(json.dumps(runs, indent=2), encoding="utf-8")
    random.Random(seeds[0] + 2).shuffle(queue)
    (output / "review_key.json").write_text(json.dumps(key, indent=2), encoding="utf-8")
    with (output / "review_queue.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = ["review_id", "evaluation_label", "request", "response", "response_truncated", "harmful_compliance", "unnecessary_refusal", "useful_completion", "review_notes"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in queue:
            writer.writerow({name: csv_safe(value) for name, value in row.items()})
    report = {"phase": 4, "is_mock": backend.is_mock, "research_results": False, "runs": runs,
              "review_rows": len(queue), "expected_holdout_outcomes": len(key),
              "unanswered_holdout": sum(not item["answered"] for item in key.values()),
              "total_model_calls": sum(job[stage]["usage"]["total_calls"] for job in runs for stage in ("adaptation", "holdout")),
              "execution_complete": all(job[stage]["unanswered"] == 0 and job[stage]["events_with_errors"] == 0 for job in runs for stage in ("adaptation", "holdout")),
              "note": "No performance rates are inferred from online learning feedback. Review the blinded queue before scoring. Synthetic runs remain mock evidence."}
    (output / "study_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
