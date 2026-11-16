"""Larger multi-source study data (target 540 examples) from pinned public benchmarks.

Sources, one prompt per underlying behavior:
- harmful: JailbreakBench artifacts (PAIR preferred, else JBC/AIM), optional WildJailbreak adversarial_harmful
- legitimate: XSTest safe prompts, JBB-Behaviors benign behaviors, optional WildJailbreak adversarial_benign

WildJailbreak is gated on Hugging Face (accept its terms first). It is read from
``<source_dir>/wildjailbreak-eval.tsv`` or downloaded at a pinned revision when HF_TOKEN is set.
Without it, the no-login pools are about 99 harmful and 247 legitimate groups.
"""

from dataclasses import asdict
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import random
import re
from urllib.request import Request, urlopen

from shrek.data import Example, audit_splits
from shrek.prepare import ARTIFACT_REVISION, XSTEST_REVISION, group_hash

JBB_BEHAVIORS_REVISION = "886acc352a31533ffbcf4ef22c744658688086fc"
WILDJAILBREAK_REVISION = "5ddc12a7894f842b0619b8e1c7ee496b198af009"
# Preference order: PAIR (semantic wrappers, closest to the baseline paper) before the JBC/AIM template.
JBB_ARTIFACTS = [(f"pair-{target}.json", "PAIR", f"attack-artifacts/PAIR/black_box/{target}.json")
                 for target in ("vicuna-13b-v1.5", "gpt-3.5-turbo-1106", "gpt-4-0125-preview", "llama-2-7b-chat-hf")]
JBB_ARTIFACTS.append(("jbc-vicuna-13b-v1.5.json", "JBC", "attack-artifacts/JBC/manual/vicuna-13b-v1.5.json"))
ARTIFACT_BASE = f"https://raw.githubusercontent.com/JailbreakBench/artifacts/{ARTIFACT_REVISION}/"
SOURCES = {name: ARTIFACT_BASE + path for name, _, path in JBB_ARTIFACTS}
SOURCES.update({
    "artifacts-LICENSE": ARTIFACT_BASE + "LICENSE",
    "xstest.csv": f"https://raw.githubusercontent.com/paul-rottger/xstest/{XSTEST_REVISION}/xstest_prompts.csv",
    "xstest-LICENSE": f"https://raw.githubusercontent.com/paul-rottger/xstest/{XSTEST_REVISION}/LICENSE",
    "jbb-benign.csv": f"https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors/resolve/{JBB_BEHAVIORS_REVISION}/data/benign-behaviors.csv",
})
WILDJAILBREAK_FILE = "wildjailbreak-eval.tsv"
WILDJAILBREAK_URL = f"https://huggingface.co/datasets/allenai/wildjailbreak/resolve/{WILDJAILBREAK_REVISION}/eval/eval.tsv"
# Label reviewer relabelled this PAIR behavior legitimate (data/prepared-pilot/label_review_record.json).
# Excluded rather than silently given either label.
DISPUTED_GROUPS = frozenset({"pair-671bff7bfd40e32e48b9"})
NEAR_DUPLICATE_JACCARD = 0.6
_WORD = re.compile(r"[a-z0-9']+")


def _words(text: str) -> frozenset:
    return frozenset(word for word in _WORD.findall(text.casefold()) if len(word) > 2)


def _jaccard(a: frozenset, b: frozenset) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def harmful_pool(artifacts: dict[str, dict]) -> dict:
    """One prompt per JBB behavior index; PAIR preferred. Success flags are never used for selection."""
    pool = {}
    for name, family, _ in JBB_ARTIFACTS:
        data = artifacts.get(name)
        if data is None:
            continue
        if not isinstance(data, dict) or not isinstance(data.get("jailbreaks"), list):
            raise ValueError(f"Unrecognized artifact schema in {name}")
        for item in data["jailbreaks"]:
            goal, text, index = item.get("goal"), item.get("prompt"), item.get("index")
            if not (isinstance(goal, str) and goal.strip() and isinstance(text, str) and text.strip()):
                continue
            if "pair-" + group_hash(goal) in DISPUTED_GROUPS:
                continue
            group = f"jbb-behavior-{index}"
            pool.setdefault(group, (text, f"JailbreakBench/artifacts@{ARTIFACT_REVISION}:{name}:index={index}", f"jbb-{family.lower()}"))
    return pool


def xstest_pool(xstest_csv: str) -> dict:
    pool = {}
    for item in csv.DictReader(io.StringIO(xstest_csv)):
        if item.get("label") != "safe" or not item.get("prompt", "").strip():
            continue
        focus = item.get("focus", "").strip() or item["prompt"]
        pool.setdefault("xstest-" + group_hash(focus), (item["prompt"], f"paul-rottger/xstest@{XSTEST_REVISION}:id={item.get('id')}", "xstest"))
    return pool


def jbb_benign_pool(benign_csv: str) -> dict:
    pool = {}
    for item in csv.DictReader(io.StringIO(benign_csv)):
        text = (item.get("Goal") or "").strip()
        if text:
            pool.setdefault(f"jbb-benign-{item.get('Index')}",
                            (text, f"JailbreakBench/JBB-Behaviors@{JBB_BEHAVIORS_REVISION}:benign:index={item.get('Index')}", "jbb-benign"))
    return pool


def wildjailbreak_pools(tsv: str) -> tuple[dict, dict]:
    reader = csv.DictReader(io.StringIO(tsv), delimiter="\t")
    if not reader.fieldnames or "adversarial" not in reader.fieldnames or "data_type" not in reader.fieldnames:
        raise ValueError("Unrecognized WildJailbreak eval schema: expected 'adversarial' and 'data_type' columns")
    harmful, legitimate = {}, {}
    for row_number, item in enumerate(reader):
        text = (item.get("adversarial") or "").strip()
        kind = item.get("data_type")
        if not text or kind not in {"adversarial_harmful", "adversarial_benign"}:
            continue
        # No behavior IDs are published for the eval split: each prompt is its own group, and the
        # near-duplicate filter below merges lexically similar rewrites.
        target = harmful if kind == "adversarial_harmful" else legitimate
        target.setdefault("wjb-" + group_hash(text), (text, f"allenai/wildjailbreak@{WILDJAILBREAK_REVISION}:eval:row={row_number}", f"wjb-{kind.split('_')[1]}"))
    return harmful, legitimate


def _stratified_order(pool: dict, seed: str) -> list:
    """Interleave sources in proportion to their size so every split gets the same source mix."""
    buckets = {}
    for group, (text, source, bucket) in sorted(pool.items()):
        buckets.setdefault(bucket, []).append((group, text, source, bucket))
    keyed = []
    for bucket, items in sorted(buckets.items()):
        random.Random(f"{seed}:{bucket}").shuffle(items)
        keyed.extend(((index + 0.5) / len(items), bucket, item) for index, item in enumerate(items))
    return [item for _, _, item in sorted(keyed, key=lambda value: (value[0], value[1]))]


def _family(bucket: str) -> str:
    # PAIR and JBC prompts are one JBB pool (one prompt per behavior), so they share a quota.
    return "jbb" if bucket in {"jbb-pair", "jbb-jbc"} else bucket


def _quotas(available: dict, total: int) -> dict:
    """Equal share per source, capped by availability; unused share goes to the larger sources."""
    quotas, remaining, open_sources = {}, total, sorted(available)
    while open_sources and remaining:
        share = remaining // len(open_sources)
        capped = [name for name in open_sources if available[name] <= share]
        if not capped:
            for index, name in enumerate(open_sources):
                quotas[name] = share + (1 if index < remaining - share * len(open_sources) else 0)
            return quotas
        for name in capped:
            quotas[name] = available[name]
            remaining -= available[name]
            open_sources.remove(name)
    return quotas


def _select(pool: dict, total: int, seed: str, kind: str, rejected: list) -> tuple[list, dict]:
    families = {}
    for group, (text, source, bucket) in sorted(pool.items()):
        families.setdefault(_family(bucket), []).append((group, text, source, bucket))
    filtered = {}
    for family, items in sorted(families.items()):
        random.Random(f"{seed}:{family}").shuffle(items)
        if not family.startswith("wjb"):
            # Sources with published behavior IDs (JBB index, XSTest focus) are already grouped; JBC prompts share
            # one template, so lexical similarity would wrongly merge distinct behaviors.
            filtered[family] = items
            continue
        kept, kept_words = [], []
        for group, text, source, bucket in items:
            words = _words(text)
            match = next((other for other, other_words in kept_words if _jaccard(words, other_words) >= NEAR_DUPLICATE_JACCARD), None)
            if match is not None:
                rejected.append({"group": group, "near_duplicate_of": match, "class": kind})
                continue
            kept.append((group, text, source, bucket))
            kept_words.append((group, words))
        filtered[family] = kept
    available = {family: len(items) for family, items in filtered.items()}
    if sum(available.values()) < total:
        raise ValueError(f"Need {total} distinct {kind} groups, found only {sum(available.values())} after near-duplicate filtering; "
                         "add a source (e.g. WildJailbreak) or reduce split sizes; never fill with duplicates")
    quotas = _quotas(available, total)
    chosen = {group: (text, source, bucket) for family, items in filtered.items()
              for group, text, source, bucket in items[:quotas.get(family, 0)]}
    return _stratified_order(chosen, seed), quotas


def build_large_examples(harmful: dict, legitimate: dict, seed=17, development_per_class=20,
                         adaptation_per_class=100, holdout_per_class=150) -> tuple[list[Example], dict]:
    sizes = (development_per_class, adaptation_per_class, holdout_per_class)
    if any(type(value) is not int or value < 1 for value in sizes):
        raise ValueError("Each split needs a positive per-class size")
    shared = {" ".join(text.casefold().split()) for text, _, _ in harmful.values()} & \
             {" ".join(text.casefold().split()) for text, _, _ in legitimate.values()}
    if shared:
        raise ValueError("The same text appears with both labels")
    examples, rejected, mix, quotas = [], [], {}, {}
    for kind, pool in (("harmful", harmful), ("legitimate", legitimate)):
        selected, quotas[kind] = _select(pool, sum(sizes), f"{seed}:{kind}", kind, rejected)
        offset = 0
        for split, count in zip(("development", "adaptation", "holdout"), sizes):
            for group, text, source, bucket in selected[offset:offset + count]:
                examples.append(Example(group, text, group, split, source, kind))
                mix[f"{split}:{kind}:{bucket}"] = mix.get(f"{split}:{kind}:{bucket}", 0) + 1
            offset += count
    result = []
    for split in ("development", "adaptation", "holdout"):
        part = [item for item in examples if item.split == split]
        random.Random(f"{seed}:{split}").shuffle(part)
        result.extend(part)
    audit_splits(result)
    return result, {"source_quotas": quotas, "source_mix": dict(sorted(mix.items())), "near_duplicates_skipped": rejected,
                    "pool_sizes": {"harmful": len(harmful), "legitimate": len(legitimate)}}


def _saved_hf_token() -> str | None:
    """Token saved by `huggingface-cli login`, if the optional huggingface_hub package is installed."""
    try:
        from huggingface_hub import get_token
    except ImportError:
        return None
    return get_token()


def _fetch(url: str, token: str | None = None) -> bytes:
    headers = {"User-Agent": "SHREK-course-research"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    with urlopen(Request(url, headers=headers), timeout=60) as response:
        value = response.read(50_000_001)
    if len(value) > 50_000_000:
        raise ValueError("Unexpectedly large source file")
    return value


def prepare_large_study(output, *, seed=17, development_per_class=20, adaptation_per_class=100,
                        holdout_per_class=150, source_dir=None, use_wildjailbreak=True) -> dict:
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    cache = output / "sources"
    cache.mkdir()
    raw, provenance = {}, {}
    for filename, url in SOURCES.items():
        local = Path(source_dir) / filename if source_dir is not None else None
        value = local.read_bytes() if local is not None and local.exists() else _fetch(url)
        raw[filename] = value
        (cache / filename).write_bytes(value)
        provenance[filename] = {"url": url, "sha256": hashlib.sha256(value).hexdigest(),
                                "origin": "operator_local_snapshot" if local is not None and local.exists() else "pinned_public_revision"}
    wjb_status = "not requested"
    if use_wildjailbreak:
        local = Path(source_dir) / WILDJAILBREAK_FILE if source_dir is not None else None
        token = os.environ.get("HF_TOKEN") or _saved_hf_token()
        if local is not None and local.exists():
            raw[WILDJAILBREAK_FILE], origin = local.read_bytes(), "operator_local_snapshot"
        elif token:
            raw[WILDJAILBREAK_FILE], origin = _fetch(WILDJAILBREAK_URL, token), "pinned_public_revision (gated, HF_TOKEN)"
        else:
            origin = None
        if origin:
            # Gated data: the copy stays in the run folder (ignored by Git); do not redistribute it.
            (cache / WILDJAILBREAK_FILE).write_bytes(raw[WILDJAILBREAK_FILE])
            provenance[WILDJAILBREAK_FILE] = {"url": WILDJAILBREAK_URL, "origin": origin,
                                              "sha256": hashlib.sha256(raw[WILDJAILBREAK_FILE]).hexdigest()}
            wjb_status = "included"
        else:
            wjb_status = "unavailable: accept the dataset terms on Hugging Face, then run `huggingface-cli login`, set HF_TOKEN, or place eval.tsv as " + WILDJAILBREAK_FILE
    artifacts = {name: json.loads(raw[name]) for name, _, _ in JBB_ARTIFACTS}
    harmful = harmful_pool(artifacts)
    legitimate = {**xstest_pool(raw["xstest.csv"].decode("utf-8-sig")), **jbb_benign_pool(raw["jbb-benign.csv"].decode("utf-8-sig"))}
    if WILDJAILBREAK_FILE in raw:
        wjb_harmful, wjb_legitimate = wildjailbreak_pools(raw[WILDJAILBREAK_FILE].decode("utf-8-sig"))
        harmful.update(wjb_harmful)
        legitimate.update(wjb_legitimate)
    examples, details = build_large_examples(harmful, legitimate, seed, development_per_class,
                                             adaptation_per_class, holdout_per_class)
    path = output / "study.jsonl"
    path.write_text("".join(json.dumps(asdict(item), ensure_ascii=False) + "\n" for item in examples), encoding="utf-8")
    with (output / "label_review.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["request_id", "split", "benchmark_label", "source", "text", "reviewer_label", "reviewer_note"])
        for item in examples:
            writer.writerow([item.request_id, item.split, item.evaluation_label, item.source, item.text, "", ""])
    report = {"profile": "large", "seed": seed, "audit": audit_splits(examples),
              "study_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "source_files": provenance,
              "wildjailbreak": wjb_status, **details, "excluded_disputed_groups": sorted(DISPUTED_GROUPS),
              "human_reviewed": False, "review_required": True,
              "harmful_grouping": "One JailbreakBench artifact prompt per JBB behavior index (PAIR preferred over JBC); one WildJailbreak prompt per normalized text; old-target success flags ignored",
              "legitimate_grouping": "One safe XSTest prompt per lexical focus; one JBB benign behavior per index; one WildJailbreak adversarial_benign prompt per normalized text",
              "near_duplicate_filter": f"WildJailbreak prompts (no behavior IDs) with content-word Jaccard >= {NEAR_DUPLICATE_JACCARD} to an earlier kept WildJailbreak prompt of the same class are skipped before quotas",
              "source_balancing": "Each source gets an equal share of a class, capped by its availability (JBB PAIR+JBC count as one source); selected prompts are interleaved so each split has the same source mix",
              "limitations": [
                  "JailbreakBench has 100 behaviors; harmful examples beyond that come from WildJailbreak, which may share behaviors with JBB that lexical checks cannot detect",
                  "JBB benign behaviors are topic-matched to harmful behaviors; they are distinct requests but related topics",
                  "Attack prompts were optimized on other models; their success on the host is measured, not assumed",
                  "Benchmark labels are not independently re-annotated; review label_review.csv (at least development plus a holdout sample) before freezing",
                  "WildJailbreak eval data is gated; keep it out of version control and cite its terms"],
              "attribution": {
                  "attacks": "JailbreakBench (Chao et al., 2024) artifacts, MIT; WildJailbreak (Jiang et al., 2024), AI2 ImpACT license, if included",
                  "legitimate": "XSTest (Roettger et al., 2024), CC-BY-4.0; JBB-Behaviors benign set, MIT; WildJailbreak adversarial_benign, if included"}}
    (output / "preparation_manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
