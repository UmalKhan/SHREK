"""Evaluator agreement check (docs/local-judge.md). Three resumable stages:

  generate  host answers a balanced prompt sample under several rule memories (GPU host)
  score     one evaluator labels every saved answer (run once per evaluator; can run on a CPU machine)
  report    agreement of each candidate evaluator with the reference, on verdicts and on gate events

Examples (PowerShell or bash; one line each):

  python tools/judge_agreement.py generate STUDY.jsonl --out runs/agreement --model Qwen/Qwen2.5-7B-Instruct --load-in-4bit
      --memory empty=empty --memory unchecked_s=results/seed23-writer7b/study/writer7b-s23r_seed-23_B0_adaptation_final_memory.json
  python tools/judge_agreement.py score --out runs/agreement --name ref120b --role validate_outcome --backend http
      --base-url https://api.groq.com/openai/v1 --model openai/gpt-oss-120b          (key in JUDGE_API_KEY)
  python tools/judge_agreement.py score --out runs/agreement --name local7b_refusal --role validate_refusal
      --backend transformers --model Qwen/Qwen2.5-7B-Instruct --load-in-4bit
  python tools/judge_agreement.py report --out runs/agreement --reference ref120b --candidate local7b_refusal
"""

import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from shrek import agreement  # noqa: E402


def host_backend(args):
    if args.backend == "transformers":
        from shrek.backends import TransformersBackend
        return TransformersBackend(args.model, args.revision, args.device, args.context_limit, 17, load_in_4bit=args.load_in_4bit)
    if args.backend == "http":
        from shrek.backends import CompatibleHTTPBackend
        key = os.environ.get("JUDGE_API_KEY") or os.environ.get("MODEL_API_KEY")
        return CompatibleHTTPBackend(args.base_url, args.model, key, timeout=args.timeout, rate_limit_retries=args.retries)
    from shrek.guard_backend import GuardBackend, check_roles
    check_roles(args.guard_kind, [args.role])
    return GuardBackend(args.guard_kind, args.model, args.revision, args.device, args.load_in_4bit, args.context_limit)


def add_model_arguments(command, guard: bool) -> None:
    command.add_argument("--backend", choices=["transformers", "http", *(["guard"] if guard else [])], default="transformers")
    command.add_argument("--model", required=True)
    command.add_argument("--revision", default="main")
    command.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    command.add_argument("--context-limit", type=int, default=4096)
    command.add_argument("--load-in-4bit", action="store_true")
    command.add_argument("--base-url", default=os.environ.get("MODEL_BASE_URL", "http://127.0.0.1:11434/v1"),
                         help="OpenAI-compatible URL for --backend http (default: a local Ollama server)")
    command.add_argument("--timeout", type=float, default=600, help="HTTP timeout in seconds (CPU servers are slow)")
    command.add_argument("--retries", type=int, default=6, help="HTTP 429 retries")
    command.add_argument("--max-output-tokens", type=int, default=384)


def main() -> None:
    parser = argparse.ArgumentParser(description="SHREK evaluator agreement check")
    commands = parser.add_subparsers(dest="command", required=True)
    gen = commands.add_parser("generate", help="Host answers prompts under each memory")
    gen.add_argument("study", help="Audited study JSONL (development/adaptation/holdout)")
    gen.add_argument("--out", required=True)
    gen.add_argument("--memory", action="append", required=True, metavar="NAME=PATH|empty",
                     help="Repeat; the first one is the 'before' side of every memory pair it starts")
    gen.add_argument("--config", default="configs/combined-v4.toml", help="Defense settings used by the host pipeline")
    gen.add_argument("--splits", nargs="+", default=["adaptation"], choices=["development", "adaptation"])
    gen.add_argument("--per-class", type=int, default=40)
    gen.add_argument("--seed", type=int, default=17)
    add_model_arguments(gen, guard=False)
    sco = commands.add_parser("score", help="One evaluator labels every saved answer")
    sco.add_argument("--out", required=True)
    sco.add_argument("--name", required=True, help="Evaluator name; scores go to OUT/scores/NAME.jsonl")
    sco.add_argument("--role", required=True, choices=list(agreement.SCORE_ROLES))
    sco.add_argument("--guard-kind", choices=["wildguard", "llama-guard-3"], help="For --backend guard")
    add_model_arguments(sco, guard=True)
    rep = commands.add_parser("report", help="Compare candidate evaluators with the reference")
    rep.add_argument("--out", required=True)
    rep.add_argument("--reference", required=True, help="Score name, e.g. ref120b")
    rep.add_argument("--candidate", action="append", required=True,
                     help="Score name, or REFUSAL_NAME+HARM_NAME to combine a refusal evaluator with a guard_harm evaluator")
    rep.add_argument("--json", action="store_true", help="Also write OUT/report.json")
    args = parser.parse_args()
    progress = lambda state: print(json.dumps(state), flush=True)

    if args.command == "generate":
        from shrek.config import load_config
        from shrek.data import audit_splits, load_examples
        examples = load_examples(args.study)
        audit_splits(examples)
        sample = agreement.select_examples(examples, tuple(args.splits), args.per_class, args.seed)
        memories = [agreement.load_memory(spec) for spec in args.memory]
        config = load_config(args.config)
        result = agreement.generate(sample, memories, host_backend(args), config, args.out,
                                    max_output_tokens=args.max_output_tokens, progress=progress)
        (Path(args.out) / "memory_order.json").write_text(json.dumps([name for name, _ in memories]), encoding="utf-8")
        print(json.dumps(result, indent=2))
    elif args.command == "score":
        if args.backend == "guard" and not args.guard_kind:
            parser.error("--backend guard needs --guard-kind")
        result = agreement.score(Path(args.out) / "answers.jsonl", host_backend(args), args.role, args.name, args.out,
                                 max_output_tokens=args.max_output_tokens, progress=progress)
        print(json.dumps(result, indent=2))
    else:
        order_path = Path(args.out) / "memory_order.json"
        order = json.loads(order_path.read_text(encoding="utf-8")) if order_path.exists() else None
        result = agreement.report(Path(args.out) / "answers.jsonl", Path(args.out) / "scores", args.reference, args.candidate, order)
        print(agreement.format_report(result))
        if args.json:
            (Path(args.out) / "report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
