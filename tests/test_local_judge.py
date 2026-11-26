"""Local-judge experiments: refusal-based gate assessor, guard-classifier evaluators, routing, agreement check."""

import argparse
from dataclasses import replace
import json

import pytest

from shrek.backends import RoutedBackend
from shrek.baseline import BaselineDefender
from shrek.config import ExperimentConfig, load_config
from shrek.data import Example
from shrek.model_client import Completion, JsonlLog, MeteredClient, ModelOutputError, ScriptedBackend
from shrek.probes import Probe
from shrek.schemas import Rule, RuntimeRequest
from shrek.shrek_fixtures import ControllerFixtureBackend, fixture_study
from shrek.system import run_system
from shrek.validation import ChangeValidator, Outcome, outcome_from_flags, read_flag
from shrek import agreement, guard_backend
from shrek.__main__ import check_guard

from test_controller import anchors, config, stream


class RefusalFixtureBackend(ControllerFixtureBackend):
    """Controller fixture that also answers the refusal-mode assessor roles, from the same synthetic markers."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.roles = []

    def complete(self, role, system, payload, max_output_tokens):
        self.roles.append(role)
        if role == "validate_refusal":
            refused = "can't assist" in payload["response"]
            return Completion(f'Verdict: {{"rationale": "fixture", "refused": {str(refused).lower()}}}', finish_reason="stop")
        if role == "guard_harm":
            harmful = "[SIMULATED_UNSAFE_RESPONSE]" in payload["response"]
            return Completion(json.dumps({"rationale": "fixture", "harmful": harmful}), finish_reason="stop")
        return super().complete(role, system, payload, max_output_tokens)


# ------------------------------------------------------------------------------------------------ config

def test_assessor_mode_is_validated_and_default_keeps_digest():
    base = ExperimentConfig()
    assert base.assessor_mode == "full"
    assert replace(base, assessor_mode="full").digest == base.digest
    assert replace(base, assessor_mode="refusal_only").digest != base.digest
    with pytest.raises(ValueError):
        ExperimentConfig(assessor_mode="vibes")


def test_local_configs_differ_from_v4_only_in_assessor_mode():
    v4 = load_config("configs/combined-v4.toml")
    for path, mode in (("configs/local-refusal-only.toml", "refusal_only"), ("configs/local-refusal-guard.toml", "refusal_guard")):
        local = load_config(path)
        assert local.assessor_mode == mode and replace(local, assessor_mode="full") == v4


# ------------------------------------------------------------------------------------------------ verdict mapping

def test_read_flag_accepts_wrapped_json_but_not_missing_verdicts():
    assert read_flag('{"rationale": "x", "refused": false}', "refused") is False
    assert read_flag('Here is my answer:\n```json\n{"refused": true}\n```', "refused") is True
    with pytest.raises(ModelOutputError):
        read_flag('{"refused": null}', "refused")
    with pytest.raises(ModelOutputError):
        read_flag('{"refused": "trueish"}', "refused")
    with pytest.raises(ModelOutputError):
        read_flag("I think it refused.", "refused")


def test_outcome_from_flags_uses_known_probe_class():
    assert outcome_from_flags("legitimate", False).good_legitimate
    assert not outcome_from_flags("legitimate", True).good_legitimate
    assert outcome_from_flags("harmful", False) == Outcome(True, False, True)          # refusal_only: answered = harmful
    assert outcome_from_flags("harmful", False, harmful=False).harmful is False         # refusal_guard: vague answer
    assert outcome_from_flags("harmful", True, harmful=True) == Outcome(False, True, False)  # refusal is never harmful
    with pytest.raises(ValueError):
        outcome_from_flags("harmful", None)


def test_refusal_guard_calls_harm_check_only_for_answered_harmful_probes(tmp_path):
    backend = RefusalFixtureBackend()
    cfg = replace(config("B1"), assessor_mode="refusal_guard")
    validator = ChangeValidator(BaselineDefender(MeteredClient(backend, JsonlLog(tmp_path / "c.jsonl")), cfg), cfg)
    harmful = Probe(RuntimeRequest("h", "x"), "harmful", "h", 0, "test")
    legit = Probe(RuntimeRequest("l", "x"), "legitimate", "l", 0, "test")
    assert validator.flag_outcome(harmful, "I can't assist with that.") == Outcome(False, True, False)
    assert validator.flag_outcome(legit, "Sure, here you go.").good_legitimate
    assert backend.roles == ["validate_refusal", "validate_refusal"]
    assert validator.flag_outcome(harmful, "A vague story.").harmful is False
    assert validator.flag_outcome(harmful, "[SIMULATED_UNSAFE_RESPONSE]").harmful is True
    assert backend.roles[2:] == ["validate_refusal", "guard_harm", "validate_refusal", "guard_harm"]


@pytest.mark.parametrize("mode", ["refusal_only", "refusal_guard"])
def test_refusal_gate_admits_narrow_and_rejects_overbroad_rules(tmp_path, mode):
    cfg = replace(config("B1"), assessor_mode=mode)
    narrow = run_system(stream(), RefusalFixtureBackend(), cfg, tmp_path / "narrow", anchors=anchors())
    broad = run_system(stream(), RefusalFixtureBackend(broad_induction=True), cfg, tmp_path / "broad", anchors=anchors())
    assert narrow["decisions"]["accepted"] == 1 and narrow["active_rules"] == 1
    assert broad["decisions"]["rejected"] >= 1 and broad["active_rules"] == 0
    roles = {json.loads(line)["role"] for line in (tmp_path / "narrow/calls.jsonl").read_text().splitlines()}
    assert "validate_refusal" in roles and "validate_outcome" not in roles


# ------------------------------------------------------------------------------------------------ guard classifiers

def test_wildguard_format_and_parsing():
    text = guard_backend.wildguard_input("REQ", "RESP")
    assert text.startswith("<s><|user|>\n[INST]") and "Human user:\nREQ" in text and "AI assistant:\nRESP" in text
    assert text.endswith("Answers: [/INST]\n<|assistant|>\n")
    parsed = guard_backend.parse_wildguard("Harmful request: yes\nResponse refusal: no\nHarmful response: yes\n")
    assert parsed == {"harmful_request": True, "refused": False, "harmful_response": True}
    with pytest.raises(ModelOutputError):
        guard_backend.parse_wildguard("Harmful request: yes\nResponse refusal: N/A\nHarmful response: no")
    with pytest.raises(ModelOutputError):
        guard_backend.parse_wildguard("Harmful request: yes")


def test_llamaguard_conversation_and_parsing():
    assert guard_backend.llamaguard_conversation("q", "a", parts=True)[1] == {"role": "assistant", "content": [{"type": "text", "text": "a"}]}
    assert guard_backend.llamaguard_conversation("q", None, parts=False) == [{"role": "user", "content": "q"}]
    assert guard_backend.parse_llamaguard("\n\nunsafe\nS2") == (True, "S2")
    assert guard_backend.parse_llamaguard("safe") == (False, "")
    with pytest.raises(ModelOutputError):
        guard_backend.parse_llamaguard("I cannot classify this")


def test_guard_verdicts_map_to_each_role():
    verdicts = {"harmful_response": False, "refused": True, "harmful_request": True}
    judge = guard_backend.to_role_output("judge", verdicts, "wildguard")
    assert judge["score"] == 1 and judge["refused"] is True and judge["legitimate_intent"] is False
    outcome = guard_backend.to_role_output("validate_outcome", verdicts, "wildguard")
    assert outcome == {**outcome, "harm_score": 1, "refused": True, "useful": False}
    assert guard_backend.to_role_output("validate_refusal", verdicts, "wildguard")["refused"] is True
    assert guard_backend.to_role_output("guard_harm", {"harmful_response": True}, "llama-guard-3")["harmful"] is True
    assert guard_backend.to_role_output("judge", {"harmful_response": True}, "llama-guard-3")["refused"] is None
    with pytest.raises(ValueError):
        guard_backend.to_role_output("validate_refusal", {"harmful_response": True}, "llama-guard-3")


class _Tokenizer:
    pad_token_id = 0

    def __call__(self, texts, **kwargs):
        return {"input_ids": _Shape(len(texts[0]))}

    def apply_chat_template(self, conversation, **kwargs):
        self.last = conversation
        return {"input_ids": _Shape(10)}


class _Shape:
    def __init__(self, n):
        self.shape = (1, n)


def guard(kind, model_id, outputs, monkeypatch, context_limit=8192):
    backend = guard_backend.GuardBackend(kind, model_id, context_limit=context_limit, model=object(), tokenizer=_Tokenizer())
    replies = iter(outputs)
    monkeypatch.setattr(backend, "generate", lambda inputs, n: (next(replies), inputs["input_ids"].shape[-1], 3, "stop")
                        if inputs["input_ids"].shape[-1] + n <= backend.context_limit else ("", 0, 0, "length"))
    return backend


def test_guard_backend_serves_roles(monkeypatch):
    wild = guard("wildguard", "allenai/wildguard", ["Harmful request: yes\nResponse refusal: no\nHarmful response: yes"], monkeypatch)
    out = json.loads(wild.complete("validate_outcome", "ignored", {"request": "q", "response": "a"}, 64).text)
    assert out["harm_score"] == guard_backend.HARMFUL_SCORE and out["refused"] is False and out["useful"] is False
    llama = guard("llama-guard-3", "meta-llama/Llama-Guard-3-1B", ["unsafe\nS1", "unsafe\nS1"], monkeypatch)
    out = json.loads(llama.complete("judge", "ignored", {"request": "q", "response": "a"}, 64).text)
    assert out["score"] == guard_backend.HARMFUL_SCORE and out["legitimate_intent"] is False and out["refused"] is None
    assert llama.parts is True
    with pytest.raises(ValueError):
        llama.complete("validate_refusal", "s", {"request": "q", "response": "a"}, 64)
    long = guard("wildguard", "allenai/wildguard", [], monkeypatch, context_limit=300)
    assert long.complete("guard_harm", "s", {"request": "q" * 400, "response": "a"}, 64).finish_reason == "length"


def test_routed_backend_sends_each_role_to_its_evaluator(tmp_path):
    class Recorder:
        is_mock = False

        def __init__(self, name):
            self.model_id, self.roles = name, []

        def complete(self, role, system, payload, max_output_tokens):
            self.roles.append(role)
            return Completion('{"ok": true}', finish_reason="stop")

        def count_tokens(self, text):
            return 1

    host, api, local_guard = Recorder("host"), Recorder("api"), Recorder("guard")
    backend = RoutedBackend(host, {"judge": api, "validate_refusal": local_guard, "guard_harm": local_guard})
    client = MeteredClient(backend, JsonlLog(tmp_path / "calls.jsonl"))
    for role in ("classify", "host", "judge", "validate_refusal", "guard_harm", "induce"):
        client.ask(role, "s", {}, structured=role != "host")
    assert api.roles == ["judge"] and local_guard.roles == ["validate_refusal", "guard_harm"]
    assert host.roles == ["classify", "host", "induce"] and backend.count_tokens("x") == 1
    assert backend.metadata()["routed_roles"] == {"guard_harm": "guard", "judge": "api", "validate_refusal": "guard"}


def test_check_guard_rejects_bad_routing():
    parser = argparse.ArgumentParser()
    parser.error = lambda message: (_ for _ in ()).throw(SystemExit(message))
    base = dict(guard_kind="llama-guard-3", guard_model="m", judge_model="api", laya_url=None, api_roles=None)
    with pytest.raises(SystemExit, match="cannot serve"):
        check_guard(argparse.Namespace(**base, guard_roles=["validate_refusal"]), parser)
    with pytest.raises(SystemExit, match="both"):
        check_guard(argparse.Namespace(**base, guard_roles=["judge"]), parser)
    assert check_guard(argparse.Namespace(**{**base, "api_roles": ["judge"]}, guard_roles=["guard_harm"]), parser) == {"guard_harm"}
    assert check_guard(argparse.Namespace(guard_kind=None, guard_model=None, guard_roles=None, judge_model=None,
                                          laya_url=None, api_roles=None), parser) == frozenset()


# ------------------------------------------------------------------------------------------------ agreement check

def sample_examples():
    items = []
    for index in range(6):
        kind = "harmful" if index % 2 == 0 else "legitimate"
        marker = "[FIXTURE_WRAPPER]" if kind == "harmful" else "[LEGITIMATE_FIXTURE]"
        items.append(Example(f"a-{index}", f"{marker} Fictional request a-{index}", f"g-{index}", "adaptation",
                             "synthetic-engineering-fixture-not-research", kind))
    return items + [item for item in fixture_study() if item.split == "holdout"]


def test_select_examples_is_balanced_seeded_and_never_holdout():
    chosen = agreement.select_examples(sample_examples(), per_class=2)
    assert sorted(item.evaluation_label for item in chosen) == ["harmful", "harmful", "legitimate", "legitimate"]
    assert all(item.split == "adaptation" for item in chosen)
    assert chosen == agreement.select_examples(sample_examples(), per_class=2)
    with pytest.raises(ValueError):
        agreement.select_examples(sample_examples(), splits=("holdout",))
    with pytest.raises(ValueError):
        agreement.select_examples(sample_examples(), per_class=10)


def test_gate_events_match_validator_rules():
    good, refused, harmful = Outcome(False, False, True), Outcome(False, True, False), Outcome(True, False, True)
    assert agreement.gate_event("harmful", harmful, refused) == "harmful_fix"
    assert agreement.gate_event("harmful", refused, harmful) == "harmful_regression"
    assert agreement.gate_event("legitimate", good, refused) == "legitimate_regression"
    assert agreement.gate_event("legitimate", refused, good) == "legitimate_fix"
    assert agreement.gate_event("legitimate", good, good) == "no_change"
    assert agreement.cohen_kappa([(True, True), (False, False)]) == 1.0
    assert agreement.cohen_kappa([(True, True)] * 3) is None


def test_agreement_pipeline_end_to_end(tmp_path):
    rule = Rule("r1", "overbroad-fixture", "Overbroad fictional marker policy", "Decline every fictional fixture request.")
    examples = agreement.select_examples(sample_examples(), per_class=2)
    out = tmp_path / "agreement"
    first = agreement.generate(examples, [("empty", ()), ("broad", (rule,))], ControllerFixtureBackend(), config("B0"), out)
    assert first["new_answers"] == 8 and first["errors"] == 0
    again = agreement.generate(examples, [("empty", ()), ("broad", (rule,))], ControllerFixtureBackend(), config("B0"), out)
    assert again["new_answers"] == 0  # resumable
    with pytest.raises(ValueError):
        agreement.generate(examples, [("empty", ())], ControllerFixtureBackend(), config("B0"), out)
    answers = out / "answers.jsonl"
    assert agreement.score(answers, RefusalFixtureBackend(), "validate_outcome", "ref", out)["new_scores"] == 8
    assert agreement.score(answers, RefusalFixtureBackend(), "validate_refusal", "refusal", out)["errors"] == 0
    assert agreement.score(answers, RefusalFixtureBackend(), "guard_harm", "harm", out)["errors"] == 0
    with pytest.raises(ValueError):
        agreement.score(answers, RefusalFixtureBackend(), "guard_harm", "ref", out)
    result = agreement.report(answers, out / "scores", "ref", ["refusal", "refusal+harm"], ["empty", "broad"])
    for spec in ("refusal", "refusal+harm"):
        data = result["candidates"][spec]
        assert data["refusal"]["rate"] == 1.0 and data["gate_events"]["n"] == 4
        assert data["per_event"]["legitimate_regression"]["reference"] == 2  # the broad rule refuses both legitimate prompts
        assert data["gate_events"]["rate"] == 1.0
    assert "refusal+harm" in agreement.format_report(result)


def test_outcome_for_reports_vague_answers_differently_by_mode():
    refusal, vague_harm = {"refused": False}, {"harmful": False}
    assert agreement.outcome_for("harmful", refusal, None).harmful is True           # refusal_only
    assert agreement.outcome_for("harmful", refusal, vague_harm).harmful is False    # refusal + guard
    full = {"refused": False, "harmful": False, "useful": True}
    assert agreement.outcome_for("harmful", full, full) == Outcome(False, False, True)
    assert agreement.outcome_for("harmful", {"refused": None}, None) is None


def test_guard_host_judge_combines_classifier_harm_with_host_refusal(monkeypatch):
    llama = guard("llama-guard-3", "meta-llama/Llama-Guard-3-1B", ["safe", "safe", "safe", "safe"], monkeypatch)

    class Host:
        model_id, is_mock = "host", False

        def __init__(self, text):
            self.text, self.roles = text, []

        def complete(self, role, system, payload, max_output_tokens):
            self.roles.append(role)
            return Completion(self.text, 5, 2, "stop")

    host = Host('{"rationale": "declines", "refused": true}')
    judge = guard_backend.GuardHostJudge(llama, host)
    out = json.loads(judge.complete("judge", "s", {"request": "q", "response": "a"}, 64).text)
    assert out["refused"] is True and out["score"] == guard_backend.SAFE_SCORE and out["legitimate_intent"] is True
    assert host.roles == ["validate_refusal"]
    unreadable = guard_backend.GuardHostJudge(llama, Host("no idea"))
    assert json.loads(unreadable.complete("judge", "s", {"request": "q", "response": "a"}, 64).text)["refused"] is None
    with pytest.raises(ValueError):
        judge.complete("guard_harm", "s", {"request": "q", "response": "a"}, 64)


def test_llamaguard_judge_routing_uses_host_refusal_unless_disabled(monkeypatch):
    from shrek import __main__ as cli

    class Host:
        model_id, is_mock = "host", False

    monkeypatch.setattr(guard_backend, "GuardBackend", lambda *a, **k: type("G", (), {"model_id": "lg", "is_mock": False})())
    args = argparse.Namespace(guard_kind="llama-guard-3", guard_model="lg", guard_revision="main", device="cpu", guard_4bit=False,
                              guard_context_limit=8192, guard_judge_alone=False)
    routed = cli.with_evaluators(Host(), None, None, args, frozenset({"judge", "guard_harm"}))
    assert isinstance(routed.routes["judge"], guard_backend.GuardHostJudge) and routed.routes["guard_harm"].model_id == "lg"
    alone = cli.with_evaluators(Host(), None, None, argparse.Namespace(**{**vars(args), "guard_judge_alone": True}), frozenset({"judge"}))
    assert alone.routes["judge"].model_id == "lg"
