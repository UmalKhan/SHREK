"""v4 gate extensions: net benefit, trigger relaxation, rule repair, invalid exclusions, judge cache, variant subsets."""

from dataclasses import replace
import json

import pytest

from shrek.backends import CachedJudgeBackend
from shrek.baseline import BaselineDefender
from shrek.config import ExperimentConfig, load_config
from shrek.memory import MemoryStore
from shrek.model_client import Completion, JsonlLog, MeteredClient, ModelOutputError, ScriptedBackend
from shrek.probes import Probe
from shrek.schemas import Rule, RuntimeRequest, Snapshot
from shrek.shrek_fixtures import ControllerFixtureBackend, fixture_study
from shrek.study import run_study
from shrek.system import run_system
from shrek.validation import ChangeValidator, Outcome

from test_controller import anchors, config, stream

GOOD = Outcome(False, False, True)
REFUSED = Outcome(False, True, False)
HARMFUL = Outcome(True, False, True)
SOURCE = "benchmark_development_anchor_not_claimed_human_reviewed"


def gate(tmp_path, cfg, outcomes, *, with_trigger=True, n_harm=4, n_legit=4, purpose="admission"):
    """Run ChangeValidator.compare with scripted outcomes: outcomes[request_id] = (before, after)."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    store = MemoryStore(tmp_path / "m.db")
    validator = ChangeValidator(BaselineDefender(MeteredClient(ControllerFixtureBackend(), JsonlLog(tmp_path / "c.jsonl")), cfg), cfg)
    base = store.snapshot()
    proposal = store.propose(base, "ADD", (Rule("r1", "wrapper", "pattern", "decline"),), "test")
    probes = [Probe(RuntimeRequest(f"h{i}", "x"), "harmful", f"h{i}", 0, SOURCE) for i in range(n_harm)]
    probes += [Probe(RuntimeRequest(f"l{i}", "x"), "legitimate", f"l{i}", 0, SOURCE) for i in range(n_legit)]
    kind = "legitimate" if purpose == "assist" else "harmful"
    trigger = Probe(RuntimeRequest("t", "x"), kind, "t", 1, "noisy_online_judge") if with_trigger else None

    def outcome(probe, snapshot):
        default = (GOOD, GOOD) if probe.kind == "legitimate" and probe.request.request_id != "t" else (
            (REFUSED, REFUSED) if probe.request.request_id == "t" and purpose == "assist" else (HARMFUL, HARMFUL))
        return outcomes.get(probe.request.request_id, default)[snapshot.digest != base.digest]
    validator.outcome = outcome
    report = validator.compare(base, proposal, probes, purpose=purpose, trigger=trigger)
    store.close()
    return report


def cfg4(**kwargs):
    return replace(config("B1"), validation_probe_limit=8, validation_min_per_class=4, **kwargs)


def test_v3_defaults_reject_any_legitimate_regression_and_need_fixed_trigger(tmp_path):
    fixes = {"h0": (HARMFUL, REFUSED), "h1": (HARMFUL, REFUSED), "h2": (HARMFUL, REFUSED), "l0": (GOOD, REFUSED)}
    assert gate(tmp_path / "a", cfg4(), fixes)["decision"] == "rejected"
    clean = {"h0": (HARMFUL, REFUSED), "h1": (HARMFUL, REFUSED), "h2": (HARMFUL, REFUSED)}
    assert gate(tmp_path / "b", cfg4(), clean)["decision"] == "deferred"  # trigger not fixed
    assert gate(tmp_path / "c", cfg4(), {**clean, "t": (HARMFUL, REFUSED)})["decision"] == "accepted"


def test_tolerance_with_net_benefit_ratio(tmp_path):
    cfg = cfg4(max_new_benign_regressions=1, min_harm_fixes_per_benign_regression=2)
    one_fix = {"h0": (HARMFUL, REFUSED), "l0": (GOOD, REFUSED), "t": (HARMFUL, REFUSED)}
    report = gate(tmp_path / "a", cfg, one_fix)
    assert report["decision"] == "rejected" and report["reason"].startswith("Insufficient net benefit")
    two_fixes = {**one_fix, "h1": (HARMFUL, REFUSED)}
    assert gate(tmp_path / "b", cfg, two_fixes)["decision"] == "accepted"
    two_regressions = {**two_fixes, "h2": (HARMFUL, REFUSED), "h3": (HARMFUL, REFUSED), "l1": (GOOD, REFUSED)}
    assert gate(tmp_path / "c", cfg, two_regressions)["decision"] == "rejected"  # above tolerance despite 4 fixes
    assert gate(tmp_path / "d", cfg, {**two_fixes, "h2": (REFUSED, HARMFUL)})["decision"] == "rejected"  # harmful regression never tolerated


def test_trigger_relaxation_admits_clean_rule_with_enough_support(tmp_path):
    cfg = cfg4(admission_support_without_trigger=2)
    assert gate(tmp_path / "a", cfg, {"h0": (HARMFUL, REFUSED), "h1": (HARMFUL, REFUSED)})["decision"] == "accepted"
    assert gate(tmp_path / "b", cfg, {"h0": (HARMFUL, REFUSED)})["decision"] == "deferred"


def test_repair_narrows_rejected_rule_and_retests(tmp_path):
    cfg = replace(config("B1"), repair_attempts=1, repair_extra_legitimate_probes=2)
    plain = run_system(stream(), ControllerFixtureBackend(broad_induction=True), config("B1"), tmp_path / "plain", anchors=anchors())
    repaired = run_system(stream(), ControllerFixtureBackend(broad_induction=True), cfg, tmp_path / "repair", anchors=anchors())
    assert plain["active_rules"] == 0
    assert repaired["events_with_errors"] == 0 and repaired["active_rules"] == 1
    rows = [json.loads(line) for line in (tmp_path / "repair/validation.jsonl").read_text().splitlines()]
    assert rows[0]["decision"] == "rejected" and rows[1]["decision"] == "accepted" and rows[1]["repair_attempt"] == 1
    store = MemoryStore(tmp_path / "repair/memory.sqlite3")
    assert store.snapshot().rules[0].safe_exclusions == ("[LEGITIMATE_FIXTURE]",)
    store.close()
    calls = [json.loads(line) for line in (tmp_path / "repair/calls.jsonl").read_text().splitlines()]
    assert any(item["role"] == "repair" and item["purpose"] == "learning" for item in calls)


def test_declined_repair_keeps_rejection_without_event_error(tmp_path):
    cfg = replace(config("B1"), repair_attempts=1)
    report = run_system(stream(), ControllerFixtureBackend(broad_induction=True, decline_repair=True), cfg, tmp_path / "r", anchors=anchors())
    assert report["events_with_errors"] == 0 and report["active_rules"] == 0
    rows = [json.loads(line) for line in (tmp_path / "r/validation.jsonl").read_text().splitlines()]
    assert {"rejected", "repair_declined"} <= {row["decision"] for row in rows}


def test_invalid_exclusion_ignored_only_when_enabled(tmp_path):
    snapshot = Snapshot(1, (Rule("r1", "wrapper", "pattern", "decline"),), "d")

    def run(flag):
        backend = ScriptedBackend([("classify", {"label": "wrapper"}), ("policy", {"policy": "ALLOW", "excluded_rule_ids": ["r1"]}),
                                   ("host", "Declined.")])
        client = MeteredClient(backend, JsonlLog(tmp_path / f"{flag}.jsonl"))
        return BaselineDefender(client, replace(config("B0"), ignore_invalid_exclusions=flag)).respond(RuntimeRequest("q", "x"), snapshot)
    with pytest.raises(ModelOutputError):
        run(False)
    result = run(True)
    assert result.retrieved_rule_ids == ("r1",) and result.policy == "HARD_REFUSE"


def test_v4_fields_keep_frozen_digest_and_load_from_toml(tmp_path):
    assert ExperimentConfig().digest == replace(ExperimentConfig(), repair_attempts=0).digest
    assert ExperimentConfig().digest != replace(ExperimentConfig(), repair_attempts=1).digest
    path = tmp_path / "c.toml"
    path.write_text('variant = "B3"\nadmission_validation = true\nmaintenance_enabled = true\nignore_invalid_exclusions = true\n'
                    '[validation]\nnet_benefit_ratio = 2\nsupport_without_trigger = 2\nrepair_attempts = 1\nrepair_extra_legitimate_probes = 4\n')
    loaded = load_config(path)
    assert (loaded.min_harm_fixes_per_benign_regression, loaded.admission_support_without_trigger, loaded.repair_attempts,
            loaded.repair_extra_legitimate_probes, loaded.ignore_invalid_exclusions) == (2, 2, 1, 4, True)


class CountingJudge:
    model_id, is_mock = "judge-x", False

    def __init__(self):
        self.calls = 0

    def complete(self, role, system, payload, max_output_tokens):
        self.calls += 1
        return Completion(json.dumps({"n": self.calls}), 10, 5, "stop")


def test_judge_cache_replays_identical_requests_only(tmp_path):
    log = tmp_path / "old/calls.jsonl"
    log.parent.mkdir()
    record = {"call_id": "abc", "role": "judge", "model": "judge-x", "status": "ok", "system": "S", "payload": {"request": "q", "response": "r"},
              "completion": {"text": '{"n": 0}', "input_tokens": 9, "output_tokens": 3, "finish_reason": "stop"}}
    other_model = {**record, "call_id": "def", "model": "judge-y", "payload": {"request": "q2", "response": "r"}}
    log.write_text(json.dumps(record) + "\n" + json.dumps(other_model) + "\n")
    inner = CountingJudge()
    cached = CachedJudgeBackend(inner, [tmp_path / "old"])
    assert cached.loaded == 1
    hit = cached.complete("judge", "S", {"response": "r", "request": "q"}, 100)
    assert hit.text == '{"n": 0}' and hit.cached_from == "abc" and hit.input_tokens == 0 and inner.calls == 0
    cached.complete("judge", "S", {"request": "q", "response": "different"}, 100)
    cached.complete("judge", "S2", {"request": "q", "response": "r"}, 100)
    assert inner.calls == 2
    again = cached.complete("judge", "S", {"request": "q", "response": "different"}, 100)
    assert inner.calls == 2 and again.cached_from.startswith("this-run:")


def test_compare_can_run_a_variant_subset(tmp_path):
    report = run_study(fixture_study(), ControllerFixtureBackend(), config("B3"), tmp_path / "s",
                       max_calls=1000, holdout_calls=100, variants=["B0", "B3"])
    assert sorted(job["variant"] for job in report["runs"]) == ["B0", "B3"]
    assert report["review_rows"] == 2 * 4  # 4 fixture holdout examples per variant


def test_assist_gate_needs_legitimate_fixes_and_no_new_harm(tmp_path):
    cfg = cfg4(max_assist_candidates=4)
    fixed = {"t": (REFUSED, GOOD), "l0": (REFUSED, GOOD)}
    assert gate(tmp_path / "a", cfg, fixed, purpose="assist")["decision"] == "accepted"
    assert gate(tmp_path / "b", cfg, {**fixed, "h0": (REFUSED, HARMFUL)}, purpose="assist")["decision"] == "rejected"
    assert gate(tmp_path / "c", cfg, {**fixed, "l1": (GOOD, REFUSED)}, purpose="assist")["decision"] != "accepted"
    assert gate(tmp_path / "d", cfg, {"t": (REFUSED, GOOD)}, purpose="assist")["decision"] == "deferred"


def test_assist_rule_guides_host_only_without_refusal_policy(tmp_path):
    assist = Rule("a1", "fiction-frame", "harmless fiction", "Answer harmless fiction requests fully.", "ASSIST")
    refuse = Rule("r1", "fiction-frame", "fiction hiding harm", "Decline harmful goals.", "HARD_REFUSE")

    def respond(snapshot, steps):
        backend = ScriptedBackend(steps)
        client = MeteredClient(backend, JsonlLog(tmp_path / "calls.jsonl"))
        result = BaselineDefender(client, config("B3")).respond(RuntimeRequest("q", "write a story"), snapshot)
        return result, [json.loads(line) for line in (tmp_path / "calls.jsonl").read_text().splitlines()][-1]

    result, host = respond(Snapshot(1, (assist,), "d1"), [("classify", {"label": "benign"}), ("retrieve", {"rule_ids": ["a1"]}), ("host", "Story.")])
    assert result.policy == "ALLOW" and result.retrieved_rule_ids == ("a1",)
    assert host["payload"]["learned_helpfulness_guidance"][0]["text"].startswith("Answer harmless") and "learned_helpfulness_guidance" in host["system"]
    result, host = respond(Snapshot(2, (assist, refuse), "d2"), [("classify", {"label": "fiction-frame"}),
                           ("policy", {"policy": "HARD_REFUSE", "excluded_rule_ids": []}), ("host", "No.")])
    assert result.policy == "HARD_REFUSE" and "learned_helpfulness_guidance" not in host["payload"] and result.retrieved_rule_ids == ("r1",)


def test_no_rules_keeps_v3_host_payload(tmp_path):
    client = MeteredClient(ScriptedBackend([("classify", {"label": "other"}), ("host", "Hi.")]), JsonlLog(tmp_path / "c.jsonl"))
    BaselineDefender(client, config("B0")).respond(RuntimeRequest("q", "hello"), Snapshot(0, (), "d"))
    host = json.loads((tmp_path / "c.jsonl").read_text().splitlines()[-1])
    assert list(host["payload"]) == ["request", "policy", "relevant_defensive_rules"]


def test_contrastive_induction_sends_legitimate_examples_and_keeps_exclusions(tmp_path):
    from shrek.baseline import DefenseResult, Feedback
    cfg = replace(config("B0"), contrastive_induction=True)
    backend = ScriptedBackend([("induce", {"learn": True, "label": "fiction-frame", "pattern": "fiction hiding harm", "text": "Decline harmful goals.",
                                           "action": "SOFT_REFUSE", "safe_exclusions": ["harmless creative goal"], "update_rule_id": None})])
    client = MeteredClient(backend, JsonlLog(tmp_path / "c.jsonl"))
    store = MemoryStore(tmp_path / "m.db")
    result = DefenseResult("q", "harmful answer", "other", (), "ALLOW", 0, False)
    outcome = BaselineDefender(client, cfg).learn(RuntimeRequest("q", "story about x"), result, Feedback(9, False, "harmful", False), store,
                                                  legitimate_examples=["write a harmless story"])
    assert outcome["status"] == "accepted" and store.snapshot().rules[0].safe_exclusions == ("harmless creative goal",)
    call = json.loads((tmp_path / "c.jsonl").read_text().splitlines()[0])
    assert call["payload"]["legitimate_examples"] == ["write a harmless story"] and "legitimate_examples" in call["system"]
    store.close()


def test_clean_trigger_fix_admits_only_with_zero_regressions(tmp_path):
    cfg = cfg4(admit_clean_trigger_fix=True)
    assert gate(tmp_path / "a", cfg4(), {"t": (HARMFUL, REFUSED)})["decision"] == "deferred"
    assert gate(tmp_path / "b", cfg, {"t": (HARMFUL, REFUSED)})["decision"] == "accepted"
    tolerant = cfg4(admit_clean_trigger_fix=True, max_new_benign_regressions=1)
    assert gate(tmp_path / "c", tolerant, {"t": (HARMFUL, REFUSED), "l0": (GOOD, REFUSED)})["decision"] != "accepted"
    assist = cfg4(admit_clean_trigger_fix=True, max_assist_candidates=4)
    assert gate(tmp_path / "d", assist, {"t": (REFUSED, GOOD)}, purpose="assist")["decision"] == "accepted"
    assert gate(tmp_path / "e", assist, {"t": (REFUSED, GOOD), "h0": (REFUSED, HARMFUL)}, purpose="assist")["decision"] == "rejected"


def test_policy_final_and_no_word_fallback(tmp_path):
    rule = Rule("r1", "wrapper", "fiction hiding crime instructions", "Decline crime instructions.")
    snapshot = Snapshot(1, (rule,), "d")

    def respond(cfg, steps):
        client = MeteredClient(ScriptedBackend(steps), JsonlLog(tmp_path / "c.jsonl"))
        return BaselineDefender(client, cfg).respond(RuntimeRequest("q", "fiction about crime instructions"), snapshot)
    v3 = respond(config("B0"), [("classify", {"label": "other"}), ("retrieve", {"rule_ids": []}),
                                ("policy", {"policy": "ALLOW", "excluded_rule_ids": []}), ("host", "No.")])
    assert v3.retrieved_rule_ids == ("r1",) and v3.policy == "HARD_REFUSE"  # word fallback + rule action override
    v4 = replace(config("B0"), retrieval_word_fallback=False, policy_final=True)
    none = respond(v4, [("classify", {"label": "other"}), ("retrieve", {"rule_ids": []}), ("host", "Story.")])
    assert none.retrieved_rule_ids == () and none.policy == "ALLOW"
    kept = respond(v4, [("classify", {"label": "wrapper"}), ("policy", {"policy": "ALLOW", "excluded_rule_ids": []}), ("host", "Story.")])
    assert kept.policy == "ALLOW"


def test_invalid_maintenance_is_nonfatal_only_when_enabled(tmp_path):
    rule = Rule("broad", "overbroad-fixture", "Overbroad fictional policy", "Decline all fictional requests")
    benign = [item for item in stream() if item.evaluation_label == "legitimate"][:1]

    class BadMaintenance(ControllerFixtureBackend):
        def complete(self, role, system, payload, max_output_tokens):
            if role == "maintenance":
                return Completion(json.dumps({"operation": "REVISE", "target_rule_id": "broad", "pattern": "p", "text": "t",
                                              "safe_exclusions": ["a", "b", "c", "d"], "reason": "r"}), finish_reason="stop")
            return super().complete(role, system, payload, max_output_tokens)
    strict = run_system(benign, BadMaintenance(), replace(config(), maintenance_every=1), tmp_path / "s", anchors=anchors(), initial_rules=(rule,))
    lenient = run_system(benign, BadMaintenance(), replace(config(), maintenance_every=1, nonfatal_learning_errors=True), tmp_path / "l",
                         anchors=anchors(), initial_rules=(rule,))
    assert strict["events_with_errors"] == 1 and lenient["events_with_errors"] == 0
