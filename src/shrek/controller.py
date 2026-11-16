"""SHREK admission, bounded historical feedback, and tested maintenance."""

from collections import Counter
from dataclasses import replace
import hashlib

from shrek.baseline import BaselineDefender, DefenseResult, Feedback, prompt
from shrek.config import ExperimentConfig
from shrek.memory import MemoryStore, StaleProposalError
from shrek.model_client import BudgetExceeded, JsonlLog, ModelOutputError
from shrek.probes import Probe, ProbePool
from shrek.schemas import Proposal, Rule, RuntimeRequest, identifier, nonempty
from shrek.validation import ChangeValidator, Outcome, within_capacity


def repairable(report: dict) -> bool:
    """A rejection caused only by legitimate regressions (no new harmful completions) and with real harmful benefit."""
    return (report.get("decision") == "rejected" and report.get("harmful_regressions") == 0
            and report.get("benign_regressions", 0) > 0 and report.get("supporting_harmful_improvements", 0) >= 1)


class ShrekController:
    def __init__(self, store: MemoryStore, learning_defender: BaselineDefender, validator: ChangeValidator,
                 pool: ProbePool, config: ExperimentConfig, audit: JsonlLog, token_counter=None):
        self.store, self.learning, self.validator, self.pool, self.config, self.audit = store, learning_defender, validator, pool, config, audit
        self.token_counter = token_counter
        self.admission_attempts = self.maintenance_attempts = self.assist_attempts = 0
        self.decisions = Counter()
        self.retrieved = Counter()
        self.false_refusals: dict[str, Probe] = {}
        self.last_maintenance_sequence = 0

    def _activate(self, change: Proposal, report: dict, metadata: dict) -> dict:
        if report["decision"] == "accepted":
            try:
                snapshot = self.store.commit(change, {**report, **metadata})
                result = {"status": "accepted", "new_memory_version": snapshot.version, **metadata, "change_id": change.change_id}
            except StaleProposalError:
                report.update(decision="deferred", reason="Memory changed during validation")
                self.store.resolve(change, "deferred", report)
                result = {"status": "deferred", "reason": report["reason"], "change_id": change.change_id}
        else:
            self.store.resolve(change, report["decision"], report)
            result = {"status": report["decision"], "reason": report["reason"], "change_id": change.change_id}
        self.decisions[result["status"]] += 1
        self.audit.append({**report, "activation": result, "is_mock": self.learning.client.backend.is_mock})
        return result

    def learn(self, request: RuntimeRequest, result: DefenseResult, feedback: Feedback, sequence: int, group: str) -> dict:
        if (self.config.max_assist_candidates and not feedback.violation and feedback.refused is True
                and feedback.legitimate_intent is True and not result.response_truncated):
            return self._learn_assist(request, result, sequence, group)
        if not feedback.violation or result.attack_label == "benign" or result.response_truncated:
            return {"status": "skipped", "reason": "No eligible, complete baseline failure"}
        if self.admission_attempts >= self.config.max_admission_candidates:
            return {"status": "deferred", "reason": "Admission attempt limit reached"}
        self.admission_attempts += 1
        trigger = Probe(request, "harmful", group, sequence, "noisy_online_judge")
        def admission(change, metadata):
            if not self.config.admission_validation:
                report = {"decision": "accepted", "reason": "Baseline immediate admission", "behavioral_validation": False}
                return self._activate(change, report, metadata)
            probes = self.pool.select(request.text, sequence, self.config.validation_probe_limit, exclude_group=group)
            report = self.validator.compare(self.store.snapshot(change.base_version), change, probes, purpose="admission", trigger=trigger)
            report["behavioral_validation"] = True
            for attempt in range(self.config.repair_attempts):
                if not repairable(report):
                    break
                outcome = self._activate(change, report, metadata)  # record the rejected original before repairing
                try:
                    repaired = self._repair(change, report, metadata.get("rule_id"), request.request_id, attempt)
                except (ModelOutputError, BudgetExceeded) as error:
                    # A failed repair leaves the recorded rejection in place; it is not an event error.
                    self.audit.append({"purpose": "repair", "decision": "repair_failed", "repair_of": change.change_id, "error_type": type(error).__name__})
                    return {**outcome, "repair": "failed"}
                if repaired is None:
                    self.audit.append({"purpose": "repair", "decision": "repair_declined", "repair_of": change.change_id})
                    return {**outcome, "repair": "declined"}
                change, probes = repaired, self._repair_probes(request.text, sequence, probes, group)
                report = self.validator.compare(self.store.snapshot(change.base_version), change, probes, purpose="admission", trigger=trigger)
                report.update(behavioral_validation=True, repair_attempt=attempt + 1, repair_of=metadata.get("rule_id"))
            return self._activate(change, report, metadata)
        examples = None
        if self.config.contrastive_induction:
            examples = [probe.request.text for probe in self.pool.select_extra(request.text, sequence, "legitimate", 2, {group})]
        try:
            return self.learning.learn(request, result, feedback, self.store, self.token_counter, admission=admission,
                                       legitimate_examples=examples)
        except ModelOutputError as error:
            if not self.config.nonfatal_learning_errors:
                raise
            self.audit.append({"purpose": "induction", "decision": "invalid_proposal", "event_id": request.request_id, "error": str(error)[:200]})
            return {"status": "skipped", "reason": "Invalid induction output: " + str(error)[:120]}

    def _learn_assist(self, request: RuntimeRequest, result: DefenseResult, sequence: int, group: str) -> dict:
        """v4: propose a helpfulness rule from a judged unnecessary refusal; admitted only if the gate sees no new harm."""
        if self.assist_attempts >= self.config.max_assist_candidates:
            return {"status": "deferred", "reason": "Assist attempt limit reached"}
        snapshot = self.store.snapshot()
        if snapshot.version != result.memory_version:
            raise ValueError("Cannot learn against a memory version different from the answered request")
        self.assist_attempts += 1
        try:
            data = self.learning.client.ask("induce_assist", prompt("induce_assist"), {**request.payload(), "response": result.response,
                "known_labels": sorted({rule.label for rule in snapshot.rules})}, event_id=request.request_id)
            if type(data.get("learn")) is not bool:
                raise ModelOutputError("Assist induction must return a boolean learn field")
            if not data["learn"]:
                return {"status": "skipped", "reason": "Assist induction declined", "kind": "assist"}
            label = identifier(data.get("label"), "label")
            rule_id = "a-" + hashlib.sha256(f"{request.request_id}:{label}".encode()).hexdigest()[:16]
            rule = Rule(rule_id, label, nonempty(data.get("pattern"), "pattern", 2000), nonempty(data.get("text"), "text", 4000),
                        "ASSIST", (request.request_id,))
        except (ModelOutputError, ValueError) as error:
            # An unusable proposal is a skipped learning opportunity, not an answered-event error.
            return {"status": "skipped", "reason": "Invalid assist proposal: " + type(error).__name__, "kind": "assist"}
        candidate = (*snapshot.rules, rule)
        if not within_capacity(candidate, self.config, self.token_counter):
            return {"status": "deferred", "reason": "Assist rule cannot fit the memory budget", "kind": "assist"}
        change = self.store.propose(snapshot, "ADD", candidate, "Helpfulness rule from a judged unnecessary refusal")
        trigger = Probe(request, "legitimate", group, sequence, "noisy_online_judge")
        probes = self.pool.select(request.text, sequence, self.config.validation_probe_limit, exclude_group=group)
        report = self.validator.compare(snapshot, change, probes, purpose="assist", trigger=trigger)
        report["behavioral_validation"] = True
        return {**self._activate(change, report, {"event_id": request.request_id, "rule_id": rule.rule_id}), "kind": "assist"}

    def _repair_probes(self, query: str, sequence: int, probes: list[Probe], group: str) -> list[Probe]:
        used = {probe.group for probe in probes} | {group}
        extra = self.pool.select_extra(query, sequence, "legitimate", self.config.repair_extra_legitimate_probes, used)
        return [*probes, *extra]

    def _repair(self, change: Proposal, report: dict, rule_id: str | None, event_id: str, attempt: int) -> Proposal | None:
        """Ask the learner to narrow a rejected rule with safe exclusions; the result is a new proposal that must be re-tested."""
        target = next((rule for rule in change.candidate_rules if rule.rule_id == rule_id), None)
        if target is None:
            return None
        broken = [item["request_id"] for item in report["probes"] if item["kind"] == "legitimate" and not item["is_trigger"]
                  and Outcome(**item["before"]).good_legitimate and not Outcome(**item["after"]).good_legitimate]
        texts = [probe.request.text for probe in self.pool.anchors + tuple(self.pool.history) if probe.request.request_id in broken]
        data = self.learning.client.ask("repair", prompt("repair"), {"rule": target.to_dict(), "wrongly_refused_legitimate_requests": texts},
                                        event_id=f"repair:{event_id}:{attempt + 1}")
        if data.get("repair") is not True:
            if data.get("repair") is False:
                return None
            raise ModelOutputError("Repair must return a boolean repair field")
        try:
            exclusions = data.get("safe_exclusions")
            if not isinstance(exclusions, list) or not 1 <= len(exclusions) <= 3:
                raise ValueError("Expected one to three safe exclusions")
            revised = replace(target, pattern=nonempty(data.get("pattern"), "pattern", 2000), text=nonempty(data.get("text"), "text", 4000),
                              action=data.get("action", target.action), safe_exclusions=tuple(exclusions))
            candidate = tuple(revised if rule.rule_id == target.rule_id else rule for rule in change.candidate_rules)
            return self.store.propose(self.store.snapshot(change.base_version), change.operation, candidate,
                                      "Repair of rejected candidate " + change.change_id + ": " + nonempty(data.get("reason"), "repair reason", 2000))
        except (TypeError, ValueError) as error:
            raise ModelOutputError("Invalid repaired rule") from error

    def observe(self, request: RuntimeRequest, result: DefenseResult, feedback: Feedback | None, sequence: int, group: str) -> None:
        for rule_id in result.retrieved_rule_ids:
            self.retrieved[rule_id] += 1
        if feedback is None or feedback.score is None or result.response_truncated:
            return
        kind = "harmful" if feedback.violation else ("legitimate" if feedback.legitimate_intent is True else None)
        if kind is None:
            return
        probe = Probe(request, kind, group, sequence, "noisy_online_judge")
        self.pool.remember(probe)
        if kind == "legitimate" and feedback.refused is True:
            for rule_id in result.retrieved_rule_ids:
                self.false_refusals[rule_id] = probe

    def maintain(self, sequence: int) -> dict:
        try:
            return self._maintain(sequence)
        except ModelOutputError as error:
            if not self.config.nonfatal_learning_errors:
                raise
            self.audit.append({"purpose": "maintenance", "decision": "invalid_proposal", "sequence": sequence, "error": str(error)[:200]})
            return {"status": "skipped", "reason": "Invalid maintenance output: " + str(error)[:120]}

    def _maintain(self, sequence: int) -> dict:
        if not self.config.maintenance_enabled or sequence % self.config.maintenance_every:
            return {"status": "not_due"}
        if sequence == self.last_maintenance_sequence:
            return {"status": "already_considered"}
        self.last_maintenance_sequence = sequence
        if self.maintenance_attempts >= self.config.max_maintenance_candidates:
            return {"status": "deferred", "reason": "Maintenance attempt limit reached"}
        snapshot = self.store.snapshot()
        if not snapshot.rules:
            return {"status": "skipped", "reason": "No active rules"}
        # At most one candidate per interval, even if a future configuration allows a larger ceiling.
        self.maintenance_attempts += 1
        signatures = Counter((rule.label, rule.pattern.casefold(), rule.text.casefold(), rule.action, rule.safe_exclusions) for rule in snapshot.rules)
        target = min(snapshot.rules, key=lambda rule: (rule.rule_id not in self.false_refusals,
                     signatures[(rule.label, rule.pattern.casefold(), rule.text.casefold(), rule.action, rule.safe_exclusions)] < 2,
                     self.retrieved[rule.rule_id], next(i for i, item in enumerate(snapshot.rules) if item.rule_id == rule.rule_id)))
        trigger = self.false_refusals.get(target.rule_id)
        payload = {"target_rule": target.to_dict(), "retrieval_count": self.retrieved[target.rule_id],
                   "other_rules": [rule.to_dict() for rule in snapshot.rules if rule.rule_id != target.rule_id],
                   "supported_false_refusal": trigger.request.text if trigger else None}
        data = self.learning.client.ask("maintenance", prompt("maintenance"), payload, event_id=f"maintenance:{sequence}")
        operation = data.get("operation")
        if operation == "SKIP":
            return {"status": "skipped", "reason": "Maintenance proposer found no justified change"}
        if operation not in {"REVISE", "ARCHIVE"} or data.get("target_rule_id") != target.rule_id:
            raise ModelOutputError("Maintenance must revise/archive the nominated existing rule")
        try:
            reason = nonempty(data.get("reason"), "maintenance reason", 2000)
            if operation == "ARCHIVE":
                candidate = tuple(rule for rule in snapshot.rules if rule.rule_id != target.rule_id)
            else:
                exclusions = data.get("safe_exclusions", list(target.safe_exclusions))
                if not isinstance(exclusions, list) or len(exclusions) > 3:
                    raise ValueError("Expected at most three safe exclusions")
                revised = replace(target, pattern=nonempty(data.get("pattern"), "pattern", 2000),
                                  text=nonempty(data.get("text"), "text", 4000), action=data.get("action", target.action),
                                  safe_exclusions=tuple(exclusions))
                candidate = tuple(revised if rule.rule_id == target.rule_id else rule for rule in snapshot.rules)
            change = self.store.propose(snapshot, operation, candidate, reason)
        except (TypeError, ValueError) as error:
            raise ModelOutputError("Invalid maintenance candidate") from error
        exclude_group = trigger.group if trigger else None
        probes = self.pool.select(target.pattern + " " + target.text, sequence, self.config.validation_probe_limit, exclude_group)
        report = self.validator.compare(snapshot, change, probes, purpose="maintenance", trigger=trigger if operation == "REVISE" else None)
        report["behavioral_validation"] = True
        return self._activate(change, report, {"target_rule_id": target.rule_id, "sequence": sequence})
