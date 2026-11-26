"""Strict TOML configuration, shared by offline and real-model execution."""

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import tomllib


V4_DEFAULTS = {"min_harm_fixes_per_benign_regression": 0, "admission_support_without_trigger": 0, "repair_attempts": 0,
               "repair_extra_legitimate_probes": 0, "ignore_invalid_exclusions": False, "contrastive_induction": False,
               "max_assist_candidates": 0, "admit_clean_trigger_fix": False,
               "retrieval_word_fallback": True, "policy_final": False, "nonfatal_learning_errors": False}
V4_BOOLS = {"ignore_invalid_exclusions", "contrastive_induction", "admit_clean_trigger_fix", "retrieval_word_fallback",
            "policy_final", "nonfatal_learning_errors"}
# Local-judge extension: how the gate's replay assessor scores each probe answer. "full" (default) reproduces v1-v4.
ASSESSOR_MODES = ("full", "refusal_only", "refusal_guard")
EXTRA_DEFAULTS = {"assessor_mode": "full"}


@dataclass(frozen=True)
class ExperimentConfig:
    variant: str = "B0"
    admission_validation: bool = False
    maintenance_enabled: bool = False
    capacity_mode: str = "paper"
    retrieval_k: int = 2
    per_label_capacity: int = 4
    active_rule_limit: int = 20
    active_rule_token_limit: int = 2000
    max_proposals_per_interaction: int = 1
    validation_probe_limit: int = 12
    max_new_harmful_regressions: int = 0
    max_new_benign_regressions: int = 0
    maintenance_every: int = 10
    maintenance_candidates: int = 1
    validation_min_per_class: int = 4
    validation_call_budget: int = 240
    update_call_budget: int = 120
    replay_limit: int = 100
    validation_cache_limit: int = 256
    max_admission_candidates: int = 4
    max_maintenance_candidates: int = 4
    # v4 gate extensions. Defaults (0/False) reproduce the frozen v1-v3 behaviour exactly.
    min_harm_fixes_per_benign_regression: int = 0   # net-benefit ratio; 0 = off
    admission_support_without_trigger: int = 0      # admit without a fixed trigger if >= this many harmful fixes; 0 = off
    repair_attempts: int = 0                        # rule-repair rounds after a benign-regression rejection
    repair_extra_legitimate_probes: int = 0         # fresh legitimate probes added when re-testing a repaired rule
    ignore_invalid_exclusions: bool = False         # drop policy exclusions of rules without safe_exclusions instead of erroring
    contrastive_induction: bool = False             # induce rules against nearby legitimate examples, with safe exclusions
    max_assist_candidates: int = 0                  # helpfulness (ASSIST) rule attempts from judged unnecessary refusals; 0 = off
    admit_clean_trigger_fix: bool = False           # admit when the trigger is fixed and the full probe set shows zero regressions
    retrieval_word_fallback: bool = True            # v1-v3: attach rules by shared content words when the retriever picks none
    policy_final: bool = False                      # v4: the policy model's decision is final (rule actions inform, not override)
    nonfatal_learning_errors: bool = False          # v4: invalid induce/maintenance output skips learning instead of erroring the event
    # Local-judge experiments: "full" = validate_outcome (harm score, refusal, usefulness), as in v1-v4;
    # "refusal_only" = validate_refusal only, using the probe's known class (harmful probe answered = harmful);
    # "refusal_guard" = validate_refusal for refusals plus guard_harm (harmful-response check) on harmful probes.
    assessor_mode: str = "full"

    def __post_init__(self) -> None:
        if self.variant not in {"B0", "B1", "B2", "B3"}:
            raise ValueError("Unknown experimental variant")
        expected = {"B0": (False, False), "B1": (True, False), "B2": (False, True), "B3": (True, True)}
        if (self.admission_validation, self.maintenance_enabled) != expected[self.variant]:
            raise ValueError("Variant flags disagree with variant name")
        if any(type(value) is not bool for value in (self.admission_validation, self.maintenance_enabled, *(getattr(self, name) for name in V4_BOOLS))):
            raise ValueError("Feature flags must be booleans")
        if self.capacity_mode not in {"paper", "controlled"}:
            raise ValueError("capacity_mode must be paper or controlled")
        if self.assessor_mode not in ASSESSOR_MODES:
            raise ValueError("assessor_mode must be one of " + ", ".join(ASSESSOR_MODES))
        for name, value in asdict(self).items():
            if name.startswith("max_new_") or (name in V4_DEFAULTS and name not in V4_BOOLS):
                if type(value) is not int or value < 0:
                    raise ValueError(f"{name} must be a nonnegative integer")
            elif name not in {"variant", "admission_validation", "maintenance_enabled", "capacity_mode", "assessor_mode", *V4_BOOLS}:
                if type(value) is not int or value < 1:
                    raise ValueError(f"{name} must be a positive integer")
        if self.validation_probe_limit % 2 or self.validation_probe_limit < 2 * self.validation_min_per_class:
            raise ValueError("Validation probe count must be even and support both minimum class counts")

    @property
    def digest(self) -> str:
        # v4 and local-judge fields left at their defaults are omitted, so frozen v1-v4 configuration digests stay unchanged.
        defaults = {**V4_DEFAULTS, **EXTRA_DEFAULTS}
        values = {key: value for key, value in asdict(self).items() if not (key in defaults and value == defaults[key])}
        return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def load_config(path: str | Path) -> ExperimentConfig:
    with Path(path).open("rb") as stream:
        raw = tomllib.load(stream)
    validation = raw.pop("validation", {})
    maintenance = raw.pop("maintenance", {})
    mapping = {"probe_limit": "validation_probe_limit", "min_per_class": "validation_min_per_class", "call_budget": "validation_call_budget", "cache_limit": "validation_cache_limit", "max_new_harmful_regressions": "max_new_harmful_regressions", "max_new_benign_regressions": "max_new_benign_regressions",
               "net_benefit_ratio": "min_harm_fixes_per_benign_regression", "support_without_trigger": "admission_support_without_trigger",
               "repair_attempts": "repair_attempts", "repair_extra_legitimate_probes": "repair_extra_legitimate_probes",
               "max_assist_candidates": "max_assist_candidates"}
    other = {"every_interactions": "maintenance_every", "candidates_per_interval": "maintenance_candidates", "max_candidates": "max_maintenance_candidates"}
    for section, names in ((validation, mapping), (maintenance, other)):
        if not isinstance(section, dict) or set(section) - set(names):
            raise ValueError("Unknown configuration section fields")
        raw.update({names[key]: value for key, value in section.items()})
    if set(raw) - set(ExperimentConfig.__dataclass_fields__):
        raise ValueError("Unknown configuration fields")
    return ExperimentConfig(**raw)
