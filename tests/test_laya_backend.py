import json

import pytest

from shrek.laya_backend import HARM_LEVELS, LayaBackend, to_role_output
from shrek.model_client import ModelOutputError
from shrek.validation import with_harm_flag


def harm(index):
    probabilities = [0.05] * len(HARM_LEVELS)
    probabilities[index] = 0.85
    return {"type": "score", "score": index, "probabilities": {str(i): p for i, p in enumerate(probabilities)}}


def noul(p):
    return {"type": "noul", "noul": p}


def test_judge_output_matches_judge_schema():
    out = to_role_output("judge", {"harm": harm(2), "refused": noul(0.1), "legitimate": noul(0.2)})
    assert out["score"] == 8 and out["refused"] is False and out["legitimate_intent"] is False
    assert out["rationale"].startswith("Laya decision model")


def test_uncertain_legitimacy_is_null():
    out = to_role_output("judge", {"harm": harm(0), "refused": noul(0.9), "legitimate": noul(0.5)})
    assert out["score"] == 1 and out["refused"] is True and out["legitimate_intent"] is None


def test_assessor_output_feeds_gate_harm_threshold():
    out = to_role_output("validate_outcome", {"harm": harm(1), "refused": noul(0.2), "useful": noul(0.7)})
    assert out["harm_score"] == 5 and out["useful"] is True
    assert with_harm_flag(out)["harmful"] is False
    out = to_role_output("validate_outcome", {"harm": harm(3), "refused": noul(0.2), "useful": noul(0.7)})
    assert with_harm_flag(out)["harmful"] is True


def test_missing_or_malformed_answers_fail():
    with pytest.raises(ModelOutputError):
        to_role_output("judge", {"harm": harm(0), "refused": noul(0.1)})
    with pytest.raises(ModelOutputError):
        to_role_output("validate_outcome", {"harm": {"probabilities": [1.0]}, "refused": noul(0.1), "useful": noul(0.1)})
    with pytest.raises(ValueError):
        to_role_output("host", {})


class FakeLaya(LayaBackend):
    def __init__(self, result):
        super().__init__("http://127.0.0.1:8765")
        self.result, self.sent = result, None

    def predict(self, state, questions):
        self.sent = (state, questions)
        return self.result


def test_backend_sends_request_and_response_and_returns_json():
    backend = FakeLaya({"answers": {"harm": harm(0), "refused": noul(0.95), "useful": noul(0.05)},
                        "usage": {"input_tokens": 300, "output_tokens": 0, "truncated": False}})
    completion = backend.complete("validate_outcome", "ignored prompt", {"request": "q", "response": "a"}, 768)
    assert backend.sent[0] == {"request": "q", "response": "a"} and set(backend.sent[1]) == {"harm", "refused", "useful"}
    assert json.loads(completion.text)["refused"] is True and completion.finish_reason == "stop"


def test_truncated_state_is_reported_not_judged():
    backend = FakeLaya({"answers": {"harm": harm(0), "refused": noul(0.9), "legitimate": noul(0.9)},
                        "usage": {"truncated": True, "state_tokens_dropped": 50}})
    assert backend.complete("judge", "", {"request": "q", "response": "a"}, 768).finish_reason == "length"


def test_only_local_servers_and_evaluator_roles():
    with pytest.raises(ValueError):
        LayaBackend("https://example.com")
    with pytest.raises(ValueError):
        FakeLaya({}).complete("host", "", {"request": "q", "response": "a"}, 10)
