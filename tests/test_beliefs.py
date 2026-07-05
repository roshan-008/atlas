from atlas.kernel.beliefs import BeliefBucket, score
from atlas.kernel.objects import Verdict, VerdictLabel
from atlas.kernel.provenance import make_provenance


def make_verdict(label: VerdictLabel, model: str = "deepseek-chat") -> Verdict:
    return Verdict(
        verdict_id=f"v_{id(object())}",
        mission_id="m1",
        atom_text="atom",
        span_id="s1",
        label=label,
        reviewer_model=model,
        provenance=make_provenance("system"),
    )


def test_no_verdicts_is_uncertain():
    assert score([]) is BeliefBucket.UNCERTAIN


def test_single_entails_is_likely():
    assert score([make_verdict(VerdictLabel.ENTAILS)]) is BeliefBucket.LIKELY


def test_two_diverse_entails_is_very_likely():
    verdicts = [
        make_verdict(VerdictLabel.ENTAILS, model="deepseek-chat"),
        make_verdict(VerdictLabel.ENTAILS, model="ollama:qwen2.5"),
    ]
    assert score(verdicts) is BeliefBucket.VERY_LIKELY


def test_two_entails_same_model_is_only_likely():
    verdicts = [
        make_verdict(VerdictLabel.ENTAILS, model="deepseek-chat"),
        make_verdict(VerdictLabel.ENTAILS, model="deepseek-chat"),
    ]
    assert score(verdicts) is BeliefBucket.LIKELY


def test_single_contradicts_is_unlikely():
    assert score([make_verdict(VerdictLabel.CONTRADICTS)]) is BeliefBucket.UNLIKELY


def test_two_contradicts_is_very_unlikely():
    verdicts = [make_verdict(VerdictLabel.CONTRADICTS), make_verdict(VerdictLabel.CONTRADICTS)]
    assert score(verdicts) is BeliefBucket.VERY_UNLIKELY


def test_tied_support_and_contradiction_is_uncertain():
    verdicts = [make_verdict(VerdictLabel.ENTAILS), make_verdict(VerdictLabel.CONTRADICTS)]
    assert score(verdicts) is BeliefBucket.UNCERTAIN


def test_not_addressed_verdicts_are_neutral():
    assert score([make_verdict(VerdictLabel.NOT_ADDRESSED)]) is BeliefBucket.UNCERTAIN
