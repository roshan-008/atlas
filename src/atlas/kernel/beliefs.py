"""Evidence-derived belief scoring (§3.4).

LLMs output stances (Verdicts) and span references; the kernel computes
confidence. No Bayesian arithmetic on model-emitted floats anywhere — buckets
are earned by counting distinct, independent verdicts. Calibration (does the
bucket predict gold-label correctness) is measured for real in the eval
(§8), not assumed here.
"""

from __future__ import annotations

from enum import Enum

from atlas.kernel.objects import Verdict, VerdictLabel


class BeliefBucket(str, Enum):
    VERY_UNLIKELY = "VERY_UNLIKELY"
    UNLIKELY = "UNLIKELY"
    UNCERTAIN = "UNCERTAIN"
    LIKELY = "LIKELY"
    VERY_LIKELY = "VERY_LIKELY"


def score(verdicts: list[Verdict]) -> BeliefBucket:
    """Map a claim's Reviewer verdicts to one of 5 ordinal buckets.

    f(#ENTAILS, #CONTRADICTS, verdict-source diversity). Diversity is the
    count of distinct `reviewer_model` values among ENTAILS verdicts — one
    model repeating itself is not independent confirmation (mirrors the
    INSTITUTIONAL memory tier rule in §6.3: only independent confirmation
    climbs the ladder).
    """
    supports = [v for v in verdicts if v.label is VerdictLabel.ENTAILS]
    contras = [v for v in verdicts if v.label is VerdictLabel.CONTRADICTS]
    n_support, n_contra = len(supports), len(contras)
    diversity = len({v.reviewer_model for v in supports})

    if n_support == 0 and n_contra == 0:
        return BeliefBucket.UNCERTAIN

    if n_contra > n_support:
        return BeliefBucket.VERY_UNLIKELY if n_contra >= 2 else BeliefBucket.UNLIKELY

    if n_support > n_contra and n_contra == 0:
        return BeliefBucket.VERY_LIKELY if (n_support >= 2 and diversity >= 2) else BeliefBucket.LIKELY

    return BeliefBucket.UNCERTAIN  # tied, or support present but contradicted too
