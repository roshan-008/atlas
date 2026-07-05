"""Memory tiers — poisoning defense (§6.3).

OBSERVED any episode; excluded from agent context by default.
VERIFIED backed by a Reviewer verdict or resolved benchmark/run outcome.
INSTITUTIONAL VERIFIED + independently confirmed >=3 distinct missions.

Law 6: experience outranks opinion only at INSTITUTIONAL tier. Merging
episodes never increments confirmation counts — confirmations come only from
independent resolution events, each with provenance. Nothing hallucinated
can climb the ladder into authority.
"""

from __future__ import annotations

import dataclasses
from enum import Enum

INSTITUTIONAL_THRESHOLD = 3


class MemoryTier(str, Enum):
    OBSERVED = "OBSERVED"
    VERIFIED = "VERIFIED"
    INSTITUTIONAL = "INSTITUTIONAL"


@dataclasses.dataclass(frozen=True, slots=True)
class MemoryEpisode:
    episode_id: str
    content: str
    tier: MemoryTier
    confirming_mission_ids: frozenset[str] = dataclasses.field(default_factory=frozenset)


def confirm(episode: MemoryEpisode, mission_id: str) -> MemoryEpisode:
    """Record one independent confirmation from a resolved mission.

    Only VERIFIED episodes are eligible to climb to INSTITUTIONAL — an
    OBSERVED episode confirmed by missions still can't outrank opinion,
    because being observed repeatedly is not the same as being verified.
    """
    if episode.tier is MemoryTier.OBSERVED:
        return episode
    confirmations = episode.confirming_mission_ids | {mission_id}
    tier = (
        MemoryTier.INSTITUTIONAL
        if len(confirmations) >= INSTITUTIONAL_THRESHOLD
        else episode.tier
    )
    return dataclasses.replace(episode, confirming_mission_ids=confirmations, tier=tier)


def is_authoritative(episode: MemoryEpisode) -> bool:
    """Law 6: only INSTITUTIONAL-tier episodes outrank opinion."""
    return episode.tier is MemoryTier.INSTITUTIONAL
