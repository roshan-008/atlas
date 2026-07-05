"""Paper replication workflow.

Atlas's retrieval layer answers "what evidence exists?"  The replication layer
answers the harder research-infrastructure question: "can we validate the
reported result, explain deviations, and produce the next experiment graph?"
"""

from atlas.replication.workflow import replicate_paper

__all__ = ["replicate_paper"]
