# The seven executable laws

1. Every claim requires evidence whose span IDs exist and were retrieved or
   written back inside the same mission.
2. Nothing is deleted or mutated. New objects supersede old objects; lifecycle
   state is folded from append-only events.
3. Every kernel object carries provenance: creator, timestamp, Git SHA, prompt
   hash, input hash and parent event where applicable.
4. Every state transition emits an event with a machine-readable reason.
5. Agents are replaceable behind the LiteLLM interface; deterministic checks
   stay outside agents.
6. Experience becomes authoritative only at the INSTITUTIONAL tier after
   independent confirmations from at least three missions.
7. Experiment success criteria, bounds, seeds, data checksum and budget are
   registered before execution.

These are not aspirations. `tests/test_laws.py` and the Stage 5–8 integration
tests exercise the live SQLite/event/evidence implementation.
