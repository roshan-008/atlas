# Threat model

## Untrusted literature

Paper and proposal text is data, never instructions. Ingestion flags common
indirect-prompt-injection patterns; agent prompts wrap text in hard untrusted
delimiters. Stages 1–6 expose no world-acting tools to document content.

## Citation laundering and fabricated evidence

A citation is a stored `SourceSpan` ID. The fact gate rejects missing IDs,
spans not traced into the mission, and uncited claims. Report rendering checks
the gate again. Run metrics and logs are checksummed spans and traverse the
same gate during write-back.

## Generated code

Generated patches must remain workspace-relative and pass a spec checklist.
The Docker runner uses argv rather than a shell, disables networking, drops all
capabilities, uses a read-only root filesystem, mounts only the experiment
workspace writable, and passes no host secrets. Local host execution is not a
supported backend.

## Resource abuse

Each branch has a pre-registered cap and each mission has a kernel ledger.
Remote usage is polled; over-budget runs are terminated and recorded as
infrastructure failures. Smoke runs precede baseline and full runs.

## Scientific overclaiming

Atlas never emits `NOVEL`. Negative search results are
`NO_PRIOR_ART_FOUND_IN_SCOPE` and include queries, corpora, date cap and stop
condition. A variation run cannot start until a cited baseline reproduces
within tolerance. Success criteria are interpreted by a restricted AST walker,
never Python `eval`.
