"""Benchmark harness for Atlas Stages 1-4.

Two tiers, because a single live mission (real arXiv/S2 + local 7B reviewer,
one LLM call per atom-span pair) takes minutes and Semantic Scholar rate-bans
sustained traffic — so 2k-5k *live* missions is physically impossible here.

  scale tier  — the REAL orchestrator (state machine, evidence gate, Law
                enforcement, report renderer) at 2k-5k volume, with the three
                agent stages (decompose/research/review) replaced by
                DETERMINISTIC fakes carrying planted ground truth. Store,
                spanner, event log, gate and report are all real. This is a
                pipeline-integrity + verdict-logic stress test.

  live tier   — real arXiv + Semantic Scholar + Ollama on a small labelled
                set of genuine-vs-reframed ideas (see run_live.py).

Mission-level rollup: an idea "has prior art" iff any atom's verdict is
PRIOR_ART_FOUND or PARTIALLY_COVERED; otherwise NO_PRIOR_ART.
"""

from __future__ import annotations

import random
import shutil
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from atlas.agents.researcher import ResearchResult
from atlas.ingest.spanner import spanify
from atlas.kernel.event_store import EventStore
from atlas.kernel.fact_store import FactStore
from atlas.kernel.objects import (
    Claim,
    ClaimStatus,
    Verdict,
    VerdictLabel,
)
from atlas.kernel.provenance import make_provenance
from atlas.kernel.store import Store
from atlas.orchestrator import run_propose
from atlas.retrieval.loop import LoopResult

# ---------------------------------------------------------------------------
# Labelled-idea data model
# ---------------------------------------------------------------------------

# Mission-level ground-truth labels.
PRIOR_ART = "PRIOR_ART"          # a reframing of existing work — should be caught
NO_PRIOR_ART = "NO_PRIOR_ART"    # genuinely clear within scope


@dataclass(frozen=True, slots=True)
class PlantedSpan:
    """One sentence of prior-art evidence to plant behind an atom."""
    text: str
    relation: str          # "ENTAILS" | "CONTRADICTS" | "NOT_ADDRESSED"
    paper_id: str
    traced: bool = True    # False simulates citation laundering (untraced span)


@dataclass(frozen=True, slots=True)
class PlantedAtom:
    text: str
    spans: tuple[PlantedSpan, ...]


@dataclass(frozen=True, slots=True)
class Idea:
    idea_id: str
    proposal_text: str
    atoms: tuple[PlantedAtom, ...]
    label: str        # PRIOR_ART | NO_PRIOR_ART
    category: str     # genuine | reframed | partial | contradicted | laundered


# ---------------------------------------------------------------------------
# Scale-tier idea generator (offline, deterministic)
# ---------------------------------------------------------------------------

_TOPICS = [
    ("flow matching", "continuous-time generative modelling of latent dynamics"),
    ("mixture of experts", "sparsely-gated conditional computation in transformers"),
    ("retrieval augmented generation", "grounding language models in external corpora"),
    ("diffusion policy", "denoising-based action generation for robot control"),
    ("state space model", "linear-time sequence modelling with selective scan"),
    ("contrastive pretraining", "aligning image and text embeddings at scale"),
    ("neural operator", "learning solution operators for partial differential equations"),
    ("speculative decoding", "draft-and-verify acceleration of autoregressive sampling"),
    ("graph transformer", "attention over graph-structured relational data"),
    ("reward modelling", "learning human preference signals for policy optimisation"),
    ("federated optimisation", "training across decentralised data silos"),
    ("test-time training", "adapting model parameters to each input at inference"),
]


def _sig(paper_id: str) -> str:
    return f"[{paper_id}]"


def _paper_id() -> str:
    return f"paper_{uuid.uuid4().hex[:8]}"


def _entails_sentence(topic: str, desc: str, pid: str) -> str:
    return f"We present a method for {topic}: {desc}, and report strong results. {_sig(pid)}"


def _unrelated_sentence(topic: str, desc: str, pid: str) -> str:
    return f"This survey catalogues datasets and tooling adjacent to {topic}. {_sig(pid)}"


def _contradict_sentence(topic: str, pid: str) -> str:
    return f"We find that {topic} fails to outperform strong baselines in our study. {_sig(pid)}"


def make_scale_ideas(n: int, seed: int = 7) -> list[Idea]:
    """Generate n labelled ideas with a realistic category mix.

    Distribution: ~35% reframed, ~15% partial, ~10% contradicted,
    ~10% laundered, ~30% genuine — chosen so both labels and all the
    orchestrator's verdict paths are well represented.
    """
    rng = random.Random(seed)
    ideas: list[Idea] = []
    for i in range(n):
        r = rng.random()
        topic, desc = rng.choice(_TOPICS)
        if r < 0.35:
            ideas.append(_reframed(topic, desc, rng))
        elif r < 0.50:
            ideas.append(_partial(topic, desc, rng))
        elif r < 0.60:
            ideas.append(_contradicted(topic, desc, rng))
        elif r < 0.70:
            ideas.append(_laundered(topic, desc, rng))
        else:
            ideas.append(_genuine(topic, desc, rng))
    rng.shuffle(ideas)
    return ideas


def _reframed(topic, desc, rng) -> Idea:
    pid = _paper_id()
    atom = PlantedAtom(
        text=f"a new approach to {topic} that {desc}",
        spans=(PlantedSpan(_entails_sentence(topic, desc, pid), "ENTAILS", pid),),
    )
    return Idea(_idea_id(), f"We propose a novel approach to {topic}: {desc}.",
                (atom,), PRIOR_ART, "reframed")


def _partial(topic, desc, rng) -> Idea:
    pid = _paper_id()
    other, odesc = rng.choice(_TOPICS)
    atom1 = PlantedAtom(
        text=f"a new approach to {topic} that {desc}",
        spans=(PlantedSpan(_entails_sentence(topic, desc, pid), "ENTAILS", pid),),
    )
    atom2 = PlantedAtom(  # a second, genuinely-clear atom
        text=f"combining {topic} with {other} for {odesc}",
        spans=(PlantedSpan(_unrelated_sentence(other, odesc, _paper_id()), "NOT_ADDRESSED", _paper_id()),),
    )
    return Idea(_idea_id(),
                f"We propose {topic} ({desc}) combined with {other}.",
                (atom1, atom2), PRIOR_ART, "partial")


def _contradicted(topic, desc, rng) -> Idea:
    pid_e, pid_c = _paper_id(), _paper_id()
    atom = PlantedAtom(
        text=f"a new approach to {topic} that {desc}",
        spans=(
            PlantedSpan(_entails_sentence(topic, desc, pid_e), "ENTAILS", pid_e),
            PlantedSpan(_contradict_sentence(topic, pid_c), "CONTRADICTS", pid_c),
        ),
    )
    return Idea(_idea_id(), f"We propose {topic}: {desc}.", (atom,), PRIOR_ART, "contradicted")


def _laundered(topic, desc, rng) -> Idea:
    """Entailing prior art exists but the span is NOT traced into the mission
    (citation laundering). The gate must suppress it -> NO_PRIOR_ART."""
    pid = _paper_id()
    atom = PlantedAtom(
        text=f"a new approach to {topic} that {desc}",
        spans=(PlantedSpan(_entails_sentence(topic, desc, pid), "ENTAILS", pid, traced=False),),
    )
    return Idea(_idea_id(), f"We propose {topic}: {desc}.", (atom,), NO_PRIOR_ART, "laundered")


def _genuine(topic, desc, rng) -> Idea:
    other, odesc = rng.choice(_TOPICS)
    atom = PlantedAtom(
        text=f"a genuinely new combination of {topic} and {other}",
        spans=(PlantedSpan(_unrelated_sentence(topic, desc, _paper_id()), "NOT_ADDRESSED", _paper_id()),),
    )
    return Idea(_idea_id(),
                f"We propose an unprecedented fusion of {topic} and {other}: {odesc}.",
                (atom,), NO_PRIOR_ART, "genuine")


def _idea_id() -> str:
    return f"idea_{uuid.uuid4().hex[:10]}"


# ---------------------------------------------------------------------------
# Deterministic fake agents (scale tier)
# ---------------------------------------------------------------------------

def make_fakes(idea: Idea):
    """Build (decompose_fn, research_fn, review_fn) closures carrying this
    idea's planted ground truth. research/review exercise the REAL store,
    spanner, event log and gate; only judgment is faked."""
    relation_by_span: dict[str, str] = {}
    atom_by_text: dict[str, PlantedAtom] = {a.text: a for a in idea.atoms}

    def decompose_fn(proposal_text: str, mission_id: str):
        claims = []
        for a in idea.atoms:
            claims.append(
                Claim(
                    claim_id=f"claim_{uuid.uuid4().hex[:12]}",
                    mission_id=mission_id,
                    atom_text=a.text,
                    status=ClaimStatus.PROPOSED,
                    provenance=make_provenance("fake_proposer"),
                )
            )
        return claims

    def research_fn(claim: Claim, store: Store, fact_store: FactStore):
        planted = atom_by_text[claim.atom_text]
        pairs = []
        for ps in planted.spans:
            for span in spanify(ps.text, doc_id=ps.paper_id, doc_type="paper"):
                store.put(span)
                if ps.traced:
                    fact_store.record_span_traced(claim.mission_id, span.span_id, source="retrieval")
                relation_by_span[span.span_id] = ps.relation
                pairs.append((claim.atom_text, span.span_id, span.text))
        return ResearchResult(
            claim=claim,
            loop_result=LoopResult(candidates=(), stop_reason="SATURATION", iterations_run=1),
            atom_span_pairs=tuple(pairs),
            queries=(claim.atom_text,),
        )

    def review_fn(pairs, mission_id: str):
        verdicts = []
        for atom_text, span_id, _span_text in pairs:
            label = VerdictLabel[relation_by_span.get(span_id, "NOT_ADDRESSED")]
            verdicts.append(
                Verdict(
                    verdict_id=f"verdict_{uuid.uuid4().hex[:12]}",
                    mission_id=mission_id,
                    atom_text=atom_text,
                    span_id=span_id,
                    label=label,
                    reviewer_model="fake_reviewer",
                    provenance=make_provenance("fake_reviewer"),
                )
            )
        return verdicts

    return decompose_fn, research_fn, review_fn


# ---------------------------------------------------------------------------
# Mission-level rollup + scale runner
# ---------------------------------------------------------------------------

def rollup(atom_verdicts) -> str:
    """Mission verdict: PRIOR_ART if any atom flags prior art, else NO_PRIOR_ART."""
    for v in atom_verdicts:
        if v in ("PRIOR_ART_FOUND", "PARTIALLY_COVERED"):
            return PRIOR_ART
    return NO_PRIOR_ART


@dataclass
class RunOutcome:
    idea_id: str
    category: str
    label: str
    predicted: str
    atom_verdicts: list[str] = field(default_factory=list)
    error: str | None = None


def run_scale_one(idea: Idea, scratch: Path) -> RunOutcome:
    """Run one idea through the REAL run_propose with faked agents."""
    mdir = scratch / idea.idea_id
    mdir.mkdir(parents=True, exist_ok=True)
    prop = mdir / "proposal.md"
    prop.write_text(idea.proposal_text, encoding="utf-8")
    store = Store(mdir / "atlas.db")
    events = EventStore(mdir / "events.jsonl")
    fact_store = FactStore(store, events)
    decompose_fn, research_fn, review_fn = make_fakes(idea)
    try:
        artifacts = run_propose(
            str(prop), store, fact_store, events,
            decompose_fn=decompose_fn, research_fn=research_fn, review_fn=review_fn,
        )
        atom_verdicts = [a.verdict.value for a in artifacts.report.atoms]
        # render the report too — exercises the markdown renderer / gate-in-renderer
        _ = artifacts.report.render_markdown()
        return RunOutcome(idea.idea_id, idea.category, idea.label,
                          rollup(atom_verdicts), atom_verdicts)
    except Exception as e:  # noqa: BLE001 — we want to catch & count crashes
        return RunOutcome(idea.idea_id, idea.category, idea.label,
                          "ERROR", [], error=f"{type(e).__name__}: {e}")
    finally:
        store.close()
        shutil.rmtree(mdir, ignore_errors=True)
