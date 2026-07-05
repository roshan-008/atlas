"""Release schema for contamination-aware RetroNovelty-40 cases."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator


GoldLabel = Literal["PRIOR_ART", "NO_PRIOR_ART"]
Condition = Literal["prompted", "retrieval", "atlas"]


class RetroCase(BaseModel):
    case_id: str
    proposal: str
    gold_label: GoldLabel
    acceptable_paper_ids: list[str]
    publication_date: str | None = None
    control: bool = False
    adversarial_subtle: bool = False
    recognition_by_model: dict[str, bool] = Field(default_factory=dict)

    @model_validator(mode="after")
    def controls_have_no_prior_art(self) -> "RetroCase":
        if self.control and self.gold_label != "NO_PRIOR_ART":
            raise ValueError("mangled controls must have NO_PRIOR_ART gold labels")
        if self.gold_label == "PRIOR_ART" and not self.acceptable_paper_ids:
            raise ValueError("prior-art cases need at least one acceptable paper id")
        return self

    @property
    def clean(self) -> bool:
        return not any(self.recognition_by_model.values())


class ConditionRow(BaseModel):
    case_id: str
    condition: Condition
    model: str
    predicted_label: GoldLabel
    surfaced_paper_ids: list[str] = Field(default_factory=list)
    cited_paper_ids: list[str] = Field(default_factory=list)
    valid_paper_ids: list[str] = Field(default_factory=list)
    belief_bucket: str | None = None
    researcher_reviewer_disagreed: bool = False
    gate_rejections: int = 0
