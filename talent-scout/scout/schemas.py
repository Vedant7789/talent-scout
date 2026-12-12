"""Pydantic models: what the LLM must return (drafts) and what we finally publish (Brief)."""
from typing import Literal
from pydantic import BaseModel, Field


# ---------- LLM-facing schemas ----------
class ParsedRequest(BaseModel):
    role: str | None = Field(None, description="Specific job title. null if only a vague family like 'engineer' or 'manager'.")
    location: str | None = Field(None, description="City/state/region. null if missing or truly ambiguous.")
    country: str | None = Field(None, description="Lowercase 2-letter Adzuna country code (us, gb, in, au, ca, de, fr, nl, sg, ...). null if unknown.")
    seniority: str | None = None
    work_mode: Literal["onsite", "remote", "hybrid", "any"] = "any"
    is_clear: bool = Field(description="True only if role is specific AND location+country are known.")
    questions: list[str] = Field(default_factory=list, description="1-3 short, targeted questions if not clear, else empty.")


class SearchPlan(BaseModel):
    title_variants: list[str] = Field(description="2-4 job titles to search, most specific first.")
    where: str = Field(description="Location string for the jobs API.")
    max_days_old: int = 30
    target_postings: int = 150
    rationale: str = ""


class PostingFacts(BaseModel):
    index: int = Field(description="The number in [brackets] before the posting.")
    wrong_job: bool = Field(False, description="True ONLY if the posting is clearly a different job from the requested role.")
    skills: list[str] = Field(default_factory=list, description="Concrete skills/tools/certs named in the text. Short canonical names.")


class BatchFacts(BaseModel):
    items: list[PostingFacts]


class InsightDraft(BaseModel):
    text: str = Field(description="One finding. Must NOT contain numbers that are not in the facts.")
    fact_keys: list[str] = Field(description="Keys from the facts list that support this finding.")


class BriefDraft(BaseModel):
    summary: str = Field(description="2-3 sentences.")
    insights: list[InsightDraft]
    suggested_title: str
    outlook: Literal["Favourable", "Competitive", "Hard to fill"]
    outlook_reason: str = Field(description="One line.")


# ---------- Published brief ----------
class Evidence(BaseModel):
    posting_id: str
    title: str
    company: str
    url: str


class Insight(BaseModel):
    text: str
    confidence: Literal["High", "Medium", "Low"]
    postings_behind: int
    sample_size: int
    evidence: list[Evidence]


class Recommendations(BaseModel):
    suggested_title: str
    salary_band: str
    lead_skills: list[str]


class Outlook(BaseModel):
    rating: Literal["Favourable", "Competitive", "Hard to fill"]
    reason: str


class RunNotes(BaseModel):
    questions_and_answers: list[dict]
    postings_fetched: int
    postings_relevant: int
    search_retries: int
    assumptions: list[str]


class Brief(BaseModel):
    role: str
    location: str
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    outlook: Outlook
    run_notes: RunNotes