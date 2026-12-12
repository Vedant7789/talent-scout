r"""The LangGraph agent.

START -> understand -> (clear?) -> plan -> approve_plan -> fetch -> (enough?) -> extract_batch x N -> compute_stats -> write_brief -> END
                \-> clarify (PAUSE 1) -/       \-> plan (if user edits)    \-> broaden -> fetch (max 2x)
"""
import json
import operator
import os
import re
from typing import Annotated, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send, interrupt

from . import analysis
from .llm import ask, get_model
from .schemas import BatchFacts, BriefDraft, ParsedRequest, SearchPlan
from .tools import COUNTRIES, search_jobs

MIN_POSTINGS = int(os.getenv("MIN_POSTINGS", 20))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", 10))
MAX_CLARIFY_ROUNDS, MAX_PLAN_ROUNDS, MAX_RETRIES = 2, 3, 2


# ------------------------------------------------------------------ state
class ScoutState(TypedDict, total=False):
    request: str                                   # raw user text
    qa: Annotated[list[dict], operator.add]        # every clarifying Q&A (append-only)
    clarify_rounds: int                            # guards against endless questioning
    parsed: dict                                   # ParsedRequest as dict
    plan: dict                                     # SearchPlan as dict
    plan_feedback: str                             # user's edit request on the plan ("" = approved)
    plan_rounds: int
    postings: list[dict]                           # deduped postings gathered so far
    fetched_raw: int                               # postings before dedupe (for run notes)
    retries: int                                   # broaden-and-refetch count
    extractions: Annotated[list[dict], operator.add]   # per-posting LLM tags, merged from parallel batches
    stats: dict                                    # code-computed facts
    brief: dict                                    # final Brief as dict
    markdown: str
    notes: Annotated[list[str], operator.add]      # assumptions / warnings that go into run notes


# ------------------------------------------------------------------ intake + clarify (pause #1)
UNDERSTAND_SYS = f"""You parse hiring requests for a job-market tool. Supported country codes: {sorted(COUNTRIES)}.
Mark is_clear=false and ask 1-3 SHORT questions when: the role is only a broad family ("engineer", "manager", "developer")
or the location is missing/ambiguous (e.g. "Springfield") or the country cannot be inferred. Cities/states/countries you
can place confidently are fine (Bangalore -> in, Texas -> us). If earlier answers were vague, ask again more concretely.
Never ask about things already answered."""


COUNTRY_HINTS = {
    **{c: "in" for c in ["india", "bangalore", "bengaluru", "mumbai", "delhi", "new delhi", "hyderabad", "pune", "chennai",
                         "kolkata", "gurgaon", "gurugram", "noida", "ghaziabad", "ahmedabad", "jaipur", "kochi"]},
    **{c: "us" for c in ["usa", "united states", "texas", "california", "new york", "seattle", "austin", "boston", "chicago",
                         "san francisco", "dallas", "houston", "florida", "washington", "atlanta", "denver"]},
    **{c: "gb" for c in ["uk", "united kingdom", "england", "london", "manchester", "birmingham", "leeds", "scotland", "glasgow"]},
    **{c: "ca" for c in ["canada", "toronto", "vancouver", "montreal", "ottawa"]},
    **{c: "au" for c in ["australia", "sydney", "melbourne", "brisbane", "perth"]},
    **{c: "de" for c in ["germany", "berlin", "munich"]}, "singapore": "sg", "paris": "fr", "france": "fr",
}


def understand(state: ScoutState):
    qa = "\n".join(f"Q: {x['q']}\nA: {x['a']}" for x in state.get("qa", []))
    p = ask(ParsedRequest, UNDERSTAND_SYS, f"Request: {state['request']}\n{qa}")
    # Small local models sometimes return empty fields yet claim is_clear=true. Never trust that: repair, then verify.
    text = state["request"] + " " + " ".join(x["a"] for x in state.get("qa", []))
    parts = [x.strip() for x in re.split(r"\s*,\s*|\s+in\s+", state["request"], maxsplit=1)]
    if not p.role and state.get("qa") == [] and parts and parts[0]:
        p.role = parts[0]
    if not p.location and len(parts) > 1 and parts[1]:
        p.location = parts[1]
    if p.country not in COUNTRIES:
        p.country = next((c for k, c in COUNTRY_HINTS.items() if k in text.lower()), None)
    if p.is_clear and not (p.role and p.location and p.country):
        p.is_clear = False
        if not p.questions:
            missing = [n for n, v in (("job title", p.role), ("city/region", p.location), ("country", p.country)) if not v]
            p.questions = [f"Could you tell me the {' and '.join(missing)}?"]
    p.questions = p.questions[:3]
    return {"parsed": p.model_dump()}


def route_after_understand(state: ScoutState):
    p = state["parsed"]
    if p["is_clear"]:
        return "plan"
    if state.get("clarify_rounds", 0) < MAX_CLARIFY_ROUNDS:
        return "clarify"
    if p.get("role") and p.get("country") in COUNTRIES:      # still vague, but workable -> proceed and say so
        return "plan"
    return "abort"


def clarify(state: ScoutState):
    qs = state["parsed"]["questions"] or ["Which specific job title and which city/country do you mean?"]
    answers = interrupt({"questions": qs})                    # <-- graph pauses here; resumes with Command(resume=...)
    if isinstance(answers, str):
        answers = [answers]
    pairs = [{"q": q, "a": answers[i] if i < len(answers) else ""} for i, q in enumerate(qs)]
    return {"qa": pairs, "clarify_rounds": state.get("clarify_rounds", 0) + 1}


def abort(state: ScoutState):
    msg = "Could not pin down a specific role and location after clarifying; no search was run."
    brief = analysis.empty_brief(state["parsed"], state.get("qa", []), 0, 0, [msg])
    return {"brief": brief.model_dump(), "markdown": analysis.to_markdown(brief), "notes": [msg]}


# ------------------------------------------------------------------ plan + approval (pause #2)
def plan(state: ScoutState):
    p = state["parsed"]
    extra = f"\nUser asked to change the previous plan: {state['plan_feedback']}\nPrevious plan: {state['plan']}" if state.get("plan_feedback") else ""
    sp = ask(SearchPlan,
             "Create a job-search plan for EXACTLY the role and location given. Title variants must be the same job written differently (e.g. 'Data Analyst' -> 'Business Data Analyst', 'Data Analytics Associate'), never a different job. "
             "target_postings 50-300 (default 150), max_days_old 7-90 (default 30).",
             f"Parsed request: {json.dumps(p)}{extra}")
    # Guardrails: small models drift. The parsed request is ground truth, so the plan is anchored to it.
    role, fb = (p.get("role") or ""), state.get("plan_feedback", "")
    anchor = set(re.findall(r"[a-z]+", (role + " " + fb).lower())) - {"senior", "junior", "lead", "the", "and", "of", "sr", "jr"}
    variants = [role] + [t for t in sp.title_variants if set(re.findall(r"[a-z]+", t.lower())) & anchor]
    sp.title_variants = list(dict.fromkeys(v for v in variants if v))[:4]
    loc = (p.get("location") or "").strip()
    if not fb or not sp.where or sp.where.lower() in ("online", "remote", "anywhere"):
        sp.where = loc                      # only trust the model's `where` when the user asked to change it
    sp.target_postings = min(max(sp.target_postings, 50), 300)
    sp.max_days_old = min(max(sp.max_days_old, 7), 90)
    notes = [] if p["is_clear"] else ["Request stayed vague after clarification; proceeded with best-guess role/location."]
    return {"plan": sp.model_dump(), "plan_feedback": "", "plan_rounds": state.get("plan_rounds", 0) + 1, "notes": notes}


def approve_plan(state: ScoutState):
    reply = interrupt({"plan": state["plan"]})                # <-- pause #2: user approves or edits the plan
    ok = str(reply).strip().lower() in ("", "y", "yes", "ok", "approve", "approved")
    return {"plan_feedback": "" if ok else str(reply)}


def route_after_approve(state: ScoutState):
    if state.get("plan_feedback") and state.get("plan_rounds", 0) < MAX_PLAN_ROUNDS:
        return "plan"
    return "fetch"


# ------------------------------------------------------------------ fetch (tool calling) + retry loop
BROADEN = {
    0: "Use the plan as written.",
    1: "Previous search returned too few postings. Drop seniority words, add 2 synonym titles, widen 'where' (city -> state/region), double max_days_old.",
    2: "Still too few. Search the WHOLE country (where=''), only the core generic title, max_days_old=90.",
}


def choose_tool_calls(plan_: dict, parsed: dict, level: int):
    """The model decides how to call the search_jobs tool (titles, pages, location, dates)."""
    model = get_model().bind_tools([search_jobs])
    pages = max(1, min(6, plan_["target_postings"] // 50))
    msg = model.invoke([
        SystemMessage("You fetch job postings by calling search_jobs. Make 1-4 calls, one per distinct title variant. "
                      "Always pass the country code. Choose `pages` so total roughly meets the target."),
        HumanMessage(f"Plan: {json.dumps(plan_)}\nCountry: {parsed['country']}\nSuggested pages per call: {pages}\n"
                     f"Broadening instruction: {BROADEN[level]}")])
    calls = msg.tool_calls[:4]
    if not calls:  # model skipped tools -> deterministic fallback, never silently return nothing
        calls = [{"name": "search_jobs", "id": f"fb{i}", "type": "tool_call",
                  "args": {"what": t, "where": plan_["where"], "country": parsed["country"],
                           "max_days_old": plan_["max_days_old"], "pages": pages}}
                 for i, t in enumerate(plan_["title_variants"][:3])]
    return calls


def fetch(state: ScoutState):
    level = state.get("retries", 0)
    calls = choose_tool_calls(state["plan"], state["parsed"], level)
    new, notes = [], []
    for c in calls:
        c.setdefault("args", {})["country"] = c["args"].get("country") or state["parsed"]["country"]
        msg = search_jobs.invoke(c)                            # ToolMessage: .content for the model, .artifact = raw postings
        new += msg.artifact or []
        if str(msg.content).startswith("ERROR") or "partial" in str(msg.content):
            notes.append(str(msg.content)[:160])
    merged = analysis.dedupe(state.get("postings", []) + new)
    return {"postings": merged, "fetched_raw": state.get("fetched_raw", 0) + len(new), "notes": notes}


def _candidates(state: ScoutState) -> list[dict]:
    words = " ".join([state["parsed"].get("role") or ""] + state["plan"]["title_variants"]).lower()
    tokens = set(re.findall(r"[a-z]+", words)) - {"senior", "junior", "lead", "the", "and", "of", "sr", "jr"}
    return [p for p in state["postings"] if analysis.title_matches(p, tokens)]


def broaden(state: ScoutState):
    n = state.get("retries", 0) + 1
    return {"retries": n, "notes": [f"Only {len(_candidates(state))} matching postings; broadened search (attempt {n}/{MAX_RETRIES})."]}


def route_after_fetch(state: ScoutState):
    cands = _candidates(state)
    if len(cands) < MIN_POSTINGS and state.get("retries", 0) < MAX_RETRIES:
        return "broaden"
    if not cands:
        return "compute_stats"
    # fan out: one parallel LLM job per batch (also keeps us inside the context window for >200 postings)
    role = state["parsed"].get("role") or ""
    return [Send("extract_batch", {"batch": cands[i:i + BATCH_SIZE], "role": role}) for i in range(0, len(cands), BATCH_SIZE)]


# ------------------------------------------------------------------ analysis (parallel) + stats + brief
EXTRACT_SYS = """You tag job postings for the requested role. Postings are numbered like [1], [2].
For EACH posting return: index (that number), wrong_job (true ONLY if it is clearly a different job from the requested role;
similar titles, seniority differences and variants are NOT wrong), and skills (concrete skills/tools/certifications named in
the text, short canonical names like "PostgreSQL", "Excel", "Power BI"; never invent skills not in the text)."""


def extract_batch(payload: dict):
    batch, role = payload["batch"], payload["role"]
    text = f"Requested role: {role}\n\n" + "\n\n".join(
        f"[{i}] {p['title']} | {p['company']}\n{p['snippet']}" for i, p in enumerate(batch, 1))
    try:
        res = ask(BatchFacts, EXTRACT_SYS, text)
    except Exception as e:  # one bad batch must not kill the run
        return {"notes": [f"A batch of {len(batch)} postings failed analysis ({type(e).__name__}) and was skipped."]}
    by_idx = {i.index: i for i in res.items if 1 <= i.index <= len(batch)}
    out = []
    for i, p in enumerate(batch, 1):
        it = by_idx.get(i)
        if it:
            out.append({"id": p["id"], "relevant": not it.wrong_job, "skills": it.skills, "untagged": False})
        else:  # model skipped it: keep (it already matched on title) but flag it
            out.append({"id": p["id"], "relevant": True, "skills": [], "untagged": True})
    return {"extractions": out}


def compute_stats(state: ScoutState):
    ex = state.get("extractions", [])
    s = analysis.compute_stats(state.get("postings", []), ex, state["parsed"].get("country") or "")
    notes = []
    untagged = sum(1 for e in ex if e.get("untagged"))
    if untagged:
        notes.append(f"The model did not tag {untagged} of {len(ex)} postings; they were counted by title match with no skills, so skill shares are lower bounds.")
    wrong = sum(1 for e in ex if not e["relevant"])
    if ex and wrong:
        notes.append(f"{wrong} of {len(ex)} title-matched postings were judged a different job and excluded.")
    return {"stats": s, "notes": notes}


BRIEF_SYS = """You write a talent market brief for a customer success manager. You get FACTS computed by code from real postings.
Rules: use ONLY the facts; never state a number that is not in them; every insight must list the fact_keys it relies on.
Write 4-6 insights (volume/recency, employers, pay and pay transparency, skills). Mention thin or missing data honestly.
Outlook rubric: Favourable = modest demand, competitive pay not needed; Competitive = many employers chasing similar profile;
Hard to fill = very high demand or scarce skills, expect premium pay. If the search had to be broadened, lean cautious.
suggested_title = the title variant employers most commonly use."""


def write_brief(state: ScoutState):
    stats, parsed = state["stats"], state["parsed"]
    notes = list(state.get("notes", []))
    kwargs = dict(parsed=parsed, qa=state.get("qa", []), fetched=state.get("fetched_raw", 0), retries=state.get("retries", 0))
    if not stats["facts"]:
        brief = analysis.empty_brief(parsed, kwargs["qa"], kwargs["fetched"], kwargs["retries"],
                                     notes + ["No relevant postings found, even after broadening."])
    else:
        compact = [{k: f[k] for k in ("key", "label", "value", "count", "basis")} for f in stats["facts"].values()]
        draft = ask(BriefDraft, BRIEF_SYS,
                    f"Role: {parsed['role']} | Location: {parsed['location']} | Broadening retries: {state.get('retries', 0)}\n"
                    f"FACTS:\n{json.dumps(compact, indent=1)}")
        brief = analysis.assemble_brief(draft, stats, state["postings"], assumptions=notes, **kwargs)
    return {"brief": brief.model_dump(), "markdown": analysis.to_markdown(brief)}


# ------------------------------------------------------------------ wiring
def build_graph(checkpointer=None):
    g = StateGraph(ScoutState)
    for name, fn in [("understand", understand), ("clarify", clarify), ("abort", abort), ("plan", plan),
                     ("approve_plan", approve_plan), ("fetch", fetch), ("broaden", broaden),
                     ("extract_batch", extract_batch), ("compute_stats", compute_stats), ("write_brief", write_brief)]:
        g.add_node(name, fn)
    g.add_edge(START, "understand")
    g.add_conditional_edges("understand", route_after_understand, ["plan", "clarify", "abort"])   # decision 1: clear?
    g.add_edge("clarify", "understand")                       # resume -> re-parse with the answers
    g.add_edge("plan", "approve_plan")
    g.add_conditional_edges("approve_plan", route_after_approve, ["plan", "fetch"])
    g.add_conditional_edges("fetch", route_after_fetch, ["broaden", "extract_batch", "compute_stats"])  # decision 2: enough?
    g.add_edge("broaden", "fetch")
    g.add_edge("extract_batch", "compute_stats")
    g.add_edge("compute_stats", "write_brief")
    g.add_edge("write_brief", END)
    g.add_edge("abort", END)
    return g.compile(checkpointer=checkpointer or MemorySaver())