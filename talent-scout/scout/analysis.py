"""Deterministic part of the agent. THE LLM READS, THIS CODE COUNTS.

The LLM only tags each posting (relevant? which skills?). Every number in the brief — counts, medians,
percentages, confidence — is computed here, so each figure traces to real postings.
"""
import re
import statistics
from collections import Counter
from datetime import datetime, timezone

from .schemas import Brief, Evidence, Insight, Outlook, Recommendations, RunNotes
from .tools import CURRENCY

# ---- confidence thresholds (justified in README) ----
HIGH_N, MED_N = 30, 10          # postings in the sample behind a claim
LEVELS = ["Low", "Medium", "High"]

ALIASES = {
    "postgres": "postgresql", "postgre sql": "postgresql", "psql": "postgresql",
    "ms excel": "excel", "microsoft excel": "excel", "advanced excel": "excel",
    "powerbi": "power bi", "microsoft power bi": "power bi", "ms power bi": "power bi",
    "js": "javascript", "node": "node.js", "nodejs": "node.js", "reactjs": "react", "react.js": "react",
    "k8s": "kubernetes", "golang": "go", "ml": "machine learning", "py": "python",
    "mssql": "sql server", "ms sql": "sql server", "microsoft sql server": "sql server",
    "amazon web services": "aws", "google cloud": "gcp", "google cloud platform": "gcp",
    "structured query language": "sql", "my sql": "mysql",
}
DISPLAY = {"sql": "SQL", "aws": "AWS", "gcp": "GCP", "postgresql": "PostgreSQL", "mysql": "MySQL", "power bi": "Power BI",
           "node.js": "Node.js", "javascript": "JavaScript", "sql server": "SQL Server", "etl": "ETL", "ci/cd": "CI/CD"}


def canon_skill(s: str) -> str:
    s = re.sub(r"\s+", " ", s.strip().lower())
    return ALIASES.get(s, s)


def show_skill(c: str) -> str:
    return DISPLAY.get(c, c.upper() if len(c) <= 3 else c.title())


def _age_days(created: str, now: datetime):
    try:
        return (now - datetime.fromisoformat(created.replace("Z", "+00:00"))).days
    except Exception:
        return None


def _level(basis: int, cap: int | None = None) -> int:
    lvl = 2 if basis >= HIGH_N else 1 if basis >= MED_N else 0
    return min(lvl, cap) if cap is not None else lvl


def title_matches(p: dict, tokens: set[str]) -> bool:
    return bool(tokens & set(re.findall(r"[a-z]+", p["title"].lower())))


def dedupe(postings: list[dict]) -> list[dict]:
    seen, out = set(), []
    for p in postings:
        key = (re.sub(r"\W+", "", p["title"].lower()), p["company"].lower(), p["location"].lower())
        if p["id"] in seen or key in seen:
            continue
        seen.update({p["id"], key})
        out.append(p)
    return out


def compute_stats(postings: list[dict], extractions: list[dict], country: str) -> dict:
    now = datetime.now(timezone.utc)
    facts_by_id = {e["id"]: e for e in extractions}
    rel = [p for p in postings if facts_by_id.get(p["id"], {}).get("relevant")]
    n = len(rel)
    facts: dict[str, dict] = {}
    if n == 0:
        return {"facts": facts, "relevant": [], "analysed": len(facts_by_id), "currency": CURRENCY.get(country, "")}

    def add(key, label, value, count, basis, ids, cap=None):
        facts[key] = dict(key=key, label=label, value=value, count=count, basis=basis, cap=cap, ids=ids[:3])

    add("volume", "Relevant postings", n, n, n, [p["id"] for p in rel])

    ages = [a for a in (_age_days(p["created"], now) for p in rel) if a is not None]
    if ages:
        fresh = [p for p in rel if (_age_days(p["created"], now) or 999) <= 14]
        add("recency", "Posting recency", {"median_age_days": statistics.median(ages),
                                           "pct_posted_last_14_days": round(100 * len(fresh) / n)},
            len(fresh), n, [p["id"] for p in fresh])

    emp = Counter(p["company"] for p in rel if p["company"] != "Unknown").most_common(5)
    if emp:
        add("employers", "Top hiring employers", [{"employer": e, "postings": c} for e, c in emp],
            sum(c for _, c in emp), n, [p["id"] for p in rel if p["company"] == emp[0][0]])

    # salary: prefer employer-disclosed pay. Adzuna-predicted pay is only a labelled, Low-confidence fallback.
    def _pairs(predicted: bool):
        out = []
        for p in rel:
            lo, hi = p.get("salary_min"), p.get("salary_max")
            if bool(p.get("salary_predicted")) != predicted or not (lo or hi):
                continue
            out.append((((lo or hi) + (hi or lo)) / 2, p["id"]))
        return out

    sal, est = _pairs(False), _pairs(True)
    disclosed_share = len(sal) / n
    add("pay_transparency", "Share of postings disclosing pay", round(100 * disclosed_share), len(sal), n,
        [i for _, i in sal])
    source, rows = ("disclosed", sal) if len(sal) >= 3 else ("estimated", est)
    if len(rows) >= 3:
        med = statistics.median(v for v, _ in rows)
        kept = [(v, i) for v, i in rows if 0.25 * med <= v <= 4 * med]  # drop junk like 12 or 9,000,000
        q = statistics.quantiles([v for v, _ in kept], n=4) if len(kept) >= 2 else [med] * 3
        cap = 0 if source == "estimated" else (1 if disclosed_share < 0.25 else None)
        add("salary", f"Annual salary ({source})", {"median": round(statistics.median(v for v, _ in kept)),
                                                   "p25": round(q[0]), "p75": round(q[2]),
                                                   "currency": CURRENCY.get(country, ""), "source": source},
            len(kept), len(kept), [i for _, i in kept], cap=cap)

    # skills: counted ONCE per posting (set), aliases merged. Snippets only -> capped at Medium.
    ids_by_skill: dict[str, list[str]] = {}
    for p in rel:
        for s in {canon_skill(x) for x in facts_by_id[p["id"]].get("skills", []) if x.strip()}:
            ids_by_skill.setdefault(s, []).append(p["id"])
    for s, ids in sorted(ids_by_skill.items(), key=lambda kv: -len(kv[1]))[:15]:
        if len(ids) >= 2:
            add(f"skill:{s}", f"Skill: {show_skill(s)}", f"{round(100 * len(ids) / n)}% of postings", len(ids), n, ids, cap=1)

    return {"facts": facts, "relevant": [p["id"] for p in rel], "analysed": len(facts_by_id),
            "currency": CURRENCY.get(country, "")}


def assemble_brief(draft, stats: dict, postings: list[dict], parsed: dict, qa: list[dict],
                   fetched: int, retries: int, assumptions: list[str]) -> Brief:
    by_id = {p["id"]: p for p in postings}
    facts = stats["facts"]

    def evidence(keys):
        seen, out = set(), []
        for k in keys:
            for pid in facts[k]["ids"]:
                if pid not in seen and pid in by_id:
                    seen.add(pid)
                    p = by_id[pid]
                    out.append(Evidence(posting_id=pid, title=p["title"], company=p["company"], url=p["url"]))
        return out[:4]

    insights = []
    for ins in draft.insights:
        keys = [k for k in ins.fact_keys if k in facts]
        if not keys:
            assumptions.append("Dropped an insight that cited no valid evidence.")
            continue
        weakest = min(keys, key=lambda k: _level(facts[k]["basis"], facts[k]["cap"]))
        insights.append(Insight(
            text=ins.text,
            confidence=LEVELS[_level(facts[weakest]["basis"], facts[weakest]["cap"])],
            postings_behind=min(facts[k]["count"] for k in keys),
            sample_size=facts[weakest]["basis"],
            evidence=evidence(keys)))

    if "salary" in facts:
        s = facts["salary"]["value"]
        what = "postings that disclose pay" if s["source"] == "disclosed" else "postings with Adzuna-ESTIMATED pay (employers did not disclose; treat as rough)"
        band = f"{s['currency']} {s['p25']:,} – {s['p75']:,} per year (median {s['median']:,}), from {facts['salary']['count']} {what}"
    else:
        band = "No usable salary data: too few postings disclose or estimate pay."
    skills = [f"{f['label'].removeprefix('Skill: ')} ({f['value']})" for k, f in facts.items() if k.startswith("skill:")][:6]

    return Brief(
        role=parsed.get("role") or "unknown", location=parsed.get("location") or "unknown",
        summary=draft.summary, insights=insights,
        recommendations=Recommendations(suggested_title=draft.suggested_title, salary_band=band, lead_skills=skills),
        outlook=Outlook(rating=draft.outlook, reason=draft.outlook_reason),
        run_notes=RunNotes(questions_and_answers=qa, postings_fetched=fetched, postings_relevant=len(stats["relevant"]),
                           search_retries=retries, assumptions=assumptions))


def to_markdown(b: Brief) -> str:
    L = [f"# Talent Market Brief: {b.role} — {b.location}", "", "## Summary", b.summary, "",
         f"## Hiring outlook: **{b.outlook.rating}**", b.outlook.reason, "", "## Insights"]
    for i in b.insights:
        L.append(f"- **[{i.confidence}]** {i.text}  \n  _{i.postings_behind} postings behind this, out of {i.sample_size} in the sample._")
        for e in i.evidence:
            L.append(f"  - evidence: [{e.title} @ {e.company}]({e.url}) (id {e.posting_id})")
    r = b.recommendations
    L += ["", "## Recommendations", f"- **Suggested job title:** {r.suggested_title}", f"- **Salary band:** {r.salary_band}",
          f"- **Lead the job description with:** {', '.join(r.lead_skills) or 'n/a'}", "", "## Run notes"]
    n = b.run_notes
    L += [f"- Postings fetched: {n.postings_fetched}; relevant and analysed: {n.postings_relevant}; broadening retries used: {n.search_retries}"]
    for qa in n.questions_and_answers:
        L.append(f"- Asked: \"{qa['q']}\" → Answer: \"{qa['a']}\"")
    L += [f"- Assumption/note: {a}" for a in n.assumptions]
    return "\n".join(L) + "\n"


def empty_brief(parsed: dict, qa: list[dict], fetched: int, retries: int, notes: list[str]) -> Brief:
    class D:  # minimal draft so we reuse assemble_brief without calling the LLM
        summary = "Not enough relevant postings were found to describe this market reliably."
        insights = []
        suggested_title = parsed.get("role") or "n/a"
        outlook = "Hard to fill"
        outlook_reason = "No usable evidence; treat as unknown, not as proof of scarcity."
    return assemble_brief(D, {"facts": {}, "relevant": []}, [], parsed, qa, fetched, retries, notes)
