# Write-up (fill in your own words before submitting)

**Architecture.** One `StateGraph` with a typed `ScoutState`. Nodes: understand → clarify → plan → approve_plan → fetch →
broaden → extract_batch (parallel via `Send`) → compute_stats → write_brief. The two routing decisions live in conditional edges.
Key choice: the LLM tags postings, Python computes every number and every confidence level, so figures trace to postings.

**Human-in-the-loop.** `interrupt()` in `clarify` (ambiguous request) and `approve_plan` (user may edit the plan).
`MemorySaver` stores state per `thread_id`; `main.py` resumes with `Command(resume=answers)`. Nodes re-run from their start on
resume, so nothing with side effects sits before `interrupt()`.

**Failure modes (be honest).** Snippet-only descriptions under-count skills; relevance filter by title tokens can miss odd titles;
outlook has no supply-side data; salary assumed annual; dedupe key (title+company+location) can merge genuinely separate openings.

**What's next.** Full-page descriptions, hourly/annual normalisation + FX, LangGraph Store for remembered currency/preferences,
a web UI for the pauses, evals comparing briefs against hand-checked samples.
