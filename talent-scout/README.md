# Talent Market Scout Agent

A LangGraph agent that turns a hiring request ("Data Analyst, Bangalore") into an **evidence-backed market brief**
(demand, pay, skills, hiring outlook). Terminal only, no frontend.

## What makes it different: *the LLM reads, the code counts*
Most agents let the LLM write the numbers. Here the LLM only does what it is good at, **tagging each posting**
(is it relevant? which skills?). Everything numeric is computed in plain Python (`scout/analysis.py`):

- counts, medians, quartiles, % posted in the last 14 days, top employers, skill share (once per posting, aliases merged)
- **confidence tags are set by code**, not by the model
- every insight must cite fact keys; insights citing unknown facts are dropped (anti-hallucination guard)
- every insight carries **links to real postings** as evidence
- salary prefers employer-disclosed pay. If fewer than 3 postings disclose it, Adzuna's *estimated* pay is used as a fallback, clearly labelled "ESTIMATED" and capped at Low confidence. "% disclosing pay" always counts real disclosures only

## Graph
```
START → understand ─clear?─┬─ yes → plan → approve_plan → fetch ─enough?─┬─ yes → extract_batch (parallel, Send) → compute_stats → write_brief → END
                           └─ no  → clarify (PAUSE 1) ─┘      ↑  (PAUSE 2)  └─ no (≤2×) → broaden ─┘
```
| Requirement | Where |
|---|---|
| Typed `StateGraph` state | `ScoutState` in `scout/graph.py` (every field commented) |
| `interrupt()` + `Command(resume=...)` | `clarify` (pause 1), `approve_plan` (pause 2); resume loop in `main.py` |
| Checkpointer | `MemorySaver`, one `thread_id` per run |
| Conditional edges | `route_after_understand` (clarify or skip), `route_after_fetch` (enough or broaden) |
| Tool calling | `search_jobs` (`@tool`) bound to the model with `bind_tools`; the model picks titles/pages/dates |
| Structured output | Pydantic models in `scout/schemas.py`, via `with_structured_output` |
| Send API | `route_after_fetch` fans postings out to parallel `extract_batch` nodes (10 per batch) |
| Retry + fallback model | `ask()` in `scout/llm.py`: retry x3, then optional `FALLBACK_MODEL` (a second local model) |

## Setup
Install [Ollama](https://ollama.com), then pull a model that supports tool calling and start the server:
```bash
ollama pull qwen2.5:7b      # or llama3.1:8b; bigger = better briefs
ollama serve                # skip if the Ollama app is already running
```
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # then fill in ADZUNA_APP_ID, ADZUNA_APP_KEY
```
Free Adzuna key: https://developer.adzuna.com

## Run
```bash
python main.py "Data Analyst, Bangalore" --out samples/clear_run
python main.py "Engineer, Texas"         --out samples/ambiguous_run   # triggers the clarifying pause
python main.py                                                           # prompts for the request
```
The agent asks questions in the terminal when needed, shows the search plan (press Enter to approve, or type a change,
e.g. "also search 'BI analyst'"), then writes `brief.json`, `brief.md` and `questions.json` to the output folder.
Use `--auto-approve` to skip the plan pause.

## Confidence thresholds
Based on how many postings the claim rests on: **High ≥ 30, Medium 10–29, Low < 10.**
Caps: skill claims max **Medium** (Adzuna returns only a ~500-character description snippet, so skills are a lower bound);
salary max **Medium** if fewer than 25% of postings disclose pay. An insight takes the *weakest* level of the facts it cites.

## Edge cases handled
- **>200 postings:** always batched (10 per batch) and merged in code.
- **Few postings:** up to 2 broadening retries (drop seniority, widen location, then whole country), then continue and say so in run notes.
- **Vague request/answer:** re-asks up to 2 rounds, then proceeds with a noted assumption, or aborts cleanly if no role/country is known.
- **No / messy salary:** real pay preferred, Adzuna-estimated pay as a labelled Low-confidence fallback, junk values trimmed (outside 0.25×–4× median), no band if neither source has ≥3 postings.
- **API failures:** the tool retries 429/5xx/timeouts with backoff and returns an `ERROR` string instead of raising. A failed LLM batch is skipped and noted.

## Known limitations
- Small local models are less reliable than hosted ones: they may tag skills loosely or need retries. Use a 7-8B+ model; set `LLM_MODEL` to a larger one for better briefs.
- Parallel batches share one local GPU/CPU, so they run roughly sequentially; lower `OLLAMA_NUM_PARALLEL` pressure by keeping batches small.
- Adzuna gives description *snippets*, not full text, so skills are under-counted.
- Salary is assumed annual in local currency (Adzuna's convention); no currency conversion.
- Relevance pre-filter is title-token overlap, then LLM judgement. It can miss postings with unusual titles.
- Postings ≠ hires. The hiring outlook is a judgement from demand signals only (there is no talent-supply data), so it is directional.
- `MemorySaver` is in-memory: a paused run cannot survive the process exiting.
