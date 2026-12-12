"""CLI runner:  python main.py "Data Analyst, Bangalore"   (terminal in, files out; no frontend)"""
import argparse
import json
import re
import uuid
from pathlib import Path

from langgraph.types import Command

from scout.graph import build_graph


def answer_pause(payload: dict, auto: bool):
    if "questions" in payload:                                  # pause #1: clarifying questions
        print("\nI need a bit more detail:")
        return [input(f"  {q}\n  > ") for q in payload["questions"]]
    plan = payload["plan"]                                      # pause #2: approve / edit the plan
    print("\nSearch plan:")
    print(f"  titles: {plan['title_variants']}\n  where: {plan['where']!r}  last {plan['max_days_old']} days  target {plan['target_postings']}")
    if auto:
        return ""
    return input("  Press Enter to approve, or type what to change > ")


def run(request: str, out: str | None, auto_approve: bool):
    graph = build_graph()                                       # MemorySaver checkpointer -> same thread resumes after a pause
    cfg = {"configurable": {"thread_id": str(uuid.uuid4())}}
    inp = {"request": request}
    while True:
        paused = None
        for chunk in graph.stream(inp, cfg, stream_mode="updates"):
            for node, update in chunk.items():
                if node == "__interrupt__":
                    paused = update[0].value
                else:
                    print(f"  done: {node}")
                    if node == "understand":
                        q = update["parsed"]
                        print(f"        understood -> role={q['role']!r} location={q['location']!r} country={q['country']!r}")
        if paused is None:
            break
        inp = Command(resume=answer_pause(paused, auto_approve))  # continue exactly where it stopped

    state = graph.get_state(cfg).values
    folder = Path(out or f"out/{re.sub(r'[^a-z0-9]+', '_', request.lower()).strip('_')[:40]}")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "brief.json").write_text(json.dumps(state["brief"], indent=2, ensure_ascii=False))
    (folder / "brief.md").write_text(state["markdown"])
    (folder / "questions.json").write_text(json.dumps(state.get("qa", []), indent=2, ensure_ascii=False))
    print("\n" + state["markdown"])
    print(f"Saved to {folder}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("request", nargs="?", help='e.g. "Data Analyst, Bangalore"')
    ap.add_argument("--out", help="output folder (e.g. samples/clear_run)")
    ap.add_argument("--auto-approve", action="store_true", help="skip the plan-approval pause")
    a = ap.parse_args()
    run(a.request or input("Hiring request > "), a.out, a.auto_approve)