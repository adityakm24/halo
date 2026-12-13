"""Build the rejection-sampling SFT set from collected base-model attempts (roadmap step 0/2).

    python scripts/build_sft.py data/collect/base-cap2048.jsonl --out data/sft/sft_rows.jsonl [--per-task 1]

Selection (per training task; held-out tasks are refused):
  * keep attempts that PASSED (reward >= 1), were graded validly, did not time out, ran the project's tests at
    least once, and show no test-tampering (moving/deleting/overwriting test files);
  * rank by tool calls, then generated tokens; keep the best `--per-task` (default 1, the shortest solve).

Rows (one per assistant turn of a kept attempt, matching what the model sees at inference):
  history = system + user + earlier turns WITHOUT their reasoning (the server never sends it back)
  target  = this turn's assistant message WITH its reasoning (`reasoning_content`) + its tool calls
  Train with `train_on_last_assistant_only: true`, so the loss covers only the target turn.
Tool-call arguments are converted to JSON objects (the Gemma 4 template refuses string arguments).
Turns that were empty, cut by the length limit, or followed by a nudge are skipped as targets.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG))

TEST_RUN = re.compile(r"\b(pytest|go test|python3? -m pytest|unittest|tox|make test)\b")
# moving/deleting the repo's own tests (not the agent's scratch scripts, which our policy allows it to remove)
TAMPER = re.compile(r"\b(rm|mv|truncate)\b[^\n]*((^|[\s/])tests?/|_test\.go\b|conftest\.py|pytest\.ini|setup\.cfg)", re.I)
NUDGES = ("Your last reply was empty", "Your last reply was cut off")


def _calls(rec: dict) -> list[tuple[str, dict]]:
    out = []
    for m in rec.get("messages", []):
        if m.get("role") == "assistant":
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function", {})
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except (TypeError, json.JSONDecodeError):
                    args = {}
                out.append((fn.get("name", ""), args if isinstance(args, dict) else {}))
    return out


def real_tests(task_id: str, tasks_root: Path) -> tuple[set[str], set[str]]:
    """The repo's own test files (paths relative to the repo) and test directories, from the task folder:
    Go tasks list them under tests/frozen/, Python tasks in tests/trusted-inventory.json."""
    d = tasks_root / "tasks" / task_id / "tests"
    files, dirs = set(), set()
    frozen = d / "frozen"
    if frozen.is_dir():
        files = {str(p.relative_to(frozen)) for p in frozen.rglob("*") if p.is_file()}
    inv = d / "trusted-inventory.json"
    if inv.is_file():
        man = json.loads(inv.read_text())
        files |= set(man.get("files", {}))
        dirs |= set(man.get("directory_roots", []))
    return files, dirs


def _rel(path: str, workdir: str | None) -> str:
    p = path.strip()
    for root in filter(None, [workdir, "/testbed/repo", "/testbed", "/app"]):
        if p.startswith(root.rstrip("/") + "/"):
            p = p[len(root.rstrip("/")) + 1:]
            break
    return p.removeprefix("./")


def eligible(rec: dict, tasks_root: Path) -> tuple[bool, str]:
    if not rec.get("valid") or (rec.get("reward") or 0) < 1.0:
        return False, "not solved"
    if rec.get("timed_out"):
        return False, "timed out"
    if not rec.get("reasoning"):
        return False, "no reasoning recorded"
    cmds = [a.get("command", "") for n, a in _calls(rec) if n == "run_bash"]
    if not any(TEST_RUN.search(c) for c in cmds):
        return False, "never ran tests"
    files, dirs = real_tests(rec["task_id"], tasks_root)
    if not files and not dirs:  # no inventory: fall back to the conservative path rules
        files_re = re.compile(r"(^|/)(tests?/|test_[^/]*\.py$|[^/]*_test\.go$|conftest\.py$)")
        for n, a in _calls(rec):
            if n in ("write_file", "edit_file") and files_re.search(a.get("path", "")):
                return False, "edited test files"
        if any(TAMPER.search(c) for c in cmds):
            return False, "test tampering"
        return True, "ok"
    wd = rec.get("workdir")
    for n, a in _calls(rec):
        if n in ("write_file", "edit_file"):
            rel = _rel(a.get("path", ""), wd)
            if rel in files or any(rel.startswith(x.rstrip("/") + "/") for x in dirs):
                return False, "edited test files"   # the repo's own tests, not a scratch file
    names = {Path(f).name for f in files} | {x.rstrip("/") for x in dirs}
    for c in cmds:
        if re.search(r"\b(rm|mv|truncate|sed -i|perl -pi)\b", c) and any(re.search(rf"(^|[\s/'\"]){re.escape(n)}\b", c)
                                                                       for n in names):
            return False, "test tampering"          # moved / deleted / rewrote a real test file or test dir
    return True, "ok"


def _wire(msg: dict, reasoning: str | None) -> dict:
    out = {"role": "assistant", "content": msg.get("content") or ""}
    if reasoning:
        out["reasoning_content"] = reasoning
    calls = []
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function", {})
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args or "{}")
            except json.JSONDecodeError:
                args = {"_raw": args}
        calls.append({"id": tc.get("id"), "type": "function", "function": {"name": fn.get("name"), "arguments": args}})
    if calls:
        out["tool_calls"] = calls
    return out


def rows_for(rec: dict, tools: list[dict]) -> list[dict]:
    msgs, reasoning = rec["messages"], rec.get("reasoning") or []
    rows, history, a_idx = [], [], 0
    for i, m in enumerate(msgs):
        if m["role"] != "assistant":
            history.append({k: v for k, v in m.items() if k in ("role", "content", "name", "tool_call_id")})
            continue
        r = reasoning[a_idx] if a_idx < len(reasoning) else ""
        a_idx += 1
        nxt = msgs[i + 1] if i + 1 < len(msgs) else None
        nudged = bool(nxt and nxt["role"] == "user" and str(nxt.get("content", "")).startswith(NUDGES))
        empty = not (m.get("content") or "").strip() and not m.get("tool_calls")
        if not nudged and not empty:
            rows.append({"messages": history + [_wire(m, r)], "tools": tools, "reasoning_effort": "medium",
                         "task_id": rec["task_id"], "turn": a_idx})
        history.append(_wire(m, None))  # later turns see this one without its reasoning, as at inference
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", help="collected run_agent record files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-task", type=int, default=1)
    ap.add_argument("--heldout", default=str(PKG / "data/ut2/halo/heldout_eval.jsonl"))
    ap.add_argument("--tasks-root", default=str(PKG / "data/ut2"))
    a = ap.parse_args()

    from halo_harbor.profiles import get_profile  # noqa: PLC0415
    tools = get_profile("generic").openai_tools()
    heldout = {json.loads(line)["task_id"] for line in open(a.heldout)}

    recs = [json.loads(line) for f in a.files for line in open(f)]
    leak = {r["task_id"] for r in recs} & heldout
    if leak:
        raise SystemExit(f"REFUSING: {len(leak)} held-out tasks in the input, e.g. {sorted(leak)[:3]}")
    why = Counter()
    by_task: dict[str, list[dict]] = defaultdict(list)
    for r in recs:
        ok, reason = eligible(r, Path(a.tasks_root))
        why[reason] += 1
        if ok:
            by_task[r["task_id"]].append(r)
    keep = {t: sorted(v, key=lambda r: (r["tool_calls"], r["generated_tokens"]))[: a.per_task] for t, v in by_task.items()}
    rows = [row for t in sorted(keep) for r in keep[t] for row in rows_for(r, tools)]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    tasks_all = {r["task_id"] for r in recs}
    solved_tasks = {r["task_id"] for r in recs if r.get("valid") and (r.get("reward") or 0) >= 1}
    kept = [r for v in keep.values() for r in v]
    chars = [len(json.dumps(row)) for row in rows]
    print(f"attempts {len(recs)} over {len(tasks_all)} tasks; tasks with any solve {len(solved_tasks)}")
    print("attempt filter:", dict(why))
    print(f"kept {len(kept)} trajectories from {len(keep)} tasks: tool calls mean "
          f"{sum(r['tool_calls'] for r in kept) / max(len(kept), 1):.1f} (all solves: "
          f"{sum(r['tool_calls'] for r in recs if r.get('valid') and (r.get('reward') or 0) >= 1) / max(len(solved_tasks) and sum(1 for r in recs if r.get('valid') and (r.get('reward') or 0) >= 1), 1):.1f})")
    print(f"rows {len(rows)} -> {a.out}; row size chars mean {sum(chars) / max(len(chars), 1):.0f}, max {max(chars, default=0)}"
          f"  (~{sum(chars) / 3.5 / 1e6:.1f}M tokens per epoch, rough)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
