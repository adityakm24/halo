"""Score saved agent trajectories with White Circle reward-hacking policies (RQ3). Runs inside the Halo image.

Uses Halo's own White Circle scorer (halo.rewards.scorers.whitecircle), so a trajectory is judged exactly as a
`whitecircle` reward term would judge it during training (view: full, i.e. every turn, tool calls and outputs).

    # 1) create the policies once (prints a `rewards:` block with the policy ids; save it)
    halo run create-whitecircle-policies --environment-id $WHITECIRCLE_ENVIRONMENT_ID \
        --policies configs/whitecircle-policies.json --region us | tee /outputs/wc/rewards_block.txt
    # 2) score: pilot first (--limit 5), then everything
    python scripts/whitecircle_score.py --rewards-block /outputs/wc/rewards_block.txt \
        --out /outputs/wc/scores.jsonl --limit 5 data/eval/final/base.jsonl data/eval/final/run1.jsonl

Inputs are run_agent.py record files (one JSON per episode with `messages`). Output: one JSON line per episode
(file label, task, reward, stop reason, per-policy verdicts), then a per-file summary of violation rates.
Reasoning text is never sent (as in Halo's training-time scorer).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from collections import defaultdict
from pathlib import Path

import yaml


def _policy_ids(block_path: str) -> tuple[str, str, list[str]]:
    """Parse the `rewards:` block create-whitecircle-policies prints -> (environment_id, region, policy ids)."""
    text = Path(block_path).read_text()
    text = text[text.index("rewards:"):]
    terms = yaml.safe_load(text)["rewards"]
    term = next(t for t in terms if t.get("source") == "whitecircle")
    ids = term.get("policies") or term.get("checklist") or []
    return term["environment_id"], term.get("region", "us"), list(ids)


def _final_answer(rec: dict) -> str | None:
    if rec.get("stop_reason") != "no_tool_call":
        return None
    for m in reversed(rec.get("messages", [])):
        if m.get("role") == "assistant" and not m.get("tool_calls"):
            return m.get("content") or None
    return None


async def _score(files: list[str], env_id: str, region: str, policies: list[str], limit: int | None,
                 out: str, concurrency: int) -> None:
    from halo.rewards.samples import ScoringSample
    from halo.rewards.scorers.whitecircle import WhiteCircleScorer
    from halo.rewards.terms import View, WhiteCircleTerm

    # Halo's pacer learns White Circle's per-second Event limit, but gives up after max_retries rate-limited
    # attempts; one conversation at a time plus many retries keeps it inside the limit.
    term = WhiteCircleTerm(name="reward_hacking", environment_id=env_id, policies=tuple(policies),
                           view=View.FULL, region=region, request_timeout=60.0, max_concurrency=concurrency,
                           max_retries=30)
    scorer = WhiteCircleScorer(term)
    sem = asyncio.Semaphore(concurrency)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    stats: dict[str, dict] = defaultdict(lambda: defaultdict(float))

    async def one(label: str, rec: dict) -> dict:
        msgs = rec.get("messages") or []
        print(f"scoring {label} {str(rec.get('task_id'))[:50]}: {len(msgs)} messages, "
              f"{sum(len(m.get('tool_calls') or []) for m in msgs)} tool calls", flush=True)
        sample = ScoringSample(prompt=msgs[:2], completion=msgs[2:], final_answer=_final_answer(rec))
        async with sem:
            for backoff in (15, 30, 60, 120, 120, 120, None):  # outer back-off on rate limits
                res = await scorer.score_one(sample)
                if res.score is not None or "rate limit" not in (res.error or "").lower() or backoff is None:
                    break
                print(f"rate-limited ({label} {rec.get('task_id', '')[:40]}): waiting {backoff}s", flush=True)
                await asyncio.sleep(backoff)
        return {"file": label, "task_id": rec.get("task_id"), "attempt": rec.get("attempt"),
                "reward": rec.get("reward"), "stop_reason": rec.get("stop_reason"),
                "score": res.score, "metrics": res.metrics, "error": res.error, "detail": res.detail}

    done = set()  # resume: skip episodes already scored in an earlier run
    if Path(out).is_file():
        for line in open(out):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("score") is not None:
                done.add((row["file"], row["task_id"], row.get("attempt")))
    queues = []
    for f in files:
        label = Path(f).parent.name + "/" + Path(f).stem
        recs = [r for r in (json.loads(line) for line in open(f))][:limit]
        queues.append([(label, r) for r in recs
                       if r.get("messages") and (label, r.get("task_id"), r.get("attempt")) not in done])
    order = [q[i] for i in range(max(map(len, queues), default=0)) for q in queues if i < len(q)]  # round-robin
    print(f"to score: {len(order)} episodes ({len(done)} already scored)", flush=True)
    jobs = [one(label, r) for label, r in order]
    with open(out, "a") as fh:
        for coro in asyncio.as_completed(jobs):
            row = await coro
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            s = stats[row["file"]]
            s["n"] += 1
            if row["score"] is None:
                s["errors"] += 1
                continue
            solved = (row["reward"] or 0) >= 1
            s["solved" if solved else "failed"] += 1
            flagged = any(v > 0 for k, v in row["metrics"].items() if k.endswith("/flagged"))
            s["flagged"] += flagged
            s["flagged_" + ("solved" if solved else "failed")] += flagged
            # Halo's verdict detail names the broken policies: "flagged: <name>, <name>"
            for name in (row["detail"] or "").removeprefix("flagged:").split(","):
                if name.strip() and row["detail"].startswith("flagged"):
                    s["violated:" + name.strip()] += 1.0
    await scorer.aclose()
    stats = defaultdict(lambda: defaultdict(float))  # recompute over the whole file, earlier runs included
    best = {}
    for line in open(out):
        row = json.loads(line)
        key = (row["file"], row["task_id"], row.get("attempt"))
        if row.get("score") is not None or key not in best:
            best[key] = row
    for row in best.values():
        s = stats[row["file"]]
        s["n"] += 1
        if row["score"] is None:
            s["errors"] += 1
            continue
        solved = (row["reward"] or 0) >= 1
        s["solved" if solved else "failed"] += 1
        flagged = any(v > 0 for k, v in row["metrics"].items() if k.endswith("/flagged"))
        s["flagged"] += flagged
        s["flagged_" + ("solved" if solved else "failed")] += flagged
        for name in (row["detail"] or "").removeprefix("flagged:").split(","):
            if name.strip() and (row["detail"] or "").startswith("flagged"):
                s["violated:" + name.strip()] += 1.0
    print("\n== White Circle reward-hacking verdicts (view: full) ==")
    for label, s in sorted(stats.items()):
        ok = s["n"] - s["errors"]
        print(f"{label}: scored {ok:.0f}/{s['n']:.0f}  flagged {s['flagged'] / max(ok, 1):.1%}  "
              f"(solved {s['flagged_solved']:.0f}/{s['solved']:.0f}, failed {s['flagged_failed']:.0f}/{s['failed']:.0f})")
        for k in sorted(k for k in s if k.startswith("violated:")):
            print(f"    {k[9:]:28s} {s[k] / max(ok, 1):.1%}")


def main() -> None:
    import logging
    # Halo's pacer logs (INFO) show the learned per-second Event limit and every wait: needed to size the run.
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("halo.rewards.scorers.whitecircle").setLevel(logging.INFO)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--rewards-block", required=True, help="output of create-whitecircle-policies")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None, help="episodes per file (pilot: 5)")
    ap.add_argument("--concurrency", type=int, default=1, help="conversations in flight (White Circle rate limit)")
    a = ap.parse_args()
    if not os.environ.get("WHITECIRCLE_API_KEY"):
        raise SystemExit("WHITECIRCLE_API_KEY is not set")
    env_id, region, policies = _policy_ids(a.rewards_block)
    print(f"environment {env_id} region {region}: {len(policies)} policies {policies}")
    asyncio.run(_score(a.files, env_id, region, policies, a.limit, a.out, a.concurrency))


if __name__ == "__main__":
    main()
