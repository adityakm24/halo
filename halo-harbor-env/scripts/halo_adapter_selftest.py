"""Self-test of the Halo adapter, run INSIDE the Halo 1.3.0 image (no GPU, no model).

Drives HarborEnvironment through Halo's own episode API (reset_async / step_async / rollout_metrics /
cleanup), the way Halo's rollout actors do, with scripted OpenAI-format tool calls:

  T1  registry: build_environment("harbor", env_config) after `import halo_harbor.register`
  T2  solve the fixture task with tool calls, then a final answer      -> objective 1, efficiency > 0
  T3  never finish: hit max_turns                                     -> graded anyway, objective 0
  T4  unknown tool + empty turn                                       -> refused / nudged, not a crash
  T5  pi_like profile (camelCase args) through Halo's argument binding
  T6  (--real <task_dir>) real UltraTerminal task in a Modal sandbox: run the reference solution through the
      bash tool, finish -> objective 1

Usage (inside the image):  python scripts/halo_adapter_selftest.py [--real data/e2e/tasks/<id>]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
FIX = HERE / "tests" / "fixtures"

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}", flush=True)


def call(name: str, args: dict, i: int) -> dict:
    return {"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


async def run_episode(env, context: dict, turns: list[tuple[str, list[dict] | None]]):
    ids, steps = await env.reset_async(["(instruction comes from the task)"], [context])
    step = steps[0]
    for action, tool_calls in turns:
        if step.done:
            break
        ctx = {"tool_calls": tool_calls} if tool_calls else {"finish_reason": "stop"}
        step = (await env.step_async(ids, [action], [ctx]))[0]
    return ids, step


async def main(real: str | None) -> int:
    import halo_harbor.register  # noqa: F401
    from halo.environments.registry import build_environment, get_registered_environments

    # T1 -------------------------------------------------------------------------------------------
    check("T1 registered", "harbor" in get_registered_environments(), str(get_registered_environments()))
    env = build_environment("harbor", {"profile": "generic", "sandbox_backend": "local",
                                       "tasks_root": str(FIX), "max_turns": 6})
    schema = env.get_tools_schema()
    names = sorted(t["function"]["name"] for t in schema)
    check("T1 tool schema", names == ["edit_file", "read_file", "run_bash", "write_file"], str(names))

    # T2 -------------------------------------------------------------------------------------------
    ids, step = await run_episode(env, {"task_path": "hello-task", "task_id": "hello"}, [
        ("", [call("run_bash", {"command": "pwd && ls"}, 1)]),
        ("", [call("write_file", {"path": "hello.txt", "content": "hellX"}, 2)]),
        ("", [call("edit_file", {"path": "hello.txt", "old_text": "X", "new_text": "o"}, 3)]),
        ("Created /app/hello.txt containing hello.", None),
    ])
    t = step.trajectory
    comps = t.info.get("reward_components", {})
    m = env.rollout_metrics(t)
    roles = [msg.role for msg in t.messages]
    check("T2 done + completed", step.done and t.info.get("completed") is True, f"done={step.done}")
    check("T2 harbor reward 1", t.info.get("harbor_reward") == 1.0, str(t.info.get("harbor_reward")))
    check("T2 reward components", comps.get("reward/objective") == 1.0 and comps.get("reward/efficiency", 0) > 0,
          json.dumps(comps))
    check("T2 tool messages", roles.count("tool") == 3 and roles[0] == "system", str(roles))
    check("T2 metrics", m.get("outcome/solve_rate") == 1.0 and m.get("episode/tool_calls") == 3.0,
          json.dumps({k: m[k] for k in sorted(m) if k.startswith(("outcome", "episode/tool", "harbor"))}))
    check("T2 system prompt names workdir", "/app" in t.messages[0].content, t.messages[0].content[:80])
    env.cleanup(ids)

    # T3 -------------------------------------------------------------------------------------------
    ids, step = await run_episode(env, {"task_path": "hello-task"}, [
        ("", [call("run_bash", {"command": f"echo {i}"}, i)]) for i in range(10)
    ])
    t = step.trajectory
    check("T3 truncated at max_turns", step.done and t.truncated and t.num_turns == 6, f"turns={t.num_turns}")
    check("T3 graded, objective 0", t.info.get("harbor_reward") == 0.0
          and t.info.get("reward_components", {}).get("reward/objective") == 0.0, json.dumps(t.info.get("reward_components")))
    env.cleanup(ids)

    # T4 -------------------------------------------------------------------------------------------
    ids, step = await run_episode(env, {"task_path": "hello-task"}, [
        ("", [call("no_such_tool", {}, 1)]),
        ("", None),  # empty turn -> Halo nudges, episode continues
        ("", [call("write_file", {"path": "/app/hello.txt", "content": "hello"}, 2)]),
        ("done", None),
    ])
    t = step.trajectory
    texts = " | ".join(f"{msg.role}:{(msg.content or '')[:60]}" for msg in t.messages[2:])
    check("T4 survived unknown tool + empty turn", step.done and t.info.get("harbor_reward") == 1.0, texts)
    env.cleanup(ids)
    env.close()

    # T5 -------------------------------------------------------------------------------------------
    env = build_environment("harbor", {"profile": "pi_like", "sandbox_backend": "local", "tasks_root": str(FIX)})
    ids, step = await run_episode(env, {"task_path": "hello-task"}, [
        ("", [call("write", {"path": "hello.txt", "content": "hellX"}, 1)]),
        ("", [call("edit", {"path": "hello.txt", "oldText": "X", "newText": "o"}, 2)]),
        ("", [call("read", {"path": "hello.txt"}, 3)]),
        ("done", None),
    ])
    t = step.trajectory
    check("T5 pi_like profile solves", t.info.get("harbor_reward") == 1.0,
          str([(msg.role, (msg.content or "")[:40]) for msg in t.messages if msg.role == "tool"]))
    env.cleanup(ids)
    env.close()

    # T6 -------------------------------------------------------------------------------------------
    if real:
        task_dir = Path(real).resolve()
        solve = (task_dir / "solution" / "solve.sh").read_text()
        env = build_environment("harbor", {"profile": "generic", "sandbox_backend": "modal",
                                           "tasks_root": str(task_dir.parent), "max_turns": 6})
        ids, step = await run_episode(env, {"task_path": task_dir.name, "task_id": task_dir.name}, [
            ("", [call("run_bash", {"command": solve, "timeout": 600}, 1)]),
            ("Applied the fix.", None),
        ])
        t = step.trajectory
        check("T6 real task via Modal sandbox", t.info.get("harbor_reward") == 1.0,
              f"reward={t.info.get('harbor_reward')} err={t.info.get('harbor_grade_error')} "
              f"start_err={t.info.get('harbor_start_error')} grade_s={t.info.get('harbor_grade_seconds')}")
        env.cleanup(ids)
        env.close()

    failed = [n for n, ok, _ in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed" + (f"; FAILED: {failed}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", default=None)
    a = ap.parse_args()
    try:
        raise SystemExit(asyncio.run(main(a.real)))
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        print("\nSELFTEST CRASHED (see traceback)")
        raise SystemExit(2)
