"""Halo-independent tests. Run: pytest -q tests  (uses the `local` test-double backend)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from halo_harbor.episode import EpisodeConfig, HarborEpisode
from halo_harbor.grader import parse_reward, run_solution
from halo_harbor.profiles import get_profile
from halo_harbor.task import HarborTask, TaskLoadError

FIX = Path(__file__).parent / "fixtures" / "hello-task"
CFG = EpisodeConfig(backend="local")


def test_task_load():
    t = HarborTask.load(FIX)
    assert t.task_id == "hello-task"
    assert t.docker_image == "python:3.12-slim"
    assert t.workdir == "/app"
    assert t.network == "none"
    assert t.verifier.mode == "shared"
    assert t.verifier.timeout_sec == 30.0
    assert t.runnable() == (True, "ok")


def test_task_load_errors(tmp_path):
    with pytest.raises(TaskLoadError):
        HarborTask.load(tmp_path)


def test_parse_reward():
    assert parse_reward(None, b"1\n") == (1.0, {})
    assert parse_reward(b'{"reward": 0.5, "x": 1}', b"0")[0] == 0.5
    assert parse_reward(b'{"acc": 1}', None)[0] == 1.0
    assert parse_reward(None, None) == (None, {})


def test_noop_scores_zero():
    ep = HarborEpisode(HarborTask.load(FIX), CFG)
    ep.start()
    try:
        g = ep.finish()
        assert g.valid and g.reward == 0.0, g
    finally:
        ep.close()


def test_oracle_scores_one():
    task = HarborTask.load(FIX)
    ep = HarborEpisode(task, CFG)
    ep.start()
    try:
        run_solution(task, ep.sandbox)
        assert ep.finish().reward == 1.0
    finally:
        ep.close()


@pytest.mark.parametrize("profile,write_args,edit_args,bash_name,read_name", [
    ("generic", {"path": "hello.txt", "content": "hellX"}, {"path": "hello.txt", "old_text": "X", "new_text": "o"},
     "run_bash", "read_file"),
    ("pi_like", {"path": "hello.txt", "content": "hellX"}, {"path": "hello.txt", "oldText": "X", "newText": "o"},
     "bash", "read"),
])
def test_agent_tools_solve(profile, write_args, edit_args, bash_name, read_name):
    prof = get_profile(profile)
    write_name = "write_file" if profile == "generic" else "write"
    edit_name = "edit_file" if profile == "generic" else "edit"
    ep = HarborEpisode(HarborTask.load(FIX), EpisodeConfig(backend="local", profile=profile))
    ep.start()
    try:
        obs, res = ep.run_tool_call(write_name, json.dumps(write_args))
        assert not res.is_error, obs
        obs, res = ep.run_tool_call(edit_name, edit_args)
        assert not res.is_error, obs
        obs, _ = ep.run_tool_call(read_name, {"path": "/app/hello.txt"})
        assert obs == "hello"
        obs, _ = ep.run_tool_call(bash_name, {"command": "ls /app && echo done"})
        assert "hello.txt" in obs and "done" in obs
        obs, res = ep.run_tool_call("nope", {})
        assert res.is_error
        obs, res = ep.run_tool_call(edit_name, {**edit_args, **({"old_text": "zzz"} if profile == "generic" else {"oldText": "zzz"})})
        assert res.is_error and "not found" in obs
        assert ep.finish().reward == 1.0
        m = ep.metrics()
        assert m["tool_calls"] == 6 and m["tool_errors"] == 2
        assert {t["function"]["name"] for t in prof.openai_tools()} == set(prof.tool_names())
    finally:
        ep.close()


def test_bash_nonzero_exit_and_truncation():
    ep = HarborEpisode(HarborTask.load(FIX), EpisodeConfig(backend="local", max_output_chars=200))
    ep.start()
    try:
        obs, res = ep.run_tool_call("run_bash", {"command": "python3 -c 'print(\"x\"*5000)'; exit 3"})
        assert "[exit code 3]" in obs and "truncated" in obs and not res.is_error
    finally:
        ep.close()


def test_base_exec_file_transfer():
    """Exercise the exec/base64 file transfer used by the modal/docker backends."""
    from halo_harbor.sandbox.base import Sandbox, SandboxSpec
    from halo_harbor.sandbox.local_backend import LocalSandbox

    class ExecOnly(LocalSandbox):
        write_file = Sandbox.write_file
        read_file = Sandbox.read_file
        upload_dir = Sandbox.upload_dir

    sb = ExecOnly(SandboxSpec(image="x", workdir="/app"))
    sb.start()
    try:
        payload = ("line\n" * 30000).encode()  # > one chunk
        sb.write_file("/app/big.txt", payload)
        assert sb.read_file("/app/big.txt") == payload
        assert sb.read_file("/app/missing.txt") is None
        sb.upload_dir(FIX / "tests", "/tests")
        assert sb.exec("test -f /tests/test.sh && echo yes").stdout.strip() == "yes"
    finally:
        sb.close()


def test_timeout_argv_small_and_correct():
    import subprocess

    from halo_harbor.sandbox.base import _CHUNK, timeout_argv

    r = subprocess.run(timeout_argv("echo \"a b\" 'c'; exit 3", 5), capture_output=True, text=True)
    assert r.returncode == 3 and r.stdout.strip() == "a b c"
    # one upload chunk command must stay far below Modal's 64 KiB arg cap
    chunk_cmd = "printf '%s' " + "A" * _CHUNK + " >> /tmp/.hh_upload_1.b64"
    assert sum(len(a) for a in timeout_argv(chunk_cmd, 120)) < 32_000


def test_workdir_discovered_when_task_has_none(tmp_path):
    import shutil

    t = tmp_path / "t"
    shutil.copytree(FIX, t)
    (t / "task.toml").write_text((t / "task.toml").read_text().replace('workdir = "/app"\n', ""))
    task = HarborTask.load(t)
    assert task.workdir is None
    ep = HarborEpisode(task, CFG)
    ep.start()
    try:
        assert ep.workdir and ep.workdir in ep.system_prompt
    finally:
        ep.close()
