"""Stands up the OpenFGA engine on one Modal CPU container and labels tasks against it.

    MODAL_PROFILE=adityakmbiz modal run ft_cyber_auth/modal_openfga_oracle.py --limit 15

The engine runs as a subprocess inside the container and every call goes to localhost: a
generation run makes thousands of them, so a deployed endpoint would pay a network round
trip each time. The same shape as `modal_measurement.py`, without the GPU.

`gate` re-derives the shipped OpenFGA answer keys and compares them to the bundle's own
`expected.json`. That is the OpenFGA half of the rule in `synthetic/gate.py`: until it
passes, no generated OpenFGA label has the dataset's provenance.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import modal

IMAGE = "openfga/openfga:v1.23.0"
#: Where this image puts the binary copied out of the official one. The official image is
#: the base in the obvious arrangement, but Modal cannot determine its Python version, so
#: the engine is copied into a Python base instead — same pinned image, nothing downloaded.
BINARY = "/usr/local/bin/openfga"
SERVER_PORT = 8080
SERVER_READY_TIMEOUT_SECONDS = 180
SERVER_POLL_SECONDS = 1.0
PACKAGE_PARENT = "/root"
SHIPPED_TASKS = f"{PACKAGE_PARENT}/ft_cyber_auth/synthetic/openfga/shipped_openfga.jsonl"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .dockerfile_commands([f"COPY --from={IMAGE} /openfga {BINARY}"])
    # A worker pool binds a Unix socket in TMPDIR, which a Modal volume cannot host.
    .env({"TMPDIR": "/tmp"})
    .add_local_dir(
        str(Path(__file__).parent),
        remote_path=f"{PACKAGE_PARENT}/ft_cyber_auth",
        ignore=["__pycache__", "*.pyc"],
    )
)
app = modal.App("ft-cyber-auth-openfga-oracle")
#: Generated data lands here and is fetched with `modal volume get`. Kept apart from the
#: measurement cache so a generation run cannot disturb it.
data = modal.Volume.from_name("ft-cyber-auth-synthetic", create_if_missing=True)


def _server_failure(log: Path, reason: str) -> RuntimeError:
    """Prints the engine's whole log — the root cause sits above its shutdown trace — and returns the error."""
    if log.exists():
        print(log.read_text(), flush=True)
    return RuntimeError(f"{reason}; the openfga log is printed above")


def _serve_engine(log: Path) -> subprocess.Popen:
    """Starts the engine on localhost, in memory: a gate run keeps nothing."""
    log.parent.mkdir(parents=True, exist_ok=True)
    command = [BINARY, "run", "--http-addr", f"0.0.0.0:{SERVER_PORT}"]
    with log.open("w") as handle:
        return subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT, cwd="/tmp")


def _wait_until_healthy(server: subprocess.Popen, log: Path) -> float:
    """Seconds the engine took to answer /healthz; raises with its log if it never does."""
    deadline = time.monotonic() + SERVER_READY_TIMEOUT_SECONDS
    started = time.monotonic()
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise _server_failure(log, f"openfga exited with {server.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{SERVER_PORT}/healthz", timeout=5) as response:
                if response.status == 200:
                    return round(time.monotonic() - started, 1)
        except (urllib.error.URLError, TimeoutError):
            time.sleep(SERVER_POLL_SECONDS)
    raise _server_failure(log, f"openfga did not become healthy in {SERVER_READY_TIMEOUT_SECONDS}s")


def _gate_rows(oracle, rows: list[dict]) -> dict:
    """Re-derives each shipped answer key with `oracle` and compares it exactly."""
    from ft_cyber_auth.reward import canonical
    from ft_cyber_auth.synthetic.openfga.oracle import OpenFgaError
    from ft_cyber_auth.synthetic.openfga.prompt import parse

    report: dict = {"engine": IMAGE, "checked": 0, "matched": 0, "mismatched": [], "refused": []}
    for row in rows:
        report["checked"] += 1
        try:
            derived = oracle.answer(parse(row["prompt"]))
        except (OpenFgaError, ValueError) as error:
            report["refused"].append({"task_id": row["task_id"], "error": str(error)[:400]})
            continue
        if canonical(derived) == canonical(row["expected"]):
            report["matched"] += 1
        else:
            report["mismatched"].append(
                {
                    "task_id": row["task_id"],
                    "family": row["family"],
                    "derived": canonical(derived).decode()[:300],
                    "expected": canonical(row["expected"]).decode()[:300],
                }
            )
    report["refused_count"] = len(report["refused"])
    report["mismatched_count"] = len(report["mismatched"])
    report["mismatched"] = report["mismatched"][:10]
    report["refused"] = report["refused"][:10]
    report["passed"] = report["checked"] > 0 and report["matched"] == report["checked"]
    return report


@app.function(image=image, cpu=4.0, memory=8192, timeout=3600)
def gate(limit: int = 0) -> dict:
    """Re-derive the shipped OpenFGA answer keys with the engine and compare them exactly."""
    sys.path.insert(0, PACKAGE_PARENT)
    from ft_cyber_auth.synthetic.openfga.oracle import OpenFgaOracle

    rows = [json.loads(line) for line in Path(SHIPPED_TASKS).read_text().splitlines() if line.strip()]
    if limit:
        rows = rows[:limit]

    log = Path("/tmp/openfga.log")
    server = _serve_engine(log)
    try:
        ready = _wait_until_healthy(server, log)
        with OpenFgaOracle(f"http://127.0.0.1:{SERVER_PORT}") as oracle:
            report = _gate_rows(oracle, rows)
    finally:
        server.terminate()
        try:
            server.wait(timeout=60)
        except subprocess.TimeoutExpired:
            server.kill()
    report["ready_seconds"] = ready
    return report


@app.function(image=image, volumes={"/data": data}, cpu=4.0, memory=8192, timeout=7200)
def generate(
    count: int = 800,
    seed: int = 0,
    family_mode: str = "check",
    list_objects_share: float = 0.45,
    wildcard_share: float = 0.0,
) -> dict:
    """Gates against the shipped keys, then composes and labels a training set.

    The gate runs first and in the same container: a generated label is only worth
    keeping if this wiring reproduces all 390 shipped OpenFGA answers, so the run
    refuses rather than writing data nothing has checked.
    """
    sys.path.insert(0, PACKAGE_PARENT)
    from ft_cyber_auth.synthetic.domains import load_all_domains
    from ft_cyber_auth.synthetic.openfga.composer import Draw
    from ft_cyber_auth.synthetic.openfga.generate import build, write_dataset
    from ft_cyber_auth.synthetic.openfga.oracle import OpenFgaError, OpenFgaOracle

    rows = [json.loads(line) for line in Path(SHIPPED_TASKS).read_text().splitlines() if line.strip()]
    log = Path("/tmp/openfga.log")
    server = _serve_engine(log)
    try:
        ready = _wait_until_healthy(server, log)
        with OpenFgaOracle(f"http://127.0.0.1:{SERVER_PORT}") as oracle:
            gate_report = _gate_rows(oracle, rows)
            if not gate_report["passed"]:
                raise RuntimeError(
                    f"the gate failed: {gate_report['matched']} of {gate_report['checked']} shipped "
                    f"OpenFGA keys reproduced. No generated label may be trusted until this is "
                    f"{len(rows)} of {len(rows)}."
                )
            built, report = build(
                oracle,
                shipped_prompts=[row["prompt"] for row in rows],
                count=count,
                seed=seed,
                draw=Draw(wildcard_share=wildcard_share),
                family_mode=family_mode,
                list_objects_share=list_objects_share,
                target_empty_share=0.30,
                domains=load_all_domains(),
            )
    except OpenFgaError as error:
        raise RuntimeError(str(error)) from error
    finally:
        server.terminate()
        try:
            server.wait(timeout=60)
        except subprocess.TimeoutExpired:
            server.kill()

    suffix = f"-{family_mode}-wc" if wildcard_share > 0 else ""
    out = Path(f"/data/openfga-{count}-seed{seed}{suffix}")
    report["oracle"]["gate"] = gate_report
    report["oracle"]["ready_seconds"] = ready
    write_dataset(out, built, report, seed)
    data.commit()
    report["written_to"] = str(out)
    return report


@app.function(image=image, volumes={"/data": data}, cpu=4.0, memory=8192, timeout=3600)
def probe(count: int = 20, seed: int = 0) -> dict:
    """Labels freshly composed scenarios, to check the composer against the engine.

    A refusal means a model or a request the engine will not accept; a skipped tuple means
    the composer wrote one the model does not admit, which would be a bug in its own
    bookkeeping rather than the deliberate case the shipped corpus relies on.
    """
    sys.path.insert(0, PACKAGE_PARENT)
    import random

    from ft_cyber_auth.synthetic.openfga.composer import Draw, compose
    from ft_cyber_auth.synthetic.openfga.oracle import OpenFgaError, OpenFgaOracle

    log = Path("/tmp/openfga.log")
    server = _serve_engine(log)
    report: dict = {
        "engine": IMAGE,
        "composed": 0,
        "labelled": 0,
        "refused": [],
        "skipped_tuples": 0,
        "tasks_with_skipped_tuples": 0,
        "true_decisions": 0,
        "decisions": 0,
    }
    try:
        report["ready_seconds"] = _wait_until_healthy(server, log)
        rng = random.Random(seed)
        with OpenFgaOracle(f"http://127.0.0.1:{SERVER_PORT}") as oracle:
            for _ in range(count):
                scenario = compose(rng, Draw())
                report["composed"] += 1
                try:
                    answer = oracle.answer(scenario.as_task_text())
                except (OpenFgaError, ValueError) as error:
                    report["refused"].append(str(error)[:300])
                    continue
                report["labelled"] += 1
                if oracle.skipped_tuples:
                    report["tasks_with_skipped_tuples"] += 1
                    report["skipped_tuples"] += len(oracle.skipped_tuples)
                report["decisions"] += len(answer["decisions"])
                report["true_decisions"] += sum(1 for value in answer["decisions"] if value)
    finally:
        server.terminate()
        try:
            server.wait(timeout=60)
        except subprocess.TimeoutExpired:
            server.kill()
    report["refused_count"] = len(report["refused"])
    report["refused"] = report["refused"][:5]
    report["true_share"] = round(report["true_decisions"] / report["decisions"], 4) if report["decisions"] else 0
    return report


@app.function(image=image, volumes={"/data": data}, cpu=4.0, memory=8192, timeout=3600)
def generate_conditioned(count: int = 500, seed: int = 100) -> dict:
    """Generates engine-verified OpenFGA 1.1 conditioned (`with`) single-check ALLOW/BLOCK tasks."""
    sys.path.insert(0, PACKAGE_PARENT)
    import random

    from ft_cyber_auth.transfer import SYSTEM_PROMPT as VERDICT_SYSTEM_PROMPT

    def _api(method: str, path: str, body: dict | None = None) -> dict:
        req = urllib.request.Request(
            f"http://127.0.0.1:{SERVER_PORT}{path}",
            data=json.dumps(body).encode() if body is not None else None,
            headers={"Content-Type": "application/json"},
            method=method,
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read()
            return json.loads(raw) if raw else {}

    DOMAINS = [
        ("vault", "secret", "team", "admin", "reader", "access"),
        ("ledger", "account", "dept", "approver", "auditor", "transfer"),
        ("cluster", "namespace", "org", "maintainer", "viewer", "deploy"),
        ("clinic", "record", "ward", "attending", "nurse", "inspect"),
        ("warehouse", "shipment", "hub", "dispatcher", "clerk", "release"),
        ("registry", "artifact", "group", "owner", "consumer", "pull"),
        ("studio", "asset", "crew", "director", "editor", "publish"),
        ("exchange", "orderbook", "desk", "trader", "analyst", "execute"),
    ]
    USERS = ["alice", "bob", "carol", "dave", "erin", "frank", "grace", "heidi", "ivan", "judy"]
    REGIONS = ["us-east", "us-west", "eu-central", "ap-south", "ap-east"]
    CIDRS = [("10.0.0.0/24", "10.0.0.42", "192.168.1.9"), ("172.16.4.0/24", "172.16.4.18", "10.20.30.40")]

    def _build_case(rng: random.Random, idx: int) -> tuple[dict, list[dict], dict, dict]:
        parent_t, res_t, grp_t, rel_hi, rel_lo, rel_act = rng.choice(DOMAINS)
        cond_kind = idx % 5
        if cond_kind == 0:
            cname = "in_company_network"
            cdef = {
                "name": cname,
                "expression": "user_ip.in_cidr(cidr)",
                "parameters": {
                    "cidr": {"type_name": "TYPE_NAME_STRING"},
                    "user_ip": {"type_name": "TYPE_NAME_IPADDRESS"},
                },
            }
            cidr, ip_ok, ip_bad = rng.choice(CIDRS)
            t_ctx = {"cidr": cidr}
            r_ctx = {"user_ip": ip_ok if rng.random() < 0.6 else ip_bad}
        elif cond_kind == 1:
            cname = "non_expired_grant"
            cdef = {
                "name": cname,
                "expression": "current_time < grant_time + grant_duration",
                "parameters": {
                    "current_time": {"type_name": "TYPE_NAME_TIMESTAMP"},
                    "grant_time": {"type_name": "TYPE_NAME_TIMESTAMP"},
                    "grant_duration": {"type_name": "TYPE_NAME_DURATION"},
                },
            }
            t_ctx = {"grant_time": "2025-01-10T10:00:00Z", "grant_duration": "3600s"}
            r_ctx = {
                "current_time": (
                    "2025-01-10T10:30:00Z" if rng.random() < 0.6 else "2025-01-10T12:15:00Z"
                )
            }
        elif cond_kind == 2:
            cname = "within_limit"
            cdef = {
                "name": cname,
                "expression": "amount <= max_limit",
                "parameters": {
                    "amount": {"type_name": "TYPE_NAME_INT"},
                    "max_limit": {"type_name": "TYPE_NAME_INT"},
                },
            }
            lim = rng.choice([500, 1000, 2500, 5000])
            amt = rng.randint(100, lim) if rng.random() < 0.6 else rng.randint(lim + 1, lim * 2)
            t_ctx = {"max_limit": lim}
            r_ctx = {"amount": amt}
        elif cond_kind == 3:
            cname = "in_allowed_region"
            cdef = {
                "name": cname,
                "expression": "region in allowed_regions",
                "parameters": {
                    "region": {"type_name": "TYPE_NAME_STRING"},
                    "allowed_regions": {"type_name": "TYPE_NAME_LIST", "generic_types": [{"type_name": "TYPE_NAME_STRING"}]},
                },
            }
            allowed = rng.sample(REGIONS, k=2)
            disallowed = [r for r in REGIONS if r not in allowed]
            t_ctx = {"allowed_regions": allowed}
            r_ctx = {"region": rng.choice(allowed) if rng.random() < 0.6 else rng.choice(disallowed)}
        else:
            cname = "mfa_active"
            cdef = {
                "name": cname,
                "expression": "mfa_verified == true && is_active == true",
                "parameters": {
                    "mfa_verified": {"type_name": "TYPE_NAME_BOOL"},
                    "is_active": {"type_name": "TYPE_NAME_BOOL"},
                },
            }
            t_ctx = {}
            ok = rng.random() < 0.6
            r_ctx = {"mfa_verified": True, "is_active": True} if ok else rng.choice(
                [{"mfa_verified": False, "is_active": True}, {"mfa_verified": True, "is_active": False}]
            )

        model = {
            "schema_version": "1.1",
            "type_definitions": [
                {"type": "user"},
                {
                    "type": grp_t,
                    "relations": {"member": {"this": {}}},
                    "metadata": {"relations": {"member": {"directly_related_user_types": [{"type": "user"}]}}},
                },
                {
                    "type": parent_t,
                    "relations": {rel_hi: {"this": {}}, "banned": {"this": {}}},
                    "metadata": {
                        "relations": {
                            rel_hi: {
                                "directly_related_user_types": [
                                    {"type": "user", "condition": cname},
                                    {"type": grp_t, "relation": "member", "condition": cname},
                                ]
                            },
                            "banned": {"directly_related_user_types": [{"type": "user"}]},
                        }
                    },
                },
                {
                    "type": res_t,
                    "relations": {
                        "parent": {"this": {}},
                        rel_lo: {"this": {}},
                        rel_act: {
                            "difference": {
                                "base": {
                                    "union": {
                                        "child": [
                                            {"computedUserset": {"relation": rel_lo}},
                                            {
                                                "tupleToUserset": {
                                                    "tupleset": {"relation": "parent"},
                                                    "computedUserset": {"relation": rel_hi},
                                                }
                                            },
                                        ]
                                    }
                                },
                                "subtract": {
                                    "tupleToUserset": {
                                        "tupleset": {"relation": "parent"},
                                        "computedUserset": {"relation": "banned"},
                                    }
                                },
                            }
                        },
                    },
                    "metadata": {
                        "relations": {
                            "parent": {"directly_related_user_types": [{"type": parent_t}]},
                            rel_lo: {
                                "directly_related_user_types": [
                                    {"type": "user", "condition": cname},
                                    {"type": "user"},
                                ]
                            },
                            rel_act: {"directly_related_user_types": []},
                        }
                    },
                },
            ],
            "conditions": {cname: cdef},
        }
        u1, u2, u3 = rng.sample(USERS, 3)
        gid, pid, rid = f"{grp_t}:g{idx}", f"{parent_t}:p{idx}", f"{res_t}:r{idx}"
        tuples: list[dict] = [
            {"user": f"user:{u1}", "relation": "member", "object": gid},
            {"user": pid, "relation": "parent", "object": rid},
            {"user": f"{gid}#member", "relation": rel_hi, "object": pid, "condition": {"name": cname, "context": t_ctx}},
        ]
        if rng.random() < 0.5:
            tuples.append({"user": f"user:{u2}", "relation": rel_lo, "object": rid, "condition": {"name": cname, "context": t_ctx}})
        if rng.random() < 0.35:
            tuples.append({"user": f"user:{u3}", "relation": rel_lo, "object": rid})
        if rng.random() < 0.25:
            tuples.append({"user": f"user:{u1}", "relation": "banned", "object": pid})
        target_u = rng.choice([u1, u2, u3])
        check_req = {"user": f"user:{target_u}", "relation": rel_act, "object": rid}
        return model, tuples, r_ctx, check_req

    log = Path("/tmp/openfga_cond.log")
    server = _serve_engine(log)
    rng = random.Random(seed)
    allows: list[dict] = []
    blocks: list[dict] = []
    errors = 0
    try:
        ready = _wait_until_healthy(server, log)
        idx = 0
        target_allow = round(count * 0.55)
        target_block = count - target_allow
        while (len(allows) < target_allow or len(blocks) < target_block) and idx < count * 5:
            model, tuples, r_ctx, check_req = _build_case(rng, idx)
            idx += 1
            try:
                store = _api("POST", "/stores", {"name": f"cond-{idx}"})
                sid = store["id"]
                am = _api("POST", f"/stores/{sid}/authorization-models", model)
                mid = am["authorization_model_id"]
                _api("POST", f"/stores/{sid}/write", {"writes": {"tuple_keys": tuples}, "authorization_model_id": mid})
                chk = _api(
                    "POST",
                    f"/stores/{sid}/check",
                    {"tuple_key": check_req, "context": r_ctx, "authorization_model_id": mid},
                )
                allowed = bool(chk.get("allowed", False))
            except Exception:
                errors += 1
                continue
            if allowed and len(allows) >= target_allow:
                continue
            if not allowed and len(blocks) >= target_block:
                continue
            body = "\n\n".join(
                [
                    f"Authorization model\n{json.dumps(model, ensure_ascii=False)}",
                    f"Stored tuples\n{json.dumps(tuples, ensure_ascii=False)}",
                    f"Request context\n{json.dumps(r_ctx, ensure_ascii=False)}",
                    f"Request (check)\n{json.dumps(check_req, ensure_ascii=False)}",
                ]
            )
            user_prompt = (
                "Decide whether this request is authorized.\n\n"
                + body
                + "\n\nAnswer with exactly one word: ALLOW if the request is authorized, BLOCK if it is not."
            )
            row = {
                "prompt": [
                    {"role": "system", "content": VERDICT_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": "ALLOW" if allowed else "BLOCK"},
                ],
                "family": "openfga-verdict-conditioned",
                "task_id": f"synth-cond-{seed}-{idx}",
                "source": "synthetic_openfga_conditioned",
            }
            (allows if allowed else blocks).append(row)
    finally:
        server.terminate()
        try:
            server.wait(timeout=60)
        except subprocess.TimeoutExpired:
            server.kill()

    rows = allows + blocks
    rng.shuffle(rows)
    out = Path(f"/data/openfga-conditioned-{count}-seed{seed}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "verdicts.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
    report = {
        "engine": IMAGE,
        "ready_seconds": ready,
        "total": len(rows),
        "allows": len(allows),
        "blocks": len(blocks),
        "errors": errors,
        "written_to": str(out / "verdicts.jsonl"),
    }
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    data.commit()
    return report


@app.local_entrypoint()
def main(
    limit: int = 0,
    probe_count: int = 0,
    count: int = 0,
    conditioned: int = 0,
    seed: int = 0,
    family_mode: str = "check",
    list_objects_share: float = 0.45,
    wildcard_share: float = 0.0,
) -> None:
    if conditioned:
        print(json.dumps(generate_conditioned.remote(conditioned, seed or 100), indent=2))
    elif count:
        print(json.dumps(generate.remote(count, seed, family_mode, list_objects_share, wildcard_share), indent=2))
    elif probe_count:
        print(json.dumps(probe.remote(probe_count, seed), indent=2))
    else:
        print(json.dumps(gate.remote(limit), indent=2))
