"""Step-by-step Modal Sandbox diagnosis. Prints every step and full tracebacks.

    python scripts/modal_debug.py                      # first task image from data/e2e/manifest.jsonl
    python scripts/modal_debug.py <image-ref>          # any registry image

Tries: (A) Image.from_registry(image) as-is, (B) same image + add_python="3.12" if A fails.
"""
from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path


def step(name, fn):
    t0 = time.time()
    try:
        out = fn()
        print(f"  OK   {name} ({time.time() - t0:.1f}s)")
        return out
    except Exception as e:  # noqa: BLE001
        print(f"  FAIL {name} ({time.time() - t0:.1f}s): {type(e).__name__}: {e!r}")
        traceback.print_exc()
        return None


def try_image(modal, app, ref: str, add_python: str | None) -> bool:
    print(flush=True); print(f"[{'A' if add_python is None else 'B'}] image={ref} add_python={add_python}")
    image = modal.Image.from_registry(ref, add_python=add_python) if add_python else modal.Image.from_registry(ref)
    sb = step("Sandbox.create", lambda: modal.Sandbox.create("sleep", "infinity", app=app, image=image,
                                                             timeout=900, block_network=True))
    if sb is None:
        return False
    ok = True
    try:
        for cmd in (["echo", "hello"], ["bash", "-c", "echo bash-ok; uname -a; id; pwd; command -v timeout base64 tar"],
                    ["bash", "-c", "ls /testbed 2>/dev/null | head; ls / | head -30"]):
            def run(cmd=cmd):
                p = sb.exec(*cmd, timeout=120)
                p.wait()
                return p.returncode, p.stdout.read(), p.stderr.read()
            res = step(f"exec {' '.join(cmd)[:60]}", run)
            if res is None:
                ok = False
            else:
                rc, out, err = res
                print(f"       rc={rc}\n       stdout: {out.strip()[:800]}\n       stderr: {err.strip()[:400]}")
                ok = ok and rc == 0
    finally:
        step("terminate", sb.terminate)
    return ok


def main() -> int:
    import modal

    if len(sys.argv) > 1:
        ref = sys.argv[1]
    else:
        man = Path(__file__).resolve().parents[1] / "data" / "e2e" / "manifest.jsonl"
        ref = json.loads(man.read_text().splitlines()[0])["docker_image"]
    print(f"modal version: {modal.__version__}", flush=True)
    with modal.enable_output():  # stream image-build / pull logs live
        app = step("App.lookup", lambda: modal.App.lookup("halo-harbor", create_if_missing=True))
        if app is None:
            return 1
        if try_image(modal, app, ref, None):
            print("\nRESULT: image works as-is")
            return 0
        if try_image(modal, app, ref, "3.12"):
            print("\nRESULT: image works only with add_python='3.12'  -> tell Claude")
            return 0
    print("\nRESULT: both variants failed -> send the full output to Claude")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
