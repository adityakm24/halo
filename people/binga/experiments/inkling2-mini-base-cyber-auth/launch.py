"""Run job.py stages in a GPU Modal Sandbox on Halo 1.3.0's trainer image (this cloud sandbox can't call Modal functions).
python launch.py <run> <stages> [--limit N] [--gpu H200]; logs: volume inkling2-mini-base:/runs/<run>/"""
import os, sys, modal
run, stages = sys.argv[1], sys.argv[2]
extra = sys.argv[3:]
gpu = "H200"
if "--gpu" in extra:
    i = extra.index("--gpu"); gpu = extra[i + 1]; extra = extra[:i] + extra[i + 2:]
env = {"INKLING_MODEL": "mini"} if "--mini" in extra else {}
extra = [x for x in extra if x != "--mini"]
here = os.path.dirname(os.path.abspath(__file__))
app = modal.App.lookup("inkling2-mini-base", create_if_missing=True)
img = (modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0").entrypoint([])
       .env({"PYTHONPATH": "/workspace", "CUDA_DEVICE_MAX_CONNECTIONS": "1", "HF_HOME": "/vol/hf",
             "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HALO_IN_CONTAINER": "1",
             "TOKENIZERS_PARALLELISM": "false"} | env)
       .add_local_dir(here, "/w", ignore=["**/__pycache__/**", "launch.py", "results/**"]))
vol = modal.Volume.from_name("inkling2-mini-base", create_if_missing=True, version=2)
cmd = (f"mkdir -p /vol/runs/{run} && nvidia-smi -L >> /vol/runs/{run}/job.log && "
       f"python /w/job.py {run} {stages} {' '.join(extra)} >> /vol/runs/{run}/job.log 2>&1; "
       f"echo EXIT=$? >> /vol/runs/{run}/job.log; sync")
sb = modal.Sandbox.create("bash", "-lc", cmd, app=app, image=img, gpu=gpu, volumes={"/vol": vol},
                          secrets=[modal.Secret.from_name("huggingface-secret-2")], timeout=10 * 3600)
print("sandbox", sb.object_id, flush=True)
