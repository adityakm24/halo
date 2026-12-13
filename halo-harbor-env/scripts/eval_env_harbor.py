"""Run Halo's eval_env.py with the Harbor environment registered.

    python scripts/eval_env_harbor.py --env_type harbor --training_config <cfg>.yaml \
        --dataset <jsonl-dir> --split train --base_url http://localhost:8000/v1 --model <served> \
        --num_examples 5 --save_trajectories /tmp/harbor.jsonl
"""
import runpy

import halo_harbor.register  # noqa: F401

if __name__ == "__main__":
    runpy.run_path("scripts/environments/inference/eval_env.py", run_name="__main__")  # Halo repo path
