"""Halo training entrypoint with the Harbor environment registered.

    torchrun --nproc_per_node=2 scripts/train_harbor.py configs/gemma4-26b-a4b-harbor-grpo.yaml

(or via whitehalo; see README). Pattern from Halo custom.md.
"""
import halo_harbor.register  # noqa: F401  registers "harbor"
from halo.entrypoints.script import with_distributed_teardown
from scripts.training.grpo.environmental import main  # Halo's stock script (run from the Halo repo root)

if __name__ == "__main__":
    with_distributed_teardown(main)()
