"""Launcher wrapper: registers the environment, then runs Halo's environmental GRPO script.

    torchrun --nproc_per_node=1 ft_cyber_auth/train.py ft_cyber_auth/configs/qwen3-4b-cyber-auth-lora.yaml

A Ray actor's own registry holds only Halo's built-in environments, so the factory has
to be registered in the training process and reach the actors as an import of a module
every node can import. That is what importing `ft_cyber_auth.environment` here does.
"""

import ft_cyber_auth.environment  # noqa: F401 — its import registers the environment factory
from halo.entrypoints.script import with_distributed_teardown
from scripts.training.grpo.environmental import main

if __name__ == "__main__":
    with_distributed_teardown(main)()
