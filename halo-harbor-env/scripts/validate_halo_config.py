"""Check a training config with Halo's own parser, without GPUs (run inside the Halo image):

    python scripts/validate_halo_config.py configs/gemma4-26b-a4b-harbor-grpo.yaml

1. parses the YAML into Halo's environmental-GRPO dataclasses (unknown or invalid keys raise, as at launch),
2. builds the `harbor` environment from the resulting env config (with the sandbox backend forced to `local`),
   so every `environment_kwargs` key is checked against the constructor.
"""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(path: str) -> int:
    from trl import GRPOConfig

    import halo_harbor.register  # noqa: F401
    from halo.configs.grpo_environmental import AsyncRolloutConfig, EnvironmentalGRPOScriptArguments, EnvironmentConfig
    from halo.configs.parallelism_arguments import ParallelismArguments
    from halo.configs.script_arguments import ModelArguments
    from halo.environments.registry import build_environment
    from halo.configs.parser import HaloArgumentParser

    values = yaml.safe_load(Path(path).read_text())
    # Check-only: this runs on a CPU container, where TrainingArguments refuses bf16 unless use_cpu is set.
    # The real launch (on GPUs) uses the YAML unchanged.
    values["use_cpu"] = True
    parser = HaloArgumentParser((EnvironmentalGRPOScriptArguments, EnvironmentConfig, AsyncRolloutConfig,
                                 GRPOConfig, ModelArguments, ParallelismArguments))
    args, env_config, async_config, grpo, model, dist = parser.parse_dict(values)
    print("[PASS] parsed by Halo:", type(args).__name__, type(env_config).__name__, type(async_config).__name__)
    cfg = env_config.to_env_config()
    cfg["sandbox_backend"] = "local"
    env = build_environment(env_config.environment_type, cfg)
    print("[PASS] built environment:", type(env).__name__, "max_turns", env.max_turns,
          "tools", [t["function"]["name"] for t in env.get_tools_schema()])
    print(f"       lr={grpo.learning_rate} steps={grpo.max_steps} gens={grpo.num_generations} "
          f"grad_acc={grpo.gradient_accumulation_steps} context_fields={args.context_fields}")
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
