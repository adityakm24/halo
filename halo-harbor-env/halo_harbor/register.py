"""Import this module to register ``environment_type: harbor`` with Halo."""

from halo.environments.registry import register_environment

from .halo_env import HarborEnvironment


def _factory(env_config):
    return HarborEnvironment(**env_config)  # forward the whole config (custom.md)


register_environment("harbor", _factory)
