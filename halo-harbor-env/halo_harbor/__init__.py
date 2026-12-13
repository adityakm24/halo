"""halo-harbor-env: run Harbor-format agent tasks as RL environments in Halo.

The package has two layers:

* A Halo-independent core (task loading, sandboxes, tools, harness profiles,
  grading, a standalone agent loop). It runs anywhere with Python 3.10+.
* A thin Halo adapter (``halo_harbor.halo_env``) that is only importable inside
  the Halo 1.3.0 image.
"""

try:  # Use the OS certificate store (needed behind corporate TLS inspection, e.g. on a work Mac)
    import truststore as _truststore

    _truststore.inject_into_ssl()
except Exception:  # noqa: BLE001  optional dependency
    pass

from .task import HarborTask, TaskLoadError, VerifierConfig
from .episode import EpisodeConfig, HarborEpisode
from .grader import GradeResult, grade_task

__all__ = [
    "HarborTask",
    "TaskLoadError",
    "VerifierConfig",
    "EpisodeConfig",
    "HarborEpisode",
    "GradeResult",
    "grade_task",
]

__version__ = "0.3.0b0"
