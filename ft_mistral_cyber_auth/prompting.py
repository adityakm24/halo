"""One prompt format for inference and training.

Mistral-7B-Instruct-v0.3 has no system role, so the system message is folded into the first user turn.
prep_sft.py applies the same fold to the training rows, so train and eval see identical prompts.
"""
from __future__ import annotations

DATASET = "adityakm24/cyber-auth-halo-dataset"
REVISION = "3b353fe02f1226b7cadfc26961e055d5dd3ec29b"
TASKS_FILE = "shipped/tasks.jsonl"
SFT_FILE = "train/sft_balanced_v9.jsonl"

SYSTEM = ("You are a static authorization-policy reviewer. Read the policy, the relationships and the requests, "
          "then answer with exactly one JSON object in the shape the task asks for, and nothing else.")


def fold(messages: list[dict]) -> list[dict]:
    """Merge a leading system message into the first user message."""
    if not messages or messages[0]["role"] != "system":
        return messages
    system, rest = messages[0]["content"], messages[1:]
    first = dict(rest[0], content=f"{system}\n\n{rest[0]['content']}")
    return [first, *rest[1:]]


def task_messages(prompt: str) -> list[dict]:
    return fold([{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}])
