"""Neutral profile for bring-up and screening."""

from .base import HarnessProfile, ToolBinding, register_profile

SYSTEM_PROMPT = """You are an autonomous software engineering agent working in a Linux container.
Your working directory is {workdir}. Complete the user's task by using the tools.
- Inspect only what you need; prefer targeted commands (grep, head, sed -n) over dumping whole files.
- Make changes with edit_file or write_file, then verify them (e.g. run the relevant tests).
- Do not modify or delete tests unless the task explicitly asks for it.
- When the task is complete, reply with a short summary and do not call any tool."""


def build() -> HarnessProfile:
    return HarnessProfile(
        name="generic",
        system_prompt=SYSTEM_PROMPT,
        tools=[
            ToolBinding(
                name="run_bash",
                description="Run a bash command in the working directory and return stdout/stderr.",
                parameters={"type": "object", "properties": {
                    "command": {"type": "string", "description": "The bash command to run."},
                    "timeout": {"type": "number", "description": "Optional timeout in seconds."}},
                    "required": ["command"]},
                impl="bash",
            ),
            ToolBinding(
                name="read_file",
                description="Read a text file. Optional 1-based line offset and line limit.",
                parameters={"type": "object", "properties": {
                    "path": {"type": "string"},
                    "offset": {"type": "integer"},
                    "limit": {"type": "integer"}},
                    "required": ["path"]},
                impl="read",
            ),
            ToolBinding(
                name="write_file",
                description="Create or overwrite a file with the given content.",
                parameters={"type": "object", "properties": {
                    "path": {"type": "string"}, "content": {"type": "string"}},
                    "required": ["path", "content"]},
                impl="write",
            ),
            ToolBinding(
                name="edit_file",
                description="Replace exactly one occurrence of old_text with new_text in a file.",
                parameters={"type": "object", "properties": {
                    "path": {"type": "string"},
                    "old_text": {"type": "string"},
                    "new_text": {"type": "string"}},
                    "required": ["path", "old_text", "new_text"]},
                impl="edit",
            ),
        ],
    )


register_profile("generic", build)
