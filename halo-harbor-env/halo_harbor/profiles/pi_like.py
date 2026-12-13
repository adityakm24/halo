"""Profile imitating the pi coding agent (github.com/earendil-works/pi).

VERIFY before the main run (Day 3):
  * tool names and argument names/types exactly as pi advertises them
    (expected: read, write, edit, bash; edit's argument names may be camelCase),
  * pi's system prompt text (check pi's licence before copying it; if it can't be
    copied, keep this paraphrase and say so in the write-up),
  * how pi formats tool results (truncation notes, exit codes).
Put the verified prompt in ``pi_system_prompt.txt`` next to this file; it
overrides the paraphrase below.
"""

from pathlib import Path

from .base import HarnessProfile, ToolBinding, register_profile

_PARAPHRASE = """You are an expert coding assistant operating in a terminal. You help by reading files,
executing commands, editing code, and writing new files. Working directory: {workdir}.
Available tools: read (read file contents), bash (execute bash commands), edit (make surgical
edits to files by replacing exact text), write (create or overwrite files).
Guidelines: use bash for file operations like ls, grep, find; use read to examine files before editing;
use edit for precise changes (old text must match exactly); use write only for new files or complete
rewrites; be concise. When the task is done, answer without calling a tool."""


def _system_prompt() -> str:
    override = Path(__file__).with_name("pi_system_prompt.txt")
    return override.read_text(encoding="utf-8") if override.is_file() else _PARAPHRASE


def build() -> HarnessProfile:
    return HarnessProfile(
        name="pi_like",
        system_prompt=_system_prompt(),
        tools=[
            ToolBinding("read", "Read the contents of a file. Supports offset/limit for large files.",
                        {"type": "object", "properties": {
                            "path": {"type": "string", "description": "Path to the file (relative or absolute)"},
                            "offset": {"type": "integer", "description": "Line number to start from (1-indexed)"},
                            "limit": {"type": "integer", "description": "Maximum number of lines to read"}},
                         "required": ["path"]}, impl="read"),
            ToolBinding("bash", "Execute a bash command in the current working directory.",
                        {"type": "object", "properties": {
                            "command": {"type": "string", "description": "Bash command to execute"},
                            "timeout": {"type": "number", "description": "Timeout in seconds (optional)"}},
                         "required": ["command"]}, impl="bash"),
            ToolBinding("edit", "Edit a file by replacing exact text. The old text must match exactly once.",
                        {"type": "object", "properties": {
                            "path": {"type": "string"},
                            "oldText": {"type": "string", "description": "Exact text to find and replace"},
                            "newText": {"type": "string", "description": "New text to replace it with"}},
                         "required": ["path", "oldText", "newText"]}, impl="edit",
                        arg_map={"oldText": "old_text", "newText": "new_text"}),
            ToolBinding("write", "Write content to a file. Creates the file and parent directories if needed.",
                        {"type": "object", "properties": {
                            "path": {"type": "string"}, "content": {"type": "string"}},
                         "required": ["path", "content"]}, impl="write"),
        ],
    )


register_profile("pi_like", build)
