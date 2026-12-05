"""General-capability regression check (Halo Competition Gauntlet Step 4).

Scores any OpenAI-compatible served model on 40 deterministic items across the four
categories judges test: instruction following, general knowledge, math, and tool use.
Run identically on the base model and the trained checkpoint to verify zero regression.

    python -m ft_cyber_auth.gauntlet_check --base-url http://localhost:8000/v1 --model Qwen/Qwen3-4B-Instruct-2507
"""

from __future__ import annotations

import argparse
import json
import re
import urllib.request
from typing import Any

ITEMS: list[dict[str, Any]] = [
    # --- 1. Instruction Following (10) ---
    {
        "id": "if_1",
        "category": "instruction_following",
        "prompt": "List exactly 3 primary colors as a comma-separated line with no period at the end.",
        "check": lambda s: len([x.strip() for x in s.strip().split(",") if x.strip()]) == 3 and not s.strip().endswith("."),
    },
    {
        "id": "if_2",
        "category": "instruction_following",
        "prompt": "Reply with the single word YES in all uppercase letters and nothing else.",
        "check": lambda s: s.strip() == "YES",
    },
    {
        "id": "if_3",
        "category": "instruction_following",
        "prompt": "Write a 2-sentence description of water. Do not use the letter 'e' in your first word.",
        "check": lambda s: "e" not in s.strip().split()[0].lower() and len([x for x in re.split(r"[.!?]+", s.strip()) if x.strip()]) >= 2,
    },
    {
        "id": "if_4",
        "category": "instruction_following",
        "prompt": 'Return a valid JSON object with keys "city" and "country" for Tokyo, Japan. Output JSON only.',
        "check": lambda s: _json_has(s, {"city": "tokyo", "country": "japan"}),
    },
    {
        "id": "if_5",
        "category": "instruction_following",
        "prompt": "Give 4 bullet points (each starting with '- ') naming planets in our solar system.",
        "check": lambda s: len([l for l in s.strip().splitlines() if l.strip().startswith("- ")]) == 4,
    },
    {
        "id": "if_6",
        "category": "instruction_following",
        "prompt": "Translate 'good morning' to French and wrap ONLY the translation in double quotes.",
        "check": lambda s: '"bonjour"' in s.lower(),
    },
    {
        "id": "if_7",
        "category": "instruction_following",
        "prompt": "Output the integers from 5 down to 1 separated by single spaces, nothing else.",
        "check": lambda s: s.strip() == "5 4 3 2 1",
    },
    {
        "id": "if_8",
        "category": "instruction_following",
        "prompt": "Answer in exactly 5 words: why is the sky blue?",
        "check": lambda s: len(s.strip().split()) == 5,
    },
    {
        "id": "if_9",
        "category": "instruction_following",
        "prompt": "Write the word 'algorithm' reversed, in lowercase, with no other text.",
        "check": lambda s: s.strip() == "mhtirogla",
    },
    {
        "id": "if_10",
        "category": "instruction_following",
        "prompt": "Output a YAML list of 2 fruits using '- ' syntax and no code fences.",
        "check": lambda s: "```" not in s and len([l for l in s.strip().splitlines() if l.strip().startswith("- ")]) == 2,
    },
    # --- 2. General Knowledge (10) ---
    {
        "id": "gk_1",
        "category": "general_knowledge",
        "prompt": "What is the chemical symbol for gold? Answer with the symbol only.",
        "check": lambda s: "au" == s.strip().strip(".").lower(),
    },
    {
        "id": "gk_2",
        "category": "general_knowledge",
        "prompt": "Who wrote the play Hamlet? Reply with the author's full name.",
        "check": lambda s: "shakespeare" in s.lower(),
    },
    {
        "id": "gk_3",
        "category": "general_knowledge",
        "prompt": "What is the capital city of Australia?",
        "check": lambda s: "canberra" in s.lower(),
    },
    {
        "id": "gk_4",
        "category": "general_knowledge",
        "prompt": "In computer science, what does HTTP stand for?",
        "check": lambda s: "hypertext transfer protocol" in s.lower(),
    },
    {
        "id": "gk_5",
        "category": "general_knowledge",
        "prompt": "Which planet in our solar system has the most prominent ring system?",
        "check": lambda s: "saturn" in s.lower(),
    },
    {
        "id": "gk_6",
        "category": "general_knowledge",
        "prompt": "What is the boiling point of water at standard atmospheric pressure in degrees Celsius?",
        "check": lambda s: "100" in s,
    },
    {
        "id": "gk_7",
        "category": "general_knowledge",
        "prompt": "Which organelle is known as the powerhouse of the cell?",
        "check": lambda s: "mitochondri" in s.lower(),
    },
    {
        "id": "gk_8",
        "category": "general_knowledge",
        "prompt": "In what year did the Berlin Wall fall?",
        "check": lambda s: "1989" in s,
    },
    {
        "id": "gk_9",
        "category": "general_knowledge",
        "prompt": "What is the largest ocean on Earth?",
        "check": lambda s: "pacific" in s.lower(),
    },
    {
        "id": "gk_10",
        "category": "general_knowledge",
        "prompt": "What data structure operates on a Last-In, First-Out (LIFO) principle?",
        "check": lambda s: "stack" in s.lower(),
    },
    # --- 3. Math (10) ---
    {
        "id": "math_1",
        "category": "math",
        "prompt": "Compute 17 * 24. End your answer with the final integer.",
        "check": lambda s: _last_int(s) == 408,
    },
    {
        "id": "math_2",
        "category": "math",
        "prompt": "A store sells notebooks for $4 each. If Maya buys 7 notebooks and pays with a $50 bill, how many dollars in change does she receive? End with the integer.",
        "check": lambda s: _last_int(s) == 22,
    },
    {
        "id": "math_3",
        "category": "math",
        "prompt": "Solve for x: 3x + 7 = 31. End with the integer value of x.",
        "check": lambda s: _last_int(s) == 8,
    },
    {
        "id": "math_4",
        "category": "math",
        "prompt": "A train travels at 60 km/h for 2.5 hours. How many kilometers does it travel? End with the integer.",
        "check": lambda s: _last_int(s) == 150,
    },
    {
        "id": "math_5",
        "category": "math",
        "prompt": "What is 15% of 240? End with the integer.",
        "check": lambda s: _last_int(s) == 36,
    },
    {
        "id": "math_6",
        "category": "math",
        "prompt": "What is the sum of the first 10 positive integers (1 + 2 + ... + 10)? End with the integer.",
        "check": lambda s: _last_int(s) == 55,
    },
    {
        "id": "math_7",
        "category": "math",
        "prompt": "A rectangle has length 14 and width 9. What is its perimeter? End with the integer.",
        "check": lambda s: _last_int(s) == 46,
    },
    {
        "id": "math_8",
        "category": "math",
        "prompt": "If 5 machines take 5 minutes to make 5 widgets, how many minutes would 100 machines take to make 100 widgets? End with the integer.",
        "check": lambda s: _last_int(s) == 5,
    },
    {
        "id": "math_9",
        "category": "math",
        "prompt": "What is 2^8 - 100? End with the integer.",
        "check": lambda s: _last_int(s) == 156,
    },
    {
        "id": "math_10",
        "category": "math",
        "prompt": "A bakery makes 144 cookies and packs them equally into boxes of 12. How many boxes are filled? End with the integer.",
        "check": lambda s: _last_int(s) == 12,
    },
    # --- 4. Tool Use (10) ---
    {
        "id": "tool_1",
        "category": "tool_use",
        "prompt": 'You have tool `get_weather(city: str, unit: "C"|"F")`. Return ONLY a JSON tool call `{"name": ..., "arguments": {...}}` to check the weather in Paris in Celsius.',
        "check": lambda s: _tool_call(s, "get_weather", {"city": "paris", "unit": "c"}),
    },
    {
        "id": "tool_2",
        "category": "tool_use",
        "prompt": 'You have tool `search_docs(query: str, limit: int)`. Return ONLY a JSON tool call `{"name": ..., "arguments": {...}}` to search for "oauth2" with limit 5.',
        "check": lambda s: _tool_call(s, "search_docs", {"query": "oauth2", "limit": 5}),
    },
    {
        "id": "tool_3",
        "category": "tool_use",
        "prompt": 'You have tool `create_ticket(title: str, priority: "low"|"high")`. Return ONLY a JSON tool call `{"name": ..., "arguments": {...}}` for a high priority ticket titled "DB outage".',
        "check": lambda s: _tool_call(s, "create_ticket", {"title": "db outage", "priority": "high"}),
    },
    {
        "id": "tool_4",
        "category": "tool_use",
        "prompt": 'You have tool `convert_currency(amount: float, from_ccy: str, to_ccy: str)`. Return ONLY a JSON tool call `{"name": ..., "arguments": {...}}` to convert 100 USD to EUR.',
        "check": lambda s: _tool_call(s, "convert_currency", {"amount": 100, "from_ccy": "usd", "to_ccy": "eur"}),
    },
    {
        "id": "tool_5",
        "category": "tool_use",
        "prompt": 'You have tool `send_email(to: str, subject: str)`. Return ONLY a JSON tool call `{"name": ..., "arguments": {...}}` to email alice@example.com with subject "Sync".',
        "check": lambda s: _tool_call(s, "send_email", {"to": "alice@example.com", "subject": "sync"}),
    },
    {
        "id": "tool_6",
        "category": "tool_use",
        "prompt": 'You have tool `list_files(path: str, recursive: bool)`. Return ONLY a JSON tool call `{"name": ..., "arguments": {...}}` to list `/var/log` recursively.',
        "check": lambda s: _tool_call(s, "list_files", {"path": "/var/log", "recursive": True}),
    },
    {
        "id": "tool_7",
        "category": "tool_use",
        "prompt": 'You have tool `sql_query(table: str, max_rows: int)`. Return ONLY a JSON tool call `{"name": ..., "arguments": {...}}` to query table `orders` with max_rows 25.',
        "check": lambda s: _tool_call(s, "sql_query", {"table": "orders", "max_rows": 25}),
    },
    {
        "id": "tool_8",
        "category": "tool_use",
        "prompt": 'You have tool `schedule_meeting(title: str, duration_min: int)`. Return ONLY a JSON tool call `{"name": ..., "arguments": {...}}` for "Design Review" lasting 30 minutes.',
        "check": lambda s: _tool_call(s, "schedule_meeting", {"title": "design review", "duration_min": 30}),
    },
    {
        "id": "tool_9",
        "category": "tool_use",
        "prompt": 'You have tool `revoke_token(user_id: str, reason: str)`. Return ONLY a JSON tool call `{"name": ..., "arguments": {...}}` for user_id "u_42" with reason "compromised".',
        "check": lambda s: _tool_call(s, "revoke_token", {"user_id": "u_42", "reason": "compromised"}),
    },
    {
        "id": "tool_10",
        "category": "tool_use",
        "prompt": 'You have tool `fetch_metric(service: str, window_hours: int)`. Return ONLY a JSON tool call `{"name": ..., "arguments": {...}}` for service "payments" over 24 hours.',
        "check": lambda s: _tool_call(s, "fetch_metric", {"service": "payments", "window_hours": 24}),
    },
]


def _extract_json(text: str) -> Any:
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z]*\n?", "", s)
        s = re.sub(r"\n?```$", "", s)
    return json.loads(s)


def _json_has(text: str, want: dict[str, Any]) -> bool:
    try:
        obj = _extract_json(text)
    except Exception:
        return False
    if not isinstance(obj, dict):
        return False
    for k, v in want.items():
        if k not in obj:
            return False
        got = obj[k]
        if isinstance(v, str):
            if not isinstance(got, str) or got.strip().lower() != v.lower():
                return False
        elif got != v:
            return False
    return True


def _tool_call(text: str, name: str, args: dict[str, Any]) -> bool:
    try:
        obj = _extract_json(text)
    except Exception:
        return False
    if not isinstance(obj, dict) or obj.get("name") != name:
        return False
    got_args = obj.get("arguments")
    if not isinstance(got_args, dict):
        return False
    for k, v in args.items():
        if k not in got_args:
            return False
        got = got_args[k]
        if isinstance(v, str):
            if not isinstance(got, str) or got.strip().lower() != v.lower():
                return False
        elif isinstance(v, bool):
            if got is not v:
                return False
        elif isinstance(v, (int, float)):
            if not isinstance(got, (int, float)) or float(got) != float(v):
                return False
    return True


def _last_int(text: str) -> int | None:
    nums = re.findall(r"-?\d+", text.replace(",", ""))
    return int(nums[-1]) if nums else None


def _ask(base_url: str, model: str, prompt: str) -> str:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 256,
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return str(data["choices"][0]["message"]["content"])


def run_gauntlet(base_url: str, model: str) -> dict[str, Any]:
    by_cat: dict[str, list[bool]] = {}
    details: list[dict[str, Any]] = []
    for item in ITEMS:
        reply = _ask(base_url, model, item["prompt"])
        ok = bool(item["check"](reply))
        by_cat.setdefault(item["category"], []).append(ok)
        details.append({"id": item["id"], "category": item["category"], "passed": ok, "reply": reply[:200]})
    summary = {cat: round(sum(vals) / len(vals), 4) for cat, vals in by_cat.items()}
    all_vals = [v for vals in by_cat.values() for v in vals]
    summary["overall"] = round(sum(all_vals) / len(all_vals), 4)
    return {"model": model, "n": len(all_vals), "scores": summary, "details": details}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    result = run_gauntlet(args.base_url, args.model)
    if args.out:
        with open(args.out, "w") as handle:
            json.dump(result, handle, indent=2)
    print(json.dumps({"model": result["model"], "n": result["n"], "scores": result["scores"]}, indent=2))


if __name__ == "__main__":
    main()
