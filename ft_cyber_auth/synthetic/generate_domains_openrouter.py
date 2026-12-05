"""Generates additional real-world authorization domains via OpenRouter.

The shipped corpus and built-in 6 domains saturate the near-duplicate filter once
thousands of OpenFGA tasks are drawn, because role and type names make up most of
an OpenFGA model's text. This script asks an OpenRouter model for distinct
enterprise authorization vocabularies conforming strictly to `Domain`, validates
every identifier for OpenFGA/Cedar syntax, and writes `openrouter_domains.json`.

Every label in the resulting dataset still comes exclusively from the pinned
OpenFGA / Cedar engines — OpenRouter supplies only domain vocabularies.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.request
from pathlib import Path
from typing import Any

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "anthropic/claude-sonnet-4.6"

TARGET_DOMAINS = [
    ("cloud_iam", "Cloud infrastructure IAM (projects, clusters, buckets, secrets, service accounts)"),
    ("fintech_ledger", "Fintech ledger & card issuing (ledgers, settlements, disputes, payout batches)"),
    ("saas_billing", "B2B SaaS multi-tenant billing (subscriptions, invoices, seats, usage meters)"),
    ("code_hosting", "Source code hosting & CI/CD (orgs, repos, branches, runners, releases)"),
    ("iot_fleet", "Industrial IoT device fleet (sites, gateways, devices, firmware channels)"),
    ("media_studio", "Streaming media production studio (shows, cuts, dailies, licensing vaults)"),
    ("supply_chain", "Global freight & customs logistics (shipments, manifests, terminals, carriers)"),
    ("insurance_claims", "Insurance underwriting & claims (policies, claims, adjusters, reserves)"),
    ("legal_discovery", "Corporate legal e-discovery (matters, productions, privilege logs, briefs)"),
    ("research_lab", "Biotech / physics research lab (protocols, datasets, instruments, notebooks)"),
    ("telecom_network", "Telecom carrier provisioning (regions, towers, circuits, subscriber profiles)"),
    ("gov_licensing", "Municipal permitting & licensing (agencies, permits, inspections, appeals)"),
]

IDENT_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9_]{1,28}$")
ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{1,30}$")
LOWER_IDENT_RE = re.compile(r"^[a-z][a-z0-9_]{1,24}$")

SYSTEM_PROMPT = """You generate structured JSON domain vocabularies for OpenFGA and Cedar authorization models.
Return ONLY a single valid JSON object (no markdown fences, no commentary) matching the exact schema requested.
All type names must be PascalCase ASCII identifiers (e.g., "Cluster", "Invoice").
All role_names and extra_types must be distinct, domain-specific, lowercase snake_case ASCII identifiers (2-20 chars).
All entity IDs must be lowercase ASCII with digits/hyphens/dots (e.g., "prod-us-east-1", "a.chen").
Never reuse generic names like "viewer", "editor", "owner", "member", "admin" for role_names — use authentic domain-specific role names."""


def _load_env_key(name: str) -> str:
    val = os.environ.get(name, "").strip()
    if val:
        return val
    env_path = Path(__file__).resolve().parents[2] / ".env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                if k.strip() == name:
                    return v.strip().strip('"').strip("'")
    raise RuntimeError(f"{name} not found in environment or {env_path}")


def _call_openrouter(api_key: str, model: str, batch: list[tuple[str, str]]) -> dict[str, Any]:
    desc = "\n".join(f"- {name}: {summary}" for name, summary in batch)
    user_prompt = f"""Generate a JSON object {{"domains": [...]}} containing exactly {len(batch)} domain objects for:
{desc}

Each domain object MUST have these exact keys and counts:
- "name": exact domain name from the list above
- "principal_type": PascalCase string
- "team_type": PascalCase string
- "division_type": PascalCase string
- "resource_type": PascalCase string
- "folder_type": PascalCase string
- "vault_type": PascalCase string
- "action_groups": list of 2 pairs: [["writeGroupName", ["Act1", "Act2", "Act3", "Act4"]], ["readGroupName", ["Act5", "Act6"]]]
- "principal_ids": list of 16 unique lowercase person/handle ids (e.g. "m.patel", "k.tanaka")
- "team_ids": list of 6 unique lowercase ids
- "division_ids": list of 4 unique lowercase ids
- "resource_ids": list of 12 unique lowercase ids
- "folder_ids": list of 6 unique lowercase ids
- "vault_ids": list of 4 unique lowercase ids
- "clearance_attr", "limit_attr", "unit_attr", "regions_attr", "on_call_attr", "classified_attr", "sensitivity_attr", "owner_attr", "absent_attr", "context_flag", "context_amount": lowercase snake_case ASCII attribute names
- "extra_types": list of 6 unique lowercase snake_case resource/container type names (distinct from principal/team/division/resource/folder/vault types)
- "role_names": list of 10 unique lowercase snake_case domain-specific role names (no "viewer"/"editor"/"owner"/"member"/"suspended"/"withheld"/"barred")
- "region_values": list of 4 short uppercase region codes (e.g. "NA", "EU", "APAC", "LATAM")
- "unit_values": list of 4 lowercase business unit slugs

Ensure zero duplicate identifiers within any domain."""

    payload = {
        "model": model,
        "temperature": 0.4,
        "max_tokens": 8000,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    }
    req = urllib.request.Request(
        OPENROUTER_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/whitecircle/halo",
            "X-Title": "Halo Cyber Auth Synthetic Domains",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    text = data["choices"][0]["message"]["content"].strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text)
    return json.loads(text)


def _clean_ident(val: str, lower: bool = False) -> str:
    s = re.sub(r"[^a-zA-Z0-9_]", "_", val.strip())
    if lower:
        s = s.lower()
    if not s or not s[0].isalpha():
        s = "x_" + s
    return s[:24]


def _clean_id(val: str) -> str:
    s = re.sub(r"[^a-z0-9._-]", "-", val.strip().lower()).strip(".-")
    if not s or not s[0].isalnum():
        s = "id-" + s
    return s[:30]


def _validate_domain(raw: dict[str, Any]) -> dict[str, Any]:
    banned_roles = {"member", "suspended", "withheld", "barred", "parent"}
    reserved_types = {"user"}

    d: dict[str, Any] = {
        "name": _clean_ident(raw["name"], lower=True),
        "principal_type": _clean_ident(raw["principal_type"]),
        "team_type": _clean_ident(raw["team_type"]),
        "division_type": _clean_ident(raw["division_type"]),
        "resource_type": _clean_ident(raw["resource_type"]),
        "folder_type": _clean_ident(raw["folder_type"]),
        "vault_type": _clean_ident(raw["vault_type"]),
    }
    used_types = reserved_types | {
        d[k].lower()
        for k in ("principal_type", "team_type", "division_type", "resource_type", "folder_type", "vault_type")
    }
    extra = []
    for t in raw.get("extra_types", []):
        ct = _clean_ident(t, lower=True)
        if ct not in used_types and ct not in extra:
            extra.append(ct)
            used_types.add(ct)
    if len(extra) < 4:
        raise ValueError(f"{d['name']}: need >=4 unique extra_types, got {extra}")
    d["extra_types"] = extra

    roles = []
    for r in raw.get("role_names", []):
        cr = _clean_ident(r, lower=True)
        if cr not in banned_roles and cr not in used_types and cr not in roles:
            roles.append(cr)
    if len(roles) < 7:
        raise ValueError(f"{d['name']}: need >=7 unique role_names, got {roles}")
    d["role_names"] = roles

    groups = []
    for grp_name, acts in raw["action_groups"]:
        groups.append([_clean_ident(grp_name), [_clean_ident(a) for a in acts]])
    d["action_groups"] = groups

    for key, min_n in (
        ("principal_ids", 10),
        ("team_ids", 4),
        ("division_ids", 3),
        ("resource_ids", 8),
        ("folder_ids", 4),
        ("vault_ids", 3),
    ):
        vals = list(dict.fromkeys(_clean_id(v) for v in raw[key]))
        if len(vals) < min_n:
            raise ValueError(f"{d['name']}.{key}: need >={min_n}, got {len(vals)}")
        d[key] = vals

    for attr in (
        "clearance_attr",
        "limit_attr",
        "unit_attr",
        "regions_attr",
        "on_call_attr",
        "classified_attr",
        "sensitivity_attr",
        "owner_attr",
        "absent_attr",
        "context_flag",
        "context_amount",
    ):
        d[attr] = _clean_ident(raw[attr], lower=True)

    d["region_values"] = [str(v).strip().upper()[:8] for v in raw["region_values"]][:6]
    d["unit_values"] = [_clean_id(v) for v in raw["unit_values"]][:6]
    return d


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent / "openrouter_domains.json",
    )
    args = parser.parse_args()

    api_key = _load_env_key("OPENROUTER_API_KEY")
    all_domains: list[dict[str, Any]] = []
    # Two batches of 6 so each call stays well within token limits and fast.
    for start in range(0, len(TARGET_DOMAINS), 6):
        batch = TARGET_DOMAINS[start : start + 6]
        print(f"Requesting {len(batch)} domains via OpenRouter ({args.model})...", flush=True)
        resp = _call_openrouter(api_key, args.model, batch)
        for item in resp["domains"]:
            all_domains.append(_validate_domain(item))

    out = {
        "provider": "openrouter",
        "model": args.model,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "count": len(all_domains),
        "domains": all_domains,
    }
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Wrote {len(all_domains)} validated domains to {args.out}")


if __name__ == "__main__":
    main()
