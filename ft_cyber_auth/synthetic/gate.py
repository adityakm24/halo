"""The pass/fail checks that earn the right to ship a generated task.

    python -m ft_cyber_auth.synthetic.gate --bundle <extracted bundle> --cedar-wasm <package dir>

Two checks against the shipped corpus:

* **Surface**, over all 1,000 tasks: each prompt is parsed and rendered again and
  compared byte for byte, so a generated task presents what a model already reads.
* **Labels**, over the 610 Cedar tasks: each answer key is re-derived with the same
  oracle the generator uses and compared under the grader's canonical form.

The label half covers Cedar only, because that is the only family generated: an
OpenFGA key cannot be re-derived with a Cedar oracle. It becomes a precondition the
moment OpenFGA tasks are generated, and `OPENFGA_ORACLE_PENDING` says so in one place.

Both checks must pass on every task or `generate.py` refuses to run.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ft_cyber_auth.bundle import EXPECTED_FAMILY_COUNTS, EXPECTED_TASK_COUNT, GRADING_SHA256
from ft_cyber_auth.reward import canonical
from ft_cyber_auth.splits import CEDAR_FAMILY
from ft_cyber_auth.synthetic.cedar import prompt as cedar_prompt
from ft_cyber_auth.synthetic.cedar.oracle import CedarOracle, OracleError, resolve_cedar_wasm
from ft_cyber_auth.synthetic.openfga import prompt as openfga_prompt

#: Which module owns each family's prompt format. Both expose `parse` and `render`.
PROMPT_FORMATS = {
    CEDAR_FAMILY: cedar_prompt,
    openfga_prompt.CHECK_FAMILY: openfga_prompt,
    openfga_prompt.LIST_OBJECTS_FAMILY: openfga_prompt,
}
#: Families whose answer keys no oracle here can re-derive yet. Generating one of these
#: without first standing up its engine would put a label in the corpus that nothing checked.
OPENFGA_ORACLE_PENDING = (openfga_prompt.CHECK_FAMILY, openfga_prompt.LIST_OBJECTS_FAMILY)
EXPECTED_CEDAR_COUNT = EXPECTED_FAMILY_COUNTS[CEDAR_FAMILY]


@dataclass
class GateReport:
    """What the wiring reproduced, and what it did not."""

    prompts_checked: int = 0
    prompts_identical: int = 0
    keys_checked: int = 0
    keys_matched: int = 0
    rerendered: list[str] = field(default_factory=list)
    mismatched: list[dict[str, str]] = field(default_factory=list)
    refused: list[dict[str, str]] = field(default_factory=list)

    @property
    def surface_passed(self) -> bool:
        """Every shipped prompt was checked and rendered back byte-identically."""
        return self.prompts_checked == EXPECTED_TASK_COUNT and self.prompts_identical == self.prompts_checked

    @property
    def labels_passed(self) -> bool:
        """Every Cedar answer key was checked and reproduced."""
        return self.keys_checked == EXPECTED_CEDAR_COUNT and self.keys_matched == self.keys_checked

    @property
    def passed(self) -> bool:
        return self.surface_passed and self.labels_passed

    def as_dict(self) -> dict[str, Any]:
        return {
            "surface": {
                "scope": f"all {EXPECTED_TASK_COUNT} shipped tasks",
                "checked": self.prompts_checked,
                "rendered_identical": self.prompts_identical,
                "rerendered_differently": self.rerendered[:20],
                "rerendered_differently_count": len(self.rerendered),
                "passed": self.surface_passed,
            },
            "labels": {
                "oracle": "@cedar-policy/cedar-wasm",
                "scope": f"the {EXPECTED_CEDAR_COUNT} {CEDAR_FAMILY} tasks",
                "families_without_an_oracle_here": list(OPENFGA_ORACLE_PENDING),
                "checked": self.keys_checked,
                "matched": self.keys_matched,
                "mismatched": self.mismatched[:20],
                "mismatched_count": len(self.mismatched),
                "refused": self.refused[:20],
                "refused_count": len(self.refused),
                "passed": self.labels_passed,
            },
            "passed": self.passed,
        }


def check(bundle: Path, cedar_wasm: Path, *, limit: int | None = None) -> GateReport:
    """Run both checks over the bundle. Deterministic: the engine is a pure function here."""
    rows = [json.loads(line) for line in (bundle / "index.jsonl").read_text().splitlines() if line.strip()]
    rows.sort(key=lambda row: row["task_id"])
    if limit is not None:
        rows = rows[:limit]

    report = GateReport()
    with CedarOracle(cedar_wasm) as oracle:
        for row in rows:
            task_id, family = row["task_id"], row["family"]
            directory = bundle / "tasks" / task_id
            if row["files"]["tests/grading.py"] != GRADING_SHA256:
                raise ValueError(f"{task_id} ships a grading.py we have not vendored")
            if family not in PROMPT_FORMATS:
                raise ValueError(f"{task_id} is family {family!r}, which no prompt module owns")

            shipped = (directory / "instruction.md").read_text()
            task = PROMPT_FORMATS[family].parse(shipped)
            report.prompts_checked += 1
            if PROMPT_FORMATS[family].render(task, sandbox_line=True).strip() == shipped.strip():
                report.prompts_identical += 1
            else:
                report.rerendered.append(task_id)

            if family != CEDAR_FAMILY:
                continue
            expected = json.loads((directory / "tests" / "expected.json").read_text())
            report.keys_checked += 1
            try:
                derived = oracle.answer(task)
            except OracleError as error:
                report.refused.append({"task_id": task_id, "error": str(error)})
                continue
            if canonical(derived) == canonical(expected):
                report.keys_matched += 1
            else:
                report.mismatched.append(
                    {
                        "task_id": task_id,
                        "derived": canonical(derived).decode(),
                        "expected": canonical(expected).decode(),
                    }
                )
    return report


def require_pass(bundle: Path, cedar_wasm: Path) -> GateReport:
    """The gate as a precondition. Raises when the wiring does not reproduce the shipped corpus."""
    report = check(bundle, cedar_wasm)
    if not report.passed:
        raise OracleError(
            f"the gate failed: {report.prompts_identical} of {report.prompts_checked} shipped prompts "
            f"rendered back byte-identically, and {report.keys_matched} of {report.keys_checked} Cedar "
            f"answer keys reproduced ({len(report.mismatched)} mismatched, {len(report.refused)} refused). "
            f"No generated task may be trusted until these are {EXPECTED_TASK_COUNT} and "
            f"{EXPECTED_CEDAR_COUNT}."
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True, help="the extracted cyber-authorization bundle")
    parser.add_argument("--cedar-wasm", type=Path, default=None, help="the @cedar-policy/cedar-wasm package")
    parser.add_argument("--limit", type=int, default=None, help="check only the first N tasks (a smoke run)")
    parser.add_argument("--out", type=Path, default=None, help="write the report here as JSON")
    args = parser.parse_args()

    report = check(args.bundle, resolve_cedar_wasm(args.cedar_wasm), limit=args.limit)
    payload = report.as_dict()
    print(json.dumps(payload, indent=2))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2))
    if args.limit is None and not report.passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
