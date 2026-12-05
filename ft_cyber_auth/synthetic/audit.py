"""The quality bar a generated batch has to clear, and the report that proves it did.

Summary statistics hide degeneracy, so this module measures the three things that went
wrong before — label skew, near-duplication and pattern collapse — and writes samples
out for a person to read, because the shipped corpus's `a::""` naming problem is
invisible in every aggregate.
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ft_cyber_auth.synthetic.cedar.prompt import ANSWER_LINE, REPLY_LINE, SANDBOX_LINE, SEMANTICS_LINE

#: Character shingle width for the near-duplicate measure.
SHINGLE_WIDTH = 5
#: The shipped corpus's own median self-similarity, which a generated task stays below.
CORPUS_SELF_SIMILARITY = 0.73
#: What this generator accepts. The measure has a floor on this task format: two tasks in
#: one domain sit near 0.6 however different their policies and entities are, because the
#: entity JSON's structure, the attribute names and Cedar's own keywords are most of the
#: characters. Across domains the same measure reads about 0.22, which is where the content
#: difference shows. So this sits under the corpus's own figure rather than near zero, and
#: `report.json` publishes the whole distribution instead of this one number.
MAX_SIMILARITY = 0.70
#: The label share a batch is steered towards, measured over decisions, not tasks.
TARGET_ALLOW_SHARE = 0.50

_FIXED_LINES = (SEMANTICS_LINE, ANSWER_LINE, SANDBOX_LINE, REPLY_LINE)


def body(prompt: str) -> str:
    """The task without the lines every task shares.

    Every Cedar prompt opens with the same two lines of semantics and closes with one
    instruction, about 700 identical characters. Left in, they make any two tasks look
    alike and the measure says nothing, so similarity is measured over what differs.
    """
    kept = [line for line in prompt.split("\n") if line.strip() and line not in _FIXED_LINES]
    return "\n".join(kept)


def shingles(text: str, width: int = SHINGLE_WIDTH) -> frozenset[str]:
    """The text as a set of overlapping character windows."""
    squeezed = " ".join(text.split())
    if len(squeezed) <= width:
        return frozenset({squeezed})
    return frozenset(squeezed[index : index + width] for index in range(len(squeezed) - width + 1))


#: Width of the word shingle used for the near-duplicate filter. A 5-character shingle
#: cannot tell a copy from a different task on this format: measured over the shipped
#: held-out split it calls 134 of 156 tasks near-duplicates, and a 5-word shingle calls
#: 20. The statistic is set by the granularity rather than by the corpus, so the filter
#: uses the granularity that discriminates and `report.json` publishes several.
WORD_SHINGLE_WIDTH = 5
MAX_WORD_SIMILARITY = 0.5


def word_shingles(text: str, width: int = WORD_SHINGLE_WIDTH) -> frozenset[str]:
    """The text as a set of overlapping word windows."""
    words = text.split()
    if len(words) <= width:
        return frozenset({" ".join(words)})
    return frozenset(" ".join(words[index : index + width]) for index in range(len(words) - width + 1))


def jaccard(left: frozenset[str], right: frozenset[str]) -> float:
    """Set overlap, 0.0 when either side is empty."""
    if not left or not right:
        return 0.0
    intersection = len(left & right)
    if not intersection:
        return 0.0
    return intersection / (len(left) + len(right) - intersection)


def reaches(left: frozenset[str], right: frozenset[str], threshold: float) -> bool:
    """Whether `jaccard(left, right)` is at least `threshold`, deciding it cheaply where it can.

    Jaccard is bounded above by the ratio of the two set sizes, so two texts of very
    different lengths cannot be near-duplicates and need no intersection computed. The
    shipped Cedar prompts are a few hundred shingles against a generated task's few
    thousand, which is what makes the check over the whole corpus affordable. The bound is
    exact, so this rejects nothing an intersection would have accepted.
    """
    if not left or not right:
        return False
    smaller, larger = sorted((len(left), len(right)))
    if smaller / larger < threshold:
        return False
    return jaccard(left, right) >= threshold


class SimilarityIndex:
    """Holds the shingle sets a candidate is checked against, and grows as rows are accepted."""

    def __init__(self, reference: list[frozenset[str]] | None = None, threshold: float = MAX_SIMILARITY) -> None:
        self._reference = list(reference or [])
        self._accepted: list[frozenset[str]] = []
        self._threshold = threshold

    def exceeds(self, candidate: frozenset[str]) -> bool:
        """Whether `candidate` is a near-duplicate of the existing corpus or of a row already taken."""
        return any(reaches(candidate, held, self._threshold) for held in self._reference) or any(
            reaches(candidate, held, self._threshold) for held in self._accepted
        )

    def sampled_reference_overlap(self, candidate: frozenset[str], rng: random.Random, size: int = 120) -> float:
        """The highest exact similarity between `candidate` and a sample of the existing corpus.

        Sampled, and exact within the sample: the acceptance check above settles most
        reference pairs by the size bound alone and so cannot report a value for them.
        """
        held = self._reference if len(self._reference) <= size else rng.sample(self._reference, size)
        return max((jaccard(candidate, other) for other in held), default=0.0)

    def accept(self, candidate: frozenset[str]) -> None:
        self._accepted.append(candidate)


@dataclass
class DecisionTally:
    """Allow and deny counts over individual request decisions, which is where skew lives."""

    allow: int = 0
    deny: int = 0

    @property
    def total(self) -> int:
        return self.allow + self.deny

    @property
    def allow_share(self) -> float:
        return self.allow / self.total if self.total else 0.0

    def add(self, expected: dict[str, Any]) -> None:
        for result in expected["results"]:
            if result["decision"] == "allow":
                self.allow += 1
            else:
                self.deny += 1

    def would_improve(self, expected: dict[str, Any], target: float = TARGET_ALLOW_SHARE) -> bool:
        """True when accepting this answer moves the batch's allow share towards `target`.

        A batch with no decisions yet accepts anything; after that a candidate is taken
        when it closes the gap, or when the batch is already within one decision of the
        target, so the filter steers the mix without starving either label.
        """
        if self.total == 0:
            return True
        candidate = DecisionTally(self.allow, self.deny)
        candidate.add(expected)
        return abs(candidate.allow_share - target) <= max(abs(self.allow_share - target), 1.0 / candidate.total)


@dataclass
class BooleanTally:
    """True and false counts over `openfga-check` decisions, steered the same way as Cedar's.

    Balance is measured per family, never in aggregate: balancing the aggregate is what
    left the corpus's deny prior intact on an externally written set.
    """

    true: int = 0
    false: int = 0

    @property
    def total(self) -> int:
        return self.true + self.false

    @property
    def true_share(self) -> float:
        return self.true / self.total if self.total else 0.0

    def add(self, expected: dict[str, Any]) -> None:
        for decision in expected["decisions"]:
            if decision:
                self.true += 1
            else:
                self.false += 1

    def would_improve(self, expected: dict[str, Any], target: float = TARGET_ALLOW_SHARE) -> bool:
        """True when accepting this answer moves the batch's true share towards `target`."""
        if self.total == 0:
            return True
        candidate = BooleanTally(self.true, self.false)
        candidate.add(expected)
        return abs(candidate.true_share - target) <= max(abs(self.true_share - target), 1.0 / candidate.total)


def feature_coverage(
    patterns_per_task: list[tuple[str, ...]], features_of: dict[str, tuple[str, ...]]
) -> dict[str, float]:
    """The share of tasks whose policy set uses each Cedar feature."""
    if not patterns_per_task:
        return {}
    counts: Counter[str] = Counter()
    for names in patterns_per_task:
        used = {feature for name in names for feature in features_of.get(name, ())}
        counts.update(used)
    return {feature: round(count / len(patterns_per_task), 4) for feature, count in sorted(counts.items())}


def answer_shape(expecteds: list[dict[str, Any]]) -> dict[str, Any]:
    """What the answer keys look like: decision mix, determining-set sizes, how often errors fire."""
    tally = DecisionTally()
    determining: Counter[int] = Counter()
    errors: Counter[int] = Counter()
    requests_with_errors = 0
    total_requests = 0
    for expected in expecteds:
        tally.add(expected)
        for result in expected["results"]:
            total_requests += 1
            determining[len(result["determining"])] += 1
            errors[len(result["errors"])] += 1
            if result["errors"]:
                requests_with_errors += 1
    return {
        "requests": total_requests,
        "allow": tally.allow,
        "deny": tally.deny,
        "allow_share": round(tally.allow_share, 4),
        "determining_size_histogram": dict(sorted(determining.items())),
        "errors_size_histogram": dict(sorted(errors.items())),
        "requests_with_errors_share": round(requests_with_errors / total_requests, 4) if total_requests else 0.0,
    }


def histogram(values: list[int]) -> dict[int, int]:
    return dict(sorted(Counter(values).items()))


def write_samples(path: Path, rows: list[dict[str, Any]], rng: random.Random, count: int = 12) -> None:
    """A readable sample: some drawn at random, then one per domain, prompt and key in full.

    Aggregates cannot show that a batch is semantically empty. This file is how a person
    checks that it is not, so it holds whole tasks rather than excerpts.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    drawn = rng.sample(rows, min(count, len(rows)))
    by_domain: dict[str, dict[str, Any]] = {}
    for row in rows:
        by_domain.setdefault(row["source_scenario"], row)

    blocks = ["# Random sample\n"]
    for row in drawn:
        blocks.append(_sample_block(row))
    blocks.append("\n# One per domain\n")
    for domain in sorted(by_domain):
        blocks.append(_sample_block(by_domain[domain]))
    path.write_text("\n".join(blocks))


def _sample_block(row: dict[str, Any]) -> str:
    return (
        f"\n{'=' * 100}\n"
        f"task_id: {row['task_id']}   domain: {row['source_scenario']}   split: {row['split']}\n"
        f"patterns: {', '.join(row.get('patterns', ()))}\n"
        f"{'=' * 100}\n"
        f"{row['prompt']}\n\n"
        f"--- answer key (from the Cedar engine) ---\n{row['answer']}\n"
    )


def reference_shingles(prompts: list[str]) -> list[frozenset[str]]:
    """Shingle sets for a corpus a generated task must not resemble."""
    return [shingles(body(prompt)) for prompt in prompts]



def pairwise_overlap(rows: list[dict[str, Any]], rng: random.Random, pairs: int = 800) -> dict[str, Any]:
    """Similarity between generated tasks, split by whether they share a domain.

    Sampled rather than exhaustive: the full matrix is quadratic and the split medians
    are what the number is for. Same-domain pairs sit near this measure's floor on this
    task format; cross-domain pairs are where a content difference shows.
    """
    if len(rows) < 2:
        return {}
    cached = {row["task_id"]: shingles(body(row["prompt"])) for row in rows}
    same: list[float] = []
    cross: list[float] = []
    for _ in range(pairs):
        left, right = rng.sample(rows, 2)
        value = jaccard(cached[left["task_id"]], cached[right["task_id"]])
        bucket = same if left["source_scenario"] == right["source_scenario"] else cross
        bucket.append(value)

    def summary(values: list[float]) -> dict[str, Any]:
        if not values:
            return {"pairs": 0}
        ordered = sorted(values)
        return {
            "pairs": len(ordered),
            "median": round(ordered[len(ordered) // 2], 4),
            "max": round(ordered[-1], 4),
        }

    return {"same_domain": summary(same), "cross_domain": summary(cross)}


def overlap_profile(
    prompts: list[str], reference: list[str], rng: random.Random, sample: int = 120
) -> dict[str, Any]:
    """Each prompt's nearest neighbour in `reference`, measured at several granularities.

    One number cannot carry this: the same 390 shipped tasks read as 0.875 similar at
    5-character shingles and 0.420 at 5-word, so the statistic is set by the granularity
    rather than by the corpus. Published as a profile for that reason, and no claim of
    leak-freeness should rest on any row of it — that rests on provenance instead, since a
    generated task contains no shipped task by construction.
    """
    held = reference if len(reference) <= sample else rng.sample(reference, sample)
    measures = {
        "char_5": lambda text: shingles(text, 5),
        "char_20": lambda text: shingles(text, 20),
        "word_5": word_shingles,
    }
    out: dict[str, Any] = {}
    for name, make in measures.items():
        reference_sets = [make(body(text)) for text in held]
        nearest = sorted(
            max((jaccard(make(body(text)), other) for other in reference_sets), default=0.0)
            for text in prompts
        )
        out[name] = {
            "min": round(nearest[0], 4),
            "median": round(nearest[len(nearest) // 2], 4),
            "max": round(nearest[-1], 4),
        }
    return out
