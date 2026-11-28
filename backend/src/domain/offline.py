"""Offline term selection for the stage crew's capacity-limited terminal.

The full reviewed model keeps every fitted main effect and every supported
cross offset.  The hanging crew's terminal can only hold a fixed number of
non-intercept coefficients, so we enumerate subsets of the fitted terms and
keep the subset that:

* uses at most ``offline_capacity`` terms (the intercept never occupies a slot);
* rounds every retained coefficient, intercept included, to 0.001 mm with
  half-up rounding, while dropped terms count as zero;
* recomputes scores on the original 0～30 mm range;
* leaves every pending seam on the same side of the 8 mm recheck line as the
  reviewed full model, where exactly 8 mm belongs to the high side;
* minimises the largest absolute peak-height error on measured holdout seams,
  breaking ties by term count and then by coefficient names.

When no subset satisfies the side constraint, no offline package is exported
and no version is minted.
"""

import hashlib
import json
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from itertools import combinations

from .evaluation import HoldoutEvaluation
from .features import (
    CROSS_TERM,
    EDGE_TERM,
    SEAM_TERM,
    CrossModel,
    feature_key,
    pair_of,
)
from .records import MAX_WRINKLE_MM, SeamRecord

RECHECK_MM = 8.0
MILLIMETER_QUANTUM = Decimal("0.001")
MIN_CAPACITY = 1
MAX_CAPACITY = 20
TERM_LABELS = {
    SEAM_TERM: "缝型主效应",
    EDGE_TERM: "布边主效应",
    CROSS_TERM: "交叉残差修正",
}


def round_millimeter(value: float) -> float:
    """Round half up to the nearest 0.001 mm (banker's rounding is not used)."""
    return float(Decimal(repr(float(value))).quantize(
        MILLIMETER_QUANTUM, rounding=ROUND_HALF_UP))


def _clip(value: float) -> float:
    return min(MAX_WRINKLE_MM, max(0.0, value))


@dataclass(frozen=True)
class SideCheck:
    row: SeamRecord
    full_mm: float
    offline_mm: float

    @property
    def high_side(self) -> bool:
        return self.full_mm >= RECHECK_MM

    @property
    def consistent(self) -> bool:
        return (self.offline_mm >= RECHECK_MM) == self.high_side


@dataclass(frozen=True)
class OfflinePackage:
    version: str
    capacity: int
    intercept: float
    terms: dict[str, float]
    max_abs_error_mm: float
    worst_holdout_id: str
    side_checks: list[SideCheck]

    @property
    def terms_used(self) -> int:
        return len(self.terms)

    def predict(self, pair: tuple[str, str]) -> float:
        """Recompute a peak height from the exported terms only."""
        seam, edge = pair
        value = self.intercept
        value += self.terms.get(feature_key(SEAM_TERM, seam), 0.0)
        value += self.terms.get(feature_key(EDGE_TERM, edge), 0.0)
        value += self.terms.get(feature_key(CROSS_TERM, seam, edge), 0.0)
        return _clip(value)


def candidate_terms(model: CrossModel) -> list[tuple[str, float]]:
    """All non-intercept coefficients sharing the terminal's slots, sorted by key."""
    terms: dict[str, float] = {}
    for seam, coefficient in model.seams.items():
        terms[feature_key(SEAM_TERM, seam)] = coefficient
    for edge, coefficient in model.edges.items():
        terms[feature_key(EDGE_TERM, edge)] = coefficient
    for pair, coefficient in model.offsets.items():
        terms[feature_key(CROSS_TERM, *pair)] = coefficient
    return sorted(terms.items())


def _version(capacity: int, intercept: float, terms: dict[str, float]) -> str:
    payload = {
        "capacity": capacity,
        "intercept": intercept,
        "terms": [[key, terms[key]] for key in sorted(terms)],
    }
    digest = hashlib.sha1(json.dumps(
        payload, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    return f"offline-{digest.hexdigest()[:12]}"


def build_offline_package(
    model: CrossModel,
    holdout: HoldoutEvaluation,
    pending: list[SeamRecord],
    capacity: int,
) -> OfflinePackage | None:
    """Return the best feasible offline package, or ``None`` when no subset works."""
    if type(capacity) is not int or not MIN_CAPACITY <= capacity <= MAX_CAPACITY:
        raise ValueError(
            f"离线系数字数名额必须为 {MIN_CAPACITY}～{MAX_CAPACITY} 的整数。")

    candidates = candidate_terms(model)
    names = [name for name, _ in candidates]
    coefficients = [round_millimeter(value) for _, value in candidates]
    index = {name: position for position, name in enumerate(names)}
    intercept = round_millimeter(model.intercept)
    total = len(names)

    def active_indices(row: SeamRecord) -> list[int]:
        seam, edge = pair_of(row)
        positions = []
        for key in (feature_key(SEAM_TERM, seam), feature_key(EDGE_TERM, edge),
                    feature_key(CROSS_TERM, seam, edge)):
            if key in index:
                positions.append(index[key])
        return positions

    held = [(active_indices(item.row), item.row["wrinkle_mm"], item.row["id"])
            for item in holdout.records]
    pending_sides = [
        (active_indices(row), model.predict(pair_of(row)).cross_mm >= RECHECK_MM)
        for row in pending
    ]

    def score(indices: list[int], mask: int) -> float:
        value = intercept
        for position in indices:
            if mask & (1 << position):
                value += coefficients[position]
        return _clip(value)

    best: tuple[float, int, tuple[str, ...], int] | None = None
    for size in range(min(capacity, total) + 1):
        for combo in combinations(range(total), size):
            mask = 0
            for position in combo:
                mask |= 1 << position

            feasible = True
            for indices, full_high in pending_sides:
                if (score(indices, mask) >= RECHECK_MM) != full_high:
                    feasible = False
                    break
            if not feasible:
                continue

            max_error = 0.0
            for indices, actual, _ in held:
                error = abs(actual - score(indices, mask))
                if error > max_error:
                    max_error = error
            chosen_names = tuple(names[position] for position in combo)
            candidate_key = (max_error, size, chosen_names)
            if best is None or candidate_key < best[:3]:
                best = (max_error, size, chosen_names, mask)

    if best is None:
        return None

    max_error, _, chosen_names, mask = best
    terms = {names[position]: coefficients[position]
             for position in range(total) if mask & (1 << position)}
    package = OfflinePackage(
        version=_version(capacity, intercept, terms),
        capacity=capacity,
        intercept=intercept,
        terms=terms,
        max_abs_error_mm=max_error,
        worst_holdout_id="",
        side_checks=[],
    )

    worst_id = ""
    worst_error = -1.0
    for item in holdout.records:
        error = abs(item.row["wrinkle_mm"] - package.predict(pair_of(item.row)))
        if error > worst_error:
            worst_error, worst_id = error, item.row["id"]
    side_checks = [
        SideCheck(row, model.predict(pair_of(row)).cross_mm,
                  package.predict(pair_of(row)))
        for row in pending
    ]
    return OfflinePackage(
        version=package.version,
        capacity=capacity,
        intercept=intercept,
        terms=terms,
        max_abs_error_mm=worst_error,
        worst_holdout_id=worst_id,
        side_checks=side_checks,
    )
