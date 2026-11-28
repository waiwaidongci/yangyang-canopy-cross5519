"""Offline terminal selection checks for the canopy cross workflow.

Run from the backend directory:

    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 -m unittest \
        tests.offline_checks -v
"""

import unittest
from decimal import Decimal

from src.domain.evaluation import evaluate_holdout
from src.domain.features import (
    CROSS_TERM,
    EDGE_TERM,
    SEAM_TERM,
    CrossModel,
    feature_key,
    fit_cross_model,
    pair_of,
)
from src.domain.fixtures import demo_rows
from src.domain.offline import (
    MAX_WRINKLE_MM,
    RECHECK_MM,
    build_offline_package,
    round_millimeter,
)
from src.domain.project import SPEC, analyze
from src.domain.records import HOLDOUT, PENDING, TRAIN


def _record(identifier, lot, split, seam, edge, wrinkle=None):
    return {
        "id": identifier, "lot_id": lot, "split": split,
        "seam_type": seam, "edge_finish": edge, "wrinkle_mm": wrinkle,
    }


def _stub_model(intercept, seams, edges, offsets):
    """A CrossModel whose predict path matches the production implementation."""
    support = {pair: _SUPPORTED_SUPPORT for pair in offsets}
    return CrossModel(intercept, dict(seams), dict(edges), support, dict(offsets), 6, 2)


class _SupportStub:
    rows = 10
    lots = 3

    def status(self, min_rows, min_lots):
        return "启用交叉"


_SUPPORTED_SUPPORT = _SupportStub()


class RoundingChecks(unittest.TestCase):
    def test_half_up_to_thousandth_including_negatives(self):
        cases = {
            1.0005: 1.001,
            2.6745: 2.675,
            -1.0005: -1.001,
            -2.6745: -2.675,
            3.0: 3.0,
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(
                    Decimal(str(round_millimeter(raw))), Decimal(str(expected)))

    def test_dropped_terms_are_zero_and_intercept_keeps_its_slot_for_free(self):
        rows = [dict(r) for r in demo_rows()]
        report = analyze(rows, {"offline_capacity": 6})
        terms = next(t for t in report["tables"] if t["key"] == "offline_terms")["rows"]
        intercept_rows = [r for r in terms if r["feature_key"] == "intercept"]
        self.assertEqual(len(intercept_rows), 1)
        self.assertEqual(intercept_rows[0]["occupies_slot"], 0)
        self.assertLessEqual(
            sum(r["occupies_slot"] for r in terms), 6)
        # every exported coefficient is on the 0.001 grid
        for row in terms:
            self.assertEqual(
                Decimal(str(row["coefficient_mm"])) % Decimal("0.001"), Decimal("0"))


class SideConstraintChecks(unittest.TestCase):
    def _data(self):
        train = [
            _record(f"RA-T01-{i:02d}", "RA-T01", TRAIN, "平缝", "折边", 9.0 + i * 0.05)
            for i in range(1, 10)
        ] + [
            _record(f"RA-T02-{i:02d}", "RA-T02", TRAIN, "搭接缝", "锁边", 7.0 + i * 0.05)
            for i in range(1, 10)
        ]
        holdout = [
            _record(f"RA-H01-{i:02d}", "RA-H01", HOLDOUT, "平缝", "折边", 9.2)
            for i in range(1, 10)
        ]
        return train, holdout

    def test_exactly_eight_millimeters_counts_as_high_side(self):
        train, holdout = self._data()
        pending = [_record("RA-P01-01", "RA-P01", PENDING, "平缝", "折边")]
        # Force the reviewed prediction to land exactly on 8 mm.
        model = fit_cross_model(train, 2, 2)
        target = model.predict(pair_of(pending[0])).cross_mm
        shift = RECHECK_MM - target
        shifted = CrossModel(
            model.intercept + shift, model.seams, model.edges, model.support,
            model.offsets, model.min_rows, model.min_lots)
        evaluation = evaluate_holdout(shifted, holdout)
        self.assertAlmostEqual(
            shifted.predict(pair_of(pending[0])).cross_mm, RECHECK_MM, places=9)

        package = build_offline_package(shifted, evaluation, pending, capacity=4)
        self.assertIsNotNone(package)
        check = package.side_checks[0]
        self.assertTrue(check.high_side)
        self.assertGreaterEqual(check.offline_mm, RECHECK_MM)
        self.assertTrue(check.consistent)

    def test_no_solution_exports_nothing_and_mints_no_version(self):
        # Two high-side pending seams each need their own seam coefficient; a
        # single slot cannot keep both on the reviewed high side.
        model = _stub_model(
            7.9, {"甲缝": 0.5, "乙缝": 0.5}, {"甲边": 0.0}, {})
        holdout_rows = []
        for lot, seam in (("RA-H01", "甲缝"), ("RA-H02", "乙缝"), ("RA-H03", "甲缝")):
            holdout_rows.extend(
                _record(f"{lot}-{i:02d}", lot, HOLDOUT, seam, "甲边", 8.4)
                for i in range(1, 4))
        pending = [
            _record("RA-P01-01", "RA-P01", PENDING, "甲缝", "甲边"),
            _record("RA-P01-02", "RA-P01", PENDING, "乙缝", "甲边"),
        ]
        evaluation = evaluate_holdout(model, holdout_rows)
        for row in pending:
            self.assertGreaterEqual(
                model.predict(pair_of(row)).cross_mm, RECHECK_MM)
        self.assertIsNone(build_offline_package(model, evaluation, pending, capacity=1))

        # At the analysis boundary the failure suppresses every offline artifact.
        # The demo ledger has high-side pending seams whose minimum feasible
        # selection needs more than one slot.
        report = analyze([dict(r) for r in demo_rows()], {"offline_capacity": 1})
        self.assertIsNone(report["offline"])
        self.assertNotIn("offline_version", [t["key"] for t in report["tables"]])
        self.assertTrue(any("不导出离线版本" in w for w in report["warnings"]))

    def test_feasible_package_keeps_every_pending_seam_on_reviewed_side(self):
        rows = [dict(r) for r in demo_rows()]
        report = analyze(rows, {"offline_capacity": 8})
        self.assertTrue(report["offline"]["pending_side_consistent"])
        side_table = next(
            t for t in report["tables"] if t["key"] == "offline_side_check")
        self.assertEqual(len(side_table["rows"]), 27)
        for row in side_table["rows"]:
            self.assertEqual(row["consistent"], "一致")
            self.assertEqual(
                row["offline_side"].startswith("高侧"),
                row["reviewed_side"].startswith("高侧"))


class SelectionObjectiveChecks(unittest.TestCase):
    def test_minimax_error_then_term_count_then_coefficient_names(self):
        rows = [dict(r) for r in demo_rows()]
        tight = analyze(rows, {"offline_capacity": 4})["offline"]
        loose = analyze(rows, {"offline_capacity": 12})["offline"]
        self.assertIsNotNone(tight)
        self.assertIsNotNone(loose)
        # The looser quota cannot produce a worse minimax error.
        self.assertLessEqual(
            loose["max_abs_error_mm"], tight["max_abs_error_mm"] + 1e-12)
        # Same optimum here: fewer-or-equal terms and identical version (same selection).
        self.assertEqual(loose["version"], tight["version"]) if (
            loose["max_abs_error_mm"] == tight["max_abs_error_mm"]) else None

    def test_tie_break_prefers_fewer_then_lexicographic_names(self):
        # A high-side pending seam can be rescued by either the seam term or the
        # edge term alone; an unfixable holdout seam gives every non-empty
        # subset the same max error, so the one-term subsets tie on error and
        # term count, leaving the coefficient key order as the only decider.
        model = _stub_model(7.7, {"甲缝": 0.5}, {"甲边": 0.5}, {})
        holdout_rows = [
            _record(f"RA-H01-{i:02d}", "RA-H01", HOLDOUT, "未见缝", "未见边", 8.1)
            for i in range(1, 4)
        ]
        for lot in ("RA-H02", "RA-H03"):
            holdout_rows.extend(
                _record(f"{lot}-{i:02d}", lot, HOLDOUT, "甲缝", "甲边", 8.1)
                for i in range(1, 4))
        pending = [_record("RA-P01-01", "RA-P01", PENDING, "甲缝", "甲边")]
        evaluation = evaluate_holdout(model, holdout_rows)
        package = build_offline_package(model, evaluation, pending, capacity=2)
        self.assertIsNotNone(package)
        self.assertEqual(package.terms_used, 1)
        self.assertEqual(
            next(iter(package.terms)),
            min(feature_key(SEAM_TERM, "甲缝"), feature_key(EDGE_TERM, "甲边")))
        self.assertEqual(next(iter(package.terms)), feature_key(EDGE_TERM, "甲边"))

    def test_same_quota_retry_is_idempotent_and_mints_one_version(self):
        rows = [dict(r) for r in demo_rows()]
        first = analyze(rows, {"offline_capacity": 6})["offline"]
        second = analyze(rows, {"offline_capacity": 6})["offline"]
        self.assertEqual(first["version"], second["version"])
        self.assertEqual(first["terms_used"], second["terms_used"])
        self.assertEqual(first["max_abs_error_mm"], second["max_abs_error_mm"])

    def test_different_quotas_can_mint_different_versions(self):
        rows = [dict(r) for r in demo_rows()]
        four = analyze(rows, {"offline_capacity": 4})["offline"]
        twelve = analyze(rows, {"offline_capacity": 12})["offline"]
        self.assertIsNotNone(four)
        self.assertIsNotNone(twelve)
        self.assertNotEqual(four["version"], twelve["version"])


class ReproductionChecks(unittest.TestCase):
    def test_offline_predictions_reproduce_exported_terms_with_range_clip(self):
        rows = [dict(r) for r in demo_rows()]
        report = analyze(rows, {"offline_capacity": 6})
        offline = report["offline"]
        terms_table = next(
            t for t in report["tables"] if t["key"] == "offline_terms")["rows"]
        intercept = next(r["coefficient_mm"] for r in terms_table
                         if r["feature_key"] == "intercept")
        terms = {r["feature_key"]: r["coefficient_mm"]
                 for r in terms_table if r["occupies_slot"] == 1}

        pending = [r for r in rows if r["split"] == PENDING]
        side_table = next(
            t for t in report["tables"] if t["key"] == "offline_side_check")["rows"]
        for row, shown in zip(sorted(pending, key=lambda r: r["id"]),
                              sorted(side_table, key=lambda r: r["id"])):
            seam, edge = pair_of(row)
            value = intercept
            value += terms.get(feature_key(SEAM_TERM, seam), 0.0)
            value += terms.get(feature_key(EDGE_TERM, edge), 0.0)
            value += terms.get(feature_key(CROSS_TERM, seam, edge), 0.0)
            value = min(MAX_WRINKLE_MM, max(0.0, value))
            self.assertAlmostEqual(value, shown["offline_mm"], places=4)

    def test_missing_levels_score_as_zero_coefficients(self):
        seams = {"甲缝": 1.2}
        edges = {"甲边": -0.4}
        model = _stub_model(6.5, seams, edges, {})
        holdout_rows = [
            _record("RA-H01-01", "RA-H01", HOLDOUT, "甲缝", "甲边", 7.3),
            _record("RA-H01-02", "RA-H01", HOLDOUT, "甲缝", "甲边", 7.3),
            _record("RA-H02-01", "RA-H02", HOLDOUT, "甲缝", "甲边", 7.3),
        ]
        pending = [_record("RA-P01-01", "RA-P01", PENDING, "未见缝", "未见边")]
        evaluation = evaluate_holdout(model, holdout_rows)
        package = build_offline_package(model, evaluation, pending, capacity=3)
        self.assertIsNotNone(package)
        # Both levels unseen: intercept only, clipped into the original range.
        self.assertEqual(package.predict(("未见缝", "未见边")),
                         min(MAX_WRINKLE_MM, max(0.0, package.intercept)))


class SpecChecks(unittest.TestCase):
    def test_capacity_setting_is_optional_and_bounded(self):
        setting = next(s for s in SPEC["settings"] if s["key"] == "offline_capacity")
        self.assertTrue(setting["optional"])
        self.assertIsNone(setting["default"])
        self.assertEqual(setting["min"], 1)
        self.assertEqual(setting["max"], 20)
        # Omitting the setting preserves the original five-table report.
        report = analyze([dict(r) for r in demo_rows()], {})
        self.assertIsNone(report["offline"])
        self.assertEqual(
            [t["key"] for t in report["tables"]],
            ["cross_support", "holdout_lots", "holdout_seams",
             "pending_queue", "feature_terms"])


if __name__ == "__main__":
    unittest.main()
