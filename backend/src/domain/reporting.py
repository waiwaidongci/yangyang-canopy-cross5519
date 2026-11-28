"""Review tables and a coefficient export for reproducing individual scores."""

from collections import Counter

from .evaluation import HoldoutEvaluation, ScoredSeam
from .features import CROSS_TERM, EDGE_TERM, SEAM_TERM, CrossModel, Support, feature_key, pair_of
from .offline import RECHECK_MM, TERM_LABELS, OfflinePackage


def _table(key: str, title: str, labels: dict[str, str], rows: list[dict]) -> dict:
    return {"key": key, "title": title, "columns": list(labels), "labels": labels, "rows": rows}


def _pairs(model: CrossModel, holdout: HoldoutEvaluation, pending: list[ScoredSeam]) -> dict:
    held_counts = Counter(pair_of(item.row) for item in holdout.records)
    pending_counts = Counter(pair_of(item.row) for item in pending)
    pairs = sorted(model.support.keys() | held_counts.keys() | pending_counts.keys())
    rows = []
    for seam, edge in pairs:
        pair = seam, edge
        support = model.support.get(pair, Support())
        offset = model.offsets.get(pair)
        rows.append({
            "seam_type": seam, "edge_finish": edge, "train_rows": support.rows,
            "train_lots": support.lots, "holdout_rows": held_counts[pair],
            "pending_rows": pending_counts[pair], "status": model.status(pair),
            "feature_key": feature_key(CROSS_TERM, *pair) if offset is not None else "",
            "offset_mm": round(offset, 4) if offset is not None else None,
        })
    return _table("cross_support", "缝型与布边组合支持度", {
        "seam_type": "缝型", "edge_finish": "布边处理", "train_rows": "训练缝位数",
        "train_lots": "训练批次数", "holdout_rows": "留出缝位数", "pending_rows": "待抽缝位数",
        "status": "启用或回退原因", "feature_key": "启用的特征键", "offset_mm": "交叉修正（mm）",
    }, rows)


def _batches(evaluation: HoldoutEvaluation) -> dict:
    rows = [{
        "lot_id": batch.lot_id, "samples": batch.rows, "crossed": batch.crossed,
        "main_mae_mm": round(batch.main_mae, 4), "cross_mae_mm": round(batch.cross_mae, 4),
        "gain_mm": round(batch.gain, 4),
    } for batch in evaluation.batches]
    return _table("holdout_lots", "整批留出误差对账", {
        "lot_id": "留出批次", "samples": "实测缝位数", "crossed": "启用交叉数",
        "main_mae_mm": "主效应 MAE（mm）", "cross_mae_mm": "交叉 MAE（mm）",
        "gain_mm": "MAE 改善（mm）",
    }, rows)


SCORE_LABELS = {
    "id": "缝位编号", "lot_id": "裁缝批次", "seam_type": "缝型", "edge_finish": "布边处理",
    "main_mm": "主效应估计（mm）", "cross_mm": "交叉方案估计（mm）", "status": "启用或回退原因",
}


def _score_row(item: ScoredSeam) -> dict:
    row = item.row
    return {
        "id": row["id"], "lot_id": row["lot_id"], "seam_type": row["seam_type"],
        "edge_finish": row["edge_finish"], "main_mm": round(item.score.main_mm, 4),
        "cross_mm": round(item.score.cross_mm, 4), "status": item.score.reason,
    }


def _held_records(evaluation: HoldoutEvaluation) -> dict:
    return _table("holdout_seams", "留出缝位实测与估计", {
        **SCORE_LABELS, "actual_mm": "实测峰高（mm）",
    }, [{**_score_row(item), "actual_mm": item.row["wrinkle_mm"]} for item in evaluation.records])


def _pending_records(pending: list[ScoredSeam]) -> dict:
    ordered = sorted(pending, key=lambda item: (-item.score.cross_mm, item.row["id"]))
    rows = []
    for rank, item in enumerate(ordered, start=1):
        if not item.score.uses_cross:
            action = "补抽该组合"
        elif item.score.cross_mm >= RECHECK_MM:
            action = "优先复检"
        else:
            action = "常规复检"
        rows.append({"priority": rank, **_score_row(item), "action": action})
    return _table("pending_queue", "待抽检缝位清单", {
        "priority": "按估计峰高排序", **SCORE_LABELS, "action": "抽检动作",
    }, rows)


def _coefficients(model: CrossModel) -> dict:
    rows = [{"feature_key": "intercept", "term": "截距", "coefficient_mm": model.intercept}]
    for kind, label, terms in ((SEAM_TERM, "缝型主效应", model.seams),
                              (EDGE_TERM, "布边主效应", model.edges)):
        for level, coefficient in sorted(terms.items()):
            rows.append({"feature_key": feature_key(kind, level), "term": label,
                         "coefficient_mm": coefficient})
    for pair, coefficient in sorted(model.offsets.items()):
        rows.append({"feature_key": feature_key(CROSS_TERM, *pair), "term": "交叉残差修正",
                     "coefficient_mm": coefficient})
    return _table("feature_terms", "可复用的特征和系数", {
        "feature_key": "特征键", "term": "系数类型", "coefficient_mm": "系数（mm）",
    }, rows)


def _offline_tables(package: OfflinePackage) -> list[dict]:
    term_rows = [{
        "feature_key": "intercept", "term": "截距",
        "coefficient_mm": package.intercept, "occupies_slot": 0,
    }]
    for key in sorted(package.terms):
        kind = key.split(":", 1)[0]
        term_rows.append({
            "feature_key": key, "term": TERM_LABELS.get(kind, kind),
            "coefficient_mm": package.terms[key], "occupies_slot": 1,
        })
    terms_table = _table("offline_terms", "装台终端离线系数（千分位）", {
        "feature_key": "特征键", "term": "系数类型",
        "coefficient_mm": "系数（mm）", "occupies_slot": "是否占用名额",
    }, term_rows)

    side_rows = []
    for rank, check in enumerate(sorted(
            package.side_checks, key=lambda item: (-item.offline_mm, item.row["id"])), start=1):
        side_rows.append({
            "priority": rank, "id": check.row["id"], "lot_id": check.row["lot_id"],
            "seam_type": check.row["seam_type"], "edge_finish": check.row["edge_finish"],
            "reviewed_mm": round(check.full_mm, 4), "offline_mm": round(check.offline_mm, 4),
            "reviewed_side": "高侧（≥8mm）" if check.high_side else "低侧（<8mm）",
            "offline_side": "高侧（≥8mm）" if check.offline_mm >= RECHECK_MM else "低侧（<8mm）",
            "consistent": "一致" if check.consistent else "不一致",
        })
    side_table = _table("offline_side_check", "离线模型 8 毫米侧别复核", {
        "priority": "按离线估计排序", "id": "缝位编号", "lot_id": "裁缝批次",
        "seam_type": "缝型", "edge_finish": "布边处理",
        "reviewed_mm": "已复核模型估计（mm）", "offline_mm": "离线模型估计（mm）",
        "reviewed_side": "已复核侧别", "offline_side": "离线侧别", "consistent": "侧别是否一致",
    }, side_rows)

    meta_table = _table("offline_version", "离线版本与名额", {
        "version": "离线版本号", "capacity": "名额上限", "terms_used": "实际占用名额",
        "max_abs_error_mm": "留出最大峰高误差（mm）", "worst_holdout_id": "误差最大的留出缝位",
    }, [{
        "version": package.version, "capacity": package.capacity,
        "terms_used": package.terms_used,
        "max_abs_error_mm": round(package.max_abs_error_mm, 4),
        "worst_holdout_id": package.worst_holdout_id,
    }])
    return [meta_table, terms_table, side_table]


def build_report(
    model: CrossModel, holdout: HoldoutEvaluation, pending: list[ScoredSeam],
    offline: OfflinePackage | None = None,
) -> dict:
    fallback = sum(batch.rows - batch.crossed for batch in holdout.batches)
    gain_mm = round(holdout.gain, 4)
    worsened = sum(round(batch.gain, 4) < 0 for batch in holdout.batches)
    warnings = []
    if not model.offsets:
        warnings.append("当前训练支持门槛下没有可启用的交叉组合，所有缝位采用主效应估计。")
    if fallback:
        warnings.append(f"留出样本中有 {fallback} 条采用回退，启用范围见组合支持度表。")
    if gain_mm <= 0:
        warnings.append("交叉方案在本次整批留出中未降低总体误差，复检排序建议沿用主效应并补抽。")
    elif worsened:
        warnings.append(f"总体误差下降，但有 {worsened} 个留出批次误差上升，需逐批复核。")
    if not pending:
        warnings.append("当前没有待抽检批次，复检清单为空。")

    tables = [
        _pairs(model, holdout, pending), _batches(holdout), _held_records(holdout),
        _pending_records(pending), _coefficients(model),
    ]
    offline_summary = None
    if offline is None:
        warnings.append(
            "当前名额下没有满足 8 毫米侧别约束的离线选法，本次不导出离线版本，"
            "同名额重试前请先放宽名额或调整台账。")
    else:
        tables.extend(_offline_tables(offline))
        offline_summary = {
            "version": offline.version,
            "capacity": offline.capacity,
            "terms_used": offline.terms_used,
            "max_abs_error_mm": round(offline.max_abs_error_mm, 4),
            "pending_side_consistent": all(check.consistent for check in offline.side_checks),
        }

    return {
        "summary": (
            f"训练阶段启用 {len(model.offsets)} 个交叉组合。两种方案共用主效应，"
            f"在 {len(holdout.batches)} 个留出批次的 {len(holdout.records)} 条实测缝位上对照，"
            "每批先算平均绝对误差，再对批次等权平均。MAE 改善为正表示交叉方案误差下降。"
        ),
        "metrics": {
            "留出批次数": len(holdout.batches), "主效应 MAE（mm）": round(holdout.main_mae, 4),
            "交叉 MAE（mm）": round(holdout.cross_mae, 4), "MAE 改善（mm）": gain_mm,
            "留出交叉覆盖率（%）": round(holdout.coverage, 2),
        },
        "offline": offline_summary,
        "tables": tables,
        "warnings": warnings,
    }
