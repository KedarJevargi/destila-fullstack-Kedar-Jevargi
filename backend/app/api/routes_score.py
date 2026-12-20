from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict

from fastapi import APIRouter, Depends, HTTPException, Query

from app.api.deps import (
    get_chase_actions,
    get_chase_bundles,
    get_dataset,
    get_monte_carlo,
    get_score_result,
    get_vendor_drift,
)
from app.engine.dataset import FactoryDataset, parse_date
from app.engine.lead_time import fit_lead_time_model
from app.engine.ml_lead_time import fit_ml_arrival_model
from app.engine.scorer import WhatIfOverrides, _month_end
from app.engine.simulator import run_what_if
from app.schemas.api import (
    ChaseActionSchema,
    ChaseBundleSchema,
    ChaseListResponse,
    DailyReadinessItem,
    MonteCarloSchema,
    MonthScoreResponse,
    OrderReadinessItem,
    PlanLineSchema,
    RMDetailSchema,
    StageBreakdownItem,
    VendorDriftAlertSchema,
    WhatIfRequest,
    WhatIfResponse,
    WhatIfSummaryBlock,
)

router = APIRouter(prefix="/api", tags=["score"])


@router.get("/score/month", response_model=MonthScoreResponse)
def get_month_score(
    as_of_date: str = Query("2026-12-15"),
    month: str = Query("2026-12"),
    horizon: str = Query("within_month", pattern="^(within_month|on_planned_date)$"),
    include_cancelled: bool = Query(False),
    reconcile_missing_snapshots: bool = Query(True),
    naive_mode: bool = Query(False),
    use_ml: bool = Query(True),
    ds: FactoryDataset = Depends(get_dataset),
):
    res = get_score_result(
        ds,
        as_of_date=as_of_date,
        month=month,
        horizon=horizon,
        include_cancelled=include_cancelled,
        reconcile_missing_snapshots=reconcile_missing_snapshots,
        naive_mode=naive_mode,
        use_ml=use_ml,
    )
    mc = get_monte_carlo(ds, res)
    drifts = get_vendor_drift(ds, as_of_date)
    ml_model = fit_ml_arrival_model(ds, as_of_date, res.lead_time_model) if use_ml and not naive_mode else None

    # Aggregate daily breakdown (invariant: sums equal month totals)
    day_buckets: dict[str, dict] = defaultdict(
        lambda: {
            "planned_qty": 0.0,
            "actual_built_qty": 0.0,
            "confirmed_stock_qty": 0.0,
            "expected_supply_qty": 0.0,
            "expected_buildable_qty": 0.0,
            "at_risk_qty": 0.0,
            "planned_value": 0.0,
            "expected_value": 0.0,
            "value_at_risk": 0.0,
            "orders": set(),
            "blocked": 0,
        }
    )

    order_buckets: dict[str, dict] = defaultdict(
        lambda: {
            "customer_id": "",
            "customer_name": "",
            "so_due_date": "",
            "so_status": "",
            "planned_qty": 0.0,
            "actual_built_qty": 0.0,
            "confirmed_stock_qty": 0.0,
            "expected_supply_qty": 0.0,
            "expected_buildable_qty": 0.0,
            "at_risk_qty": 0.0,
            "planned_value": 0.0,
            "expected_value": 0.0,
            "value_at_risk": 0.0,
            "is_after_due_date": False,
            "has_unpriced_fg": False,
            "fgs": set(),
            "worst_stage": "Ready in stores",
            "worst_rm": None,
            "worst_risk": -1.0,
        }
    )

    stage_buckets: dict[str, dict] = defaultdict(
        lambda: {"lines_count": 0, "at_risk_units": 0.0, "value_at_risk": 0.0}
    )

    for l in res.lines:
        db = day_buckets[l.build_date]
        db["planned_qty"] += l.planned_qty
        db["actual_built_qty"] += l.actual_built_qty
        db["confirmed_stock_qty"] += l.confirmed_stock_qty
        db["expected_supply_qty"] += l.expected_supply_qty
        db["expected_buildable_qty"] += l.expected_buildable_qty
        db["at_risk_qty"] += l.at_risk_qty
        db["planned_value"] += l.planned_value
        db["expected_value"] += l.expected_value
        db["value_at_risk"] += l.value_at_risk
        db["orders"].add(l.so_id)
        if l.at_risk_qty > 0.5:
            db["blocked"] += 1

        ob = order_buckets[l.so_id]
        ob["customer_id"] = l.customer_id
        ob["customer_name"] = l.customer_name
        ob["so_due_date"] = l.so_due_date
        ob["so_status"] = l.so_status
        ob["planned_qty"] += l.planned_qty
        ob["actual_built_qty"] += l.actual_built_qty
        ob["confirmed_stock_qty"] += l.confirmed_stock_qty
        ob["expected_supply_qty"] += l.expected_supply_qty
        ob["expected_buildable_qty"] += l.expected_buildable_qty
        ob["at_risk_qty"] += l.at_risk_qty
        ob["planned_value"] += l.planned_value
        ob["expected_value"] += l.expected_value
        ob["value_at_risk"] += l.value_at_risk
        ob["is_after_due_date"] = ob["is_after_due_date"] or l.is_after_due_date
        ob["has_unpriced_fg"] = ob["has_unpriced_fg"] or l.is_price_estimated
        ob["fgs"].add(l.fg_code)
        if l.at_risk_qty > ob["worst_risk"]:
            ob["worst_risk"] = l.at_risk_qty
            ob["worst_stage"] = l.primary_bottleneck_stage
            ob["worst_rm"] = l.primary_bottleneck_rm

        if l.at_risk_qty > 0.5:
            sb = stage_buckets[l.primary_bottleneck_stage]
            sb["lines_count"] += 1
            sb["at_risk_units"] += l.at_risk_qty
            sb["value_at_risk"] += l.value_at_risk

    days = [
        DailyReadinessItem(
            build_date=dt,
            planned_qty=round(b["planned_qty"], 1),
            actual_built_qty=round(b["actual_built_qty"], 1),
            confirmed_stock_qty=round(b["confirmed_stock_qty"], 1),
            expected_supply_qty=round(b["expected_supply_qty"], 1),
            expected_buildable_qty=round(b["expected_buildable_qty"], 1),
            at_risk_qty=round(b["at_risk_qty"], 1),
            planned_value=round(b["planned_value"], 0),
            expected_value=round(b["expected_value"], 0),
            value_at_risk=round(b["value_at_risk"], 0),
            readiness_units_pct=round((b["expected_buildable_qty"] / b["planned_qty"] * 100.0) if b["planned_qty"] > 0 else 100.0, 1),
            readiness_value_pct=round((b["expected_value"] / b["planned_value"] * 100.0) if b["planned_value"] > 0 else 100.0, 1),
            orders_count=len(b["orders"]),
            blocked_lines_count=b["blocked"],
        )
        for dt, b in sorted(day_buckets.items())
    ]

    orders = [
        OrderReadinessItem(
            so_id=so_id,
            customer_id=b["customer_id"],
            customer_name=b["customer_name"],
            so_due_date=b["so_due_date"],
            so_status=b["so_status"],
            planned_qty=round(b["planned_qty"], 1),
            actual_built_qty=round(b["actual_built_qty"], 1),
            confirmed_stock_qty=round(b["confirmed_stock_qty"], 1),
            expected_supply_qty=round(b["expected_supply_qty"], 1),
            expected_buildable_qty=round(b["expected_buildable_qty"], 1),
            at_risk_qty=round(b["at_risk_qty"], 1),
            planned_value=round(b["planned_value"], 0),
            expected_value=round(b["expected_value"], 0),
            value_at_risk=round(b["value_at_risk"], 0),
            readiness_units_pct=round((b["expected_buildable_qty"] / b["planned_qty"] * 100.0) if b["planned_qty"] > 0 else 100.0, 1),
            readiness_value_pct=round((b["expected_value"] / b["planned_value"] * 100.0) if b["planned_value"] > 0 else 100.0, 1),
            is_after_due_date=b["is_after_due_date"],
            has_unpriced_fg=b["has_unpriced_fg"],
            products_count=len(b["fgs"]),
            primary_bottleneck_stage=b["worst_stage"],
            primary_bottleneck_rm=b["worst_rm"],
            full_ship_prob_pct=mc.order_full_ship_probs.get(so_id, 0.0),
        )
        for so_id, b in sorted(order_buckets.items(), key=lambda kv: -kv[1]["value_at_risk"])
    ]

    stage_breakdown = [
        StageBreakdownItem(
            stage=st,
            lines_count=b["lines_count"],
            at_risk_units=round(b["at_risk_units"], 1),
            value_at_risk=round(b["value_at_risk"], 0),
        )
        for st, b in sorted(stage_buckets.items(), key=lambda kv: -kv[1]["value_at_risk"])
    ]

    chase_actions = get_chase_actions(ds, res)
    chase_bundles = get_chase_bundles(ds, res, chase_actions)

    return MonthScoreResponse(
        as_of_date=res.as_of_date,
        month=res.month,
        horizon=res.horizon,
        include_cancelled=res.include_cancelled,
        reconcile_missing_snapshots=res.reconcile_missing_snapshots,
        model_mode=res.model_mode,
        snapshot_anchor_date=res.snapshot_anchor_date,
        planned_qty=round(res.planned_qty, 1),
        actual_built_qty=round(res.actual_built_qty, 1),
        confirmed_stock_qty=round(res.confirmed_stock_qty, 1),
        expected_supply_qty=round(res.expected_supply_qty, 1),
        expected_buildable_qty=round(res.expected_buildable_qty, 1),
        at_risk_qty=round(res.at_risk_qty, 1),
        readiness_units_pct=round(res.readiness_units_pct, 1),
        planned_value=round(res.planned_value, 0),
        expected_value=round(res.expected_value, 0),
        value_at_risk=round(res.value_at_risk, 0),
        readiness_value_pct=round(res.readiness_value_pct, 1),
        after_due_date_planned_value=round(res.after_due_date_planned_value, 0),
        cancelled_excluded_qty=round(res.cancelled_excluded_qty, 1),
        unpriced_lines_count=res.unpriced_lines_count,
        ledger_reconciled_lines_count=res.ledger_reconciled_lines_count,
        days=days,
        orders=orders,
        stage_breakdown=stage_breakdown,
        top_chase_actions=[ChaseActionSchema(**asdict(a)) for a in chase_actions[:5]],
        top_bundles=[ChaseBundleSchema(**asdict(b)) for b in chase_bundles[:3]],
        monte_carlo=MonteCarloSchema(
            n_simulations=mc.n_simulations,
            p10_readiness_units_pct=mc.p10_readiness_units_pct,
            p50_readiness_units_pct=mc.p50_readiness_units_pct,
            p90_readiness_units_pct=mc.p90_readiness_units_pct,
            p10_var_inr=mc.p10_var_inr,
            p50_var_inr=mc.p50_var_inr,
            p90_var_inr=mc.p90_var_inr,
        ),
        drift_alerts=[VendorDriftAlertSchema(**asdict(d)) for d in drifts[:8]],
        ml_metrics={
            "model_version": ml_model.metrics.model_version if ml_model else "calibrated_v2",
            "training_samples": ml_model.metrics.training_samples if ml_model else 0,
            "train_brier": ml_model.metrics.train_brier if ml_model else 0.0,
            "val_samples": ml_model.metrics.val_samples if ml_model else 0,
            "val_brier": ml_model.metrics.val_brier if ml_model else 0.0,
            "val_logloss": ml_model.metrics.val_logloss if ml_model else 0.0,
            "val_auc": ml_model.metrics.val_auc if ml_model else 0.0,
            "val_ece": ml_model.metrics.val_ece if ml_model else 0.0,
            "ensemble_weights": ml_model.metrics.ensemble_weights if ml_model else {},
            "platt_calibrated": ml_model.metrics.platt_calibrated if ml_model else False,
            "feature_importances": ml_model.metrics.feature_importances if ml_model else [],
        },
    )


@router.get("/score/lines", response_model=list[PlanLineSchema])
def get_scored_lines(
    as_of_date: str = Query("2026-12-15"),
    month: str = Query("2026-12"),
    horizon: str = Query("within_month", pattern="^(within_month|on_planned_date)$"),
    include_cancelled: bool = Query(False),
    reconcile_missing_snapshots: bool = Query(True),
    build_date: str | None = Query(None),
    so_id: str | None = Query(None),
    fg_code: str | None = Query(None),
    plan_line_id: str | None = Query(None),
    include_rm_details: bool = Query(True),
    use_ml: bool = Query(True),
    ds: FactoryDataset = Depends(get_dataset),
):
    res = get_score_result(
        ds,
        as_of_date=as_of_date,
        month=month,
        horizon=horizon,
        include_cancelled=include_cancelled,
        reconcile_missing_snapshots=reconcile_missing_snapshots,
        use_ml=use_ml,
    )
    out = []
    for l in res.lines:
        if build_date and l.build_date != build_date:
            continue
        if so_id and l.so_id != so_id:
            continue
        if fg_code and l.fg_code != fg_code:
            continue
        if plan_line_id and l.plan_line_id != plan_line_id:
            continue
        rms = (
            [RMDetailSchema(**asdict(d)) for d in l.rm_details]
            if include_rm_details
            else []
        )
        out.append(
            PlanLineSchema(
                plan_line_id=l.plan_line_id,
                plan_version=l.plan_version,
                plan_status=l.plan_status,
                build_date=l.build_date,
                month=l.month,
                so_id=l.so_id,
                so_due_date=l.so_due_date,
                so_status=l.so_status,
                customer_id=l.customer_id,
                customer_name=l.customer_name,
                fg_code=l.fg_code,
                fg_name=l.fg_name,
                bom_status=l.bom_status,
                unit_price=l.unit_price,
                effective_unit_price=l.effective_unit_price,
                is_price_estimated=l.is_price_estimated,
                is_cancelled_so=l.is_cancelled_so,
                is_orphan_fg=l.is_orphan_fg,
                is_after_due_date=l.is_after_due_date,
                planned_qty=round(l.planned_qty, 1),
                actual_built_qty=round(l.actual_built_qty, 1),
                remaining_qty=round(l.remaining_qty, 1),
                confirmed_stock_qty=round(l.confirmed_stock_qty, 1),
                expected_supply_qty=round(l.expected_supply_qty, 1),
                expected_buildable_qty=round(l.expected_buildable_qty, 1),
                at_risk_qty=round(l.at_risk_qty, 1),
                planned_value=round(l.planned_value, 0),
                expected_value=round(l.expected_value, 0),
                value_at_risk=round(l.value_at_risk, 0),
                readiness_pct=round(l.readiness_pct, 1),
                primary_bottleneck_rm=l.primary_bottleneck_rm,
                primary_bottleneck_stage=l.primary_bottleneck_stage,
                rm_details=rms,
            )
        )
    return out


@router.get("/score/po/{po_id}")
def get_po_supplier_detail(
    po_id: str,
    as_of_date: str = Query("2026-12-15"),
    target_date: str | None = Query(None),
    ds: FactoryDataset = Depends(get_dataset),
):
    po = ds.purchase_orders.get(po_id)
    if not po or po.created_at[:10] >= as_of_date:
        raise HTTPException(status_code=404, detail=f"PO {po_id} not found as of {as_of_date}")

    lt = fit_lead_time_model(ds, as_of_date)
    ml_model = fit_ml_arrival_model(ds, as_of_date, lt)
    eff_target_date = target_date or _month_end(as_of_date[:7])
    drifts = {d.vendor_id: d for d in get_vendor_drift(ds, as_of_date)}
    vendor = ds.vendors.get(po.vendor_id)
    buyer = ds.people.get(po.buyer_id)
    as_of_d = parse_date(as_of_date)
    is_app = bool(po.approved_at and po.approved_at[:10] < as_of_date)
    ref_d = parse_date(po.approved_at) if is_app and po.approved_at else parse_date(po.created_at)
    age_days = max(0, (as_of_d - ref_d).days)

    lines_out = []
    for ln in ds.po_lines_by_po.get(po_id, []):
        rm = ds.products.get(ln.rm_code)
        recs_out = []
        rec_qty = 0.0
        pass_qty = 0.0
        rej_qty = 0.0
        for rc in ds.receipts_by_pol.get(ln.po_line_id, []):
            if rc.grn_date >= as_of_date:
                continue
            rec_qty += rc.qty
            qc = ds.qc_by_receipt.get(rc.receipt_id)
            qc_known = qc if (qc and qc.checked_at[:10] < as_of_date) else None
            if qc_known:
                pass_qty += qc_known.qty_passed
                rej_qty += qc_known.qty_rejected
            recs_out.append(
                {
                    "receipt_id": rc.receipt_id,
                    "gate_date": rc.gate_date,
                    "grn_date": rc.grn_date,
                    "qty": rc.qty,
                    "qc_status": "Checked" if qc_known else "Pending IQC",
                    "checked_at": qc_known.checked_at if qc_known else None,
                    "qty_passed": qc_known.qty_passed if qc_known else 0.0,
                    "qty_rejected": qc_known.qty_rejected if qc_known else 0.0,
                }
            )
        is_closed_line = (pass_qty >= 0.99 * ln.qty) or (
            pass_qty >= 0.90 * ln.qty and all(r["qc_status"] == "Checked" for r in recs_out) and rej_qty <= 1e-6
        )
        if is_closed_line:
            ml_prob, ml_drivers = 1.0, []
        else:
            ml_prob, ml_drivers = ml_model.explain_po_line(ln.po_line_id, eff_target_date)
        lines_out.append(
            {
                "po_line_id": ln.po_line_id,
                "rm_code": ln.rm_code,
                "rm_name": rm.name if rm else ln.rm_code,
                "qty_ordered": ln.qty,
                "promised_date": ln.promised_date,
                "promised_before_approved": bool(is_app and po.approved_at and ln.promised_date < po.approved_at[:10]),
                "qty_received_as_of": rec_qty,
                "qty_passed_as_of": pass_qty,
                "qty_rejected_as_of": rej_qty,
                "open_qty": max(0.0, ln.qty - rec_qty),
                "ml_arrival_prob_pct": round(ml_prob * 100.0, 1),
                "ml_target_date": eff_target_date,
                "ml_drivers": [asdict(d) for d in ml_drivers],
                "receipts": recs_out,
            }
        )

    drift_info = drifts.get(po.vendor_id)
    return {
        "po_id": po.po_id,
        "so_id": po.so_id,
        "status": "approved" if is_app else "draft",
        "created_at": po.created_at,
        "approved_at": po.approved_at if is_app else None,
        "age_days": age_days,
        "currency": po.currency,
        "buyer_name": buyer.name if buyer else po.buyer_id,
        "vendor": {
            "vendor_id": vendor.vendor_id if vendor else po.vendor_id,
            "name": vendor.name if vendor else po.vendor_id,
            "country": vendor.country if vendor else "",
            "lane": vendor.lane if vendor else "",
            "historical_median_cycle_days": round(lt.vendor_median_days.get(po.vendor_id, 14.0), 1),
            "historical_late_pct": round(lt.vendor_late_pct.get(po.vendor_id, 80.0), 1),
            "historical_yield_pct": round(lt.vendor_yield_rate.get(po.vendor_id, lt.global_yield_rate) * 100.0, 2),
            "drift_status": drift_info.status if drift_info else "Stable",
            "drift_delta_days": drift_info.lead_time_delta_days if drift_info else 0.0,
            "drift_rej_delta_pp": drift_info.rej_delta_pp if drift_info else 0.0,
        },
        "lines": lines_out,
    }


@router.get("/chase", response_model=ChaseListResponse)
def get_chase_list(
    as_of_date: str = Query("2026-12-15"),
    month: str = Query("2026-12"),
    horizon: str = Query("within_month", pattern="^(within_month|on_planned_date)$"),
    include_cancelled: bool = Query(False),
    reconcile_missing_snapshots: bool = Query(True),
    use_ml: bool = Query(True),
    owner: str | None = Query(None),
    stage: str | None = Query(None),
    ds: FactoryDataset = Depends(get_dataset),
):
    res = get_score_result(
        ds,
        as_of_date=as_of_date,
        month=month,
        horizon=horizon,
        include_cancelled=include_cancelled,
        reconcile_missing_snapshots=reconcile_missing_snapshots,
        use_ml=use_ml,
    )
    all_actions = get_chase_actions(ds, res)
    bundles = get_chase_bundles(ds, res, all_actions)
    owners = sorted({a.owner_name for a in all_actions})
    stages = sorted({a.stage for a in all_actions})
    filtered = [
        ChaseActionSchema(**asdict(a))
        for a in all_actions
        if (not owner or a.owner_name == owner) and (not stage or a.stage == stage)
    ]
    return ChaseListResponse(
        as_of_date=as_of_date,
        month=month,
        total_actions=len(filtered),
        owners=owners,
        stages=stages,
        actions=filtered,
        bundles=[ChaseBundleSchema(**asdict(b)) for b in bundles],
    )


@router.get("/what-if/options")
def get_what_if_options(
    as_of_date: str = Query("2026-12-15"),
    month: str = Query("2026-12"),
    ds: FactoryDataset = Depends(get_dataset),
):
    """Return selectable open POs, draft POs, pending BOMs, and plan lines for the What-If workbench."""
    res = get_score_result(ds, as_of_date=as_of_date, month=month)
    open_pos: dict[str, dict] = {}
    draft_pos: dict[str, dict] = {}
    pending_boms: dict[str, str] = {}

    for l in res.lines:
        if l.bom_status == "pending":
            pending_boms[l.fg_code] = l.fg_name
        for d in l.rm_details:
            if d.primary_po_id and d.expected_cov < 0.995:
                entry = {
                    "po_id": d.primary_po_id,
                    "po_line_id": d.primary_po_line_id,
                    "so_id": l.so_id,
                    "rm_code": d.rm_code,
                    "rm_name": d.rm_name,
                    "vendor_name": d.primary_vendor_name or "",
                    "stage": d.stage,
                    "age_days": d.po_age_days,
                }
                if d.stage == "PO awaiting approval":
                    draft_pos[d.primary_po_id] = entry
                else:
                    open_pos[d.primary_po_line_id or d.primary_po_id] = entry

    defer_candidates = [
        {
            "plan_line_id": l.plan_line_id,
            "build_date": l.build_date,
            "so_id": l.so_id,
            "fg_code": l.fg_code,
            "planned_qty": l.planned_qty,
            "at_risk_qty": round(l.at_risk_qty, 1),
        }
        for l in res.lines
        if l.at_risk_qty > 0.5
    ]

    return {
        "open_po_lines": list(open_pos.values()),
        "draft_pos": list(draft_pos.values()),
        "pending_boms": [{"fg_code": k, "fg_name": v} for k, v in sorted(pending_boms.items())],
        "defer_candidates": defer_candidates,
    }


@router.post("/what-if", response_model=WhatIfResponse)
def simulate_what_if(
    req: WhatIfRequest,
    ds: FactoryDataset = Depends(get_dataset),
):
    ov = WhatIfOverrides(
        mark_po_arrived=set(req.mark_po_arrived),
        expedite_po_days=req.expedite_po_days,
        approve_po_ids=set(req.approve_po_ids),
        approve_bom_fgs=set(req.approve_bom_fgs),
        defer_plan_lines=req.defer_plan_lines,
        extra_stock={(e.so_id, e.rm_code): e.qty for e in req.extra_stock},
    )
    diff = run_what_if(
        ds,
        as_of_date=req.as_of_date,
        month=req.month,
        horizon=req.horizon,
        include_cancelled=req.include_cancelled,
        reconcile_missing_snapshots=req.reconcile_missing_snapshots,
        use_ml=req.use_ml,
        overrides=ov,
    )
    return WhatIfResponse(
        as_of_date=req.as_of_date,
        month=req.month,
        baseline=WhatIfSummaryBlock(
            planned_qty=round(diff.baseline.planned_qty, 1),
            expected_buildable_qty=round(diff.baseline.expected_buildable_qty, 1),
            at_risk_qty=round(diff.baseline.at_risk_qty, 1),
            readiness_units_pct=round(diff.baseline.readiness_units_pct, 1),
            planned_value=round(diff.baseline.planned_value, 0),
            expected_value=round(diff.baseline.expected_value, 0),
            value_at_risk=round(diff.baseline.value_at_risk, 0),
            readiness_value_pct=round(diff.baseline.readiness_value_pct, 1),
        ),
        scenario=WhatIfSummaryBlock(
            planned_qty=round(diff.scenario.planned_qty, 1),
            expected_buildable_qty=round(diff.scenario.expected_buildable_qty, 1),
            at_risk_qty=round(diff.scenario.at_risk_qty, 1),
            readiness_units_pct=round(diff.scenario.readiness_units_pct, 1),
            planned_value=round(diff.scenario.planned_value, 0),
            expected_value=round(diff.scenario.expected_value, 0),
            value_at_risk=round(diff.scenario.value_at_risk, 0),
            readiness_value_pct=round(diff.scenario.readiness_value_pct, 1),
        ),
        delta_units=diff.delta_units,
        delta_readiness_units_pct=diff.delta_readiness_units_pct,
        delta_value_inr=diff.delta_value_inr,
        delta_readiness_value_pct=diff.delta_readiness_value_pct,
        delta_var_inr=diff.delta_var_inr,
        deferral_warnings=diff.deferral_warnings,
        newly_exposed_bottlenecks=diff.newly_exposed_bottlenecks,
        daily_deltas=diff.daily_deltas,
        order_deltas=diff.order_deltas,
    )
