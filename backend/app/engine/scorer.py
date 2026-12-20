from __future__ import annotations

import calendar
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import timedelta

from app.engine.dataset import FactoryDataset, parse_date
from app.engine.lead_time import LeadTimeModel, fit_lead_time_model
from app.engine.ml_lead_time import MLPOArrivalModel, fit_ml_arrival_model
from app.engine.point_in_time import PointInTimeState, build_as_of_state


@dataclass
class WhatIfOverrides:
    """Non-destructive scenario mutations evaluated by the unified scorer."""

    mark_po_arrived: set[str] = field(default_factory=set)        # po_id or po_line_id
    expedite_po_days: dict[str, int] = field(default_factory=dict) # po_id -> days faster
    approve_po_ids: set[str] = field(default_factory=set)          # draft po_id -> approved at as_of_date
    approve_bom_fgs: set[str] = field(default_factory=set)         # pending fg_code -> approved
    defer_plan_lines: dict[str, str] = field(default_factory=dict) # plan_line_id -> new build_date
    extra_stock: dict[tuple[str, str], float] = field(default_factory=dict) # (so_id, rm_code) -> qty


@dataclass
class RMAllocationDetail:
    rm_code: str
    rm_name: str
    category: str
    qty_per_fg: float
    qty_needed: float
    stock_used: float
    stock_provenance: str  # 'snapshot' | 'ledger_reconciled' | 'unlogged_grn' | 'free_stock' | 'none'
    iqc_expected: float
    po_expected: float
    po_capacity_nominal: float
    unraised_expected: float
    expected_cov: float
    shortfall_to_stock: float
    expected_gap: float
    stage: str
    owner_name: str
    owner_role: str
    primary_po_id: str | None
    primary_po_line_id: str | None
    primary_vendor_id: str | None
    primary_vendor_name: str | None
    primary_vendor_lane: str | None
    po_age_days: int | None
    promised_date: str | None
    expected_eta: str | None
    p_ready: float
    is_bottleneck: bool


@dataclass
class ScoredPlanLine:
    plan_line_id: str
    plan_version: str
    plan_status: str
    build_date: str
    month: str
    so_id: str
    so_due_date: str
    so_status: str
    customer_id: str
    customer_name: str
    fg_code: str
    fg_name: str
    bom_status: str
    unit_price: float | None
    effective_unit_price: float
    is_price_estimated: bool
    is_cancelled_so: bool
    is_orphan_fg: bool
    is_after_due_date: bool
    planned_qty: float
    actual_built_qty: float
    remaining_qty: float
    confirmed_stock_qty: float      # deterministic kit ready in stores (excl. actual_built)
    expected_supply_qty: float      # probabilistic lift from IQC + POs
    expected_buildable_qty: float   # actual_built + confirmed_stock + expected_supply
    at_risk_qty: float              # planned_qty - expected_buildable_qty
    planned_value: float
    expected_value: float
    value_at_risk: float
    readiness_pct: float
    primary_bottleneck_rm: str | None
    primary_bottleneck_stage: str
    rm_details: list[RMAllocationDetail]


@dataclass
class ScoringResult:
    as_of_date: str
    month: str
    horizon: str
    include_cancelled: bool
    reconcile_missing_snapshots: bool
    model_mode: str
    snapshot_anchor_date: str | None
    planned_qty: float
    actual_built_qty: float
    confirmed_stock_qty: float
    expected_supply_qty: float
    expected_buildable_qty: float
    at_risk_qty: float
    readiness_units_pct: float
    planned_value: float
    expected_value: float
    value_at_risk: float
    readiness_value_pct: float
    after_due_date_planned_value: float
    cancelled_excluded_qty: float
    unpriced_lines_count: int
    ledger_reconciled_lines_count: int
    lines: list[ScoredPlanLine]
    lead_time_model: LeadTimeModel
    pit_state: PointInTimeState


def _month_end(month_str: str) -> str:
    y, m = int(month_str[:4]), int(month_str[5:7])
    last_day = calendar.monthrange(y, m)[1]
    return f"{y:04d}-{m:02d}-{last_day:02d}"


def _open_po_supply_records(
    state: PointInTimeState,
    ds: FactoryDataset,
    lt: LeadTimeModel,
    overrides: WhatIfOverrides | None,
) -> tuple[dict[tuple[str, str], float], dict[tuple[str, str], list[dict]]]:
    """Build mutable IQC and Open-PO pools after applying any What-If overrides."""
    iqc_pool: dict[tuple[str, str], list[dict]] = defaultdict(list)
    po_pool: dict[tuple[str, str], list[dict]] = defaultdict(list)
    extra_stock: dict[tuple[str, str], float] = defaultdict(float)

    if overrides and overrides.extra_stock:
        for k, q in overrides.extra_stock.items():
            extra_stock[k] += q

    as_of_d = parse_date(state.as_of_date)

    # Pending IQC items
    for key, rec_tuples in state.iqc_pending_receipts.items():
        for rc, po, ln in rec_tuples:
            if overrides and (po.po_id in overrides.mark_po_arrived or ln.po_line_id in overrides.mark_po_arrived):
                extra_stock[key] += rc.qty
                continue
            v_yield = lt.vendor_yield_rate.get(po.vendor_id, lt.global_yield_rate)
            iqc_pool[key].append(
                {
                    "po_id": po.po_id,
                    "po_line_id": ln.po_line_id,
                    "vendor_id": po.vendor_id,
                    "grn_date": rc.grn_date,
                    "qty_rem": rc.qty,
                    "yield": v_yield,
                    "eta": (parse_date(rc.grn_date) + timedelta(days=lt.iqc_median_days)).isoformat(),
                }
            )

    # Open unreceived PO lines
    for key, pol_states in state.open_po_lines_by_key.items():
        for st in pol_states:
            if st.open_unreceived_qty <= 0:
                continue
            po = st.po
            ln = st.line
            if overrides and (po.po_id in overrides.mark_po_arrived or ln.po_line_id in overrides.mark_po_arrived):
                extra_stock[key] += st.open_unreceived_qty
                continue

            is_app = st.is_approved or (overrides is not None and po.po_id in overrides.approve_po_ids)
            app_date = st.approved_date
            if not st.is_approved and overrides and po.po_id in overrides.approve_po_ids:
                app_date = state.as_of_date

            exp_days = overrides.expedite_po_days.get(po.po_id, 0) if overrides else 0
            v_yield = lt.vendor_yield_rate.get(po.vendor_id, lt.global_yield_rate)
            age_days = (as_of_d - parse_date(app_date)).days if (is_app and app_date) else (as_of_d - parse_date(po.created_at)).days

            po_pool[key].append(
                {
                    "po_id": po.po_id,
                    "po_line_id": ln.po_line_id,
                    "vendor_id": po.vendor_id,
                    "is_approved": is_app,
                    "created_date": po.created_at[:10],
                    "approved_date": app_date,
                    "promised_date": ln.promised_date,
                    "age_days": max(0, age_days),
                    "expedite_days": exp_days,
                    "qty_rem": st.open_unreceived_qty,
                    "yield": v_yield,
                }
            )

    # Sort POs so approved, older/closer-to-arrival lines are allocated first
    for key in po_pool:
        po_pool[key].sort(key=lambda x: (0 if x["is_approved"] else 1, x["promised_date"], x["po_id"]))

    return dict(extra_stock), {
        "iqc": iqc_pool,
        "po": po_pool,
    }


def score_month(
    ds: FactoryDataset,
    *,
    as_of_date: str,
    month: str,
    horizon: str = "within_month",  # 'within_month' | 'on_planned_date'
    include_cancelled: bool = False,
    reconcile_missing_snapshots: bool = True,
    naive_mode: bool = False,
    use_ml: bool = True,
    gamma: float | None = None,
    overrides: WhatIfOverrides | None = None,
    precomputed_state: PointInTimeState | None = None,
    precomputed_lt: LeadTimeModel | None = None,
    precomputed_ml: MLPOArrivalModel | None = None,
) -> ScoringResult:
    """Run point-in-time Plan Readiness scoring for `month` as of `as_of_date`."""
    state = precomputed_state or build_as_of_state(
        ds, as_of_date, reconcile_missing_snapshots=reconcile_missing_snapshots
    )
    lt = precomputed_lt or fit_lead_time_model(ds, as_of_date)
    ml_model = (
        precomputed_ml
        if precomputed_ml is not None
        else (fit_ml_arrival_model(ds, as_of_date, lt) if (use_ml and not naive_mode) else None)
    )

    extra_stock, supply_pools = _open_po_supply_records(state, ds, lt, overrides)
    iqc_pool: dict[tuple[str, str], list[dict]] = supply_pools["iqc"]
    po_pool: dict[tuple[str, str], list[dict]] = supply_pools["po"]

    stock_pool: dict[tuple[str, str], float] = dict(state.so_stock)
    for k, q in extra_stock.items():
        stock_pool[k] = stock_pool.get(k, 0.0) + q
    free_pool: dict[str, float] = dict(state.free_stock)

    # Apply any What-If build-date deferrals before filtering and chronological sorting
    effective_lines: list[tuple[str, object]] = []
    cancelled_excluded_qty = 0.0
    start_month = min(month, as_of_date[:7])

    for pl in ds.plan_lines:
        eff_date = overrides.defer_plan_lines.get(pl.plan_line_id, pl.build_date) if overrides else pl.build_date
        eff_month = eff_date[:7]
        if eff_month < start_month or eff_month > month:
            continue
        so = ds.sales_orders.get(pl.so_id)
        is_cancelled = bool(so and so.status == "cancelled")
        if is_cancelled and not include_cancelled:
            if eff_month == month:
                cancelled_excluded_qty += pl.planned_qty
            continue
        effective_lines.append((eff_date, pl))

    # Sort chronologically by (effective_build_date, so_due_date, so_id, fg_code)
    effective_lines.sort(
        key=lambda item: (
            item[0],
            ds.sales_orders[item[1].so_id].due_date if item[1].so_id in ds.sales_orders else "9999-12-31",
            item[1].so_id,
            item[1].fg_code,
        )
    )

    # Batch-prefetch ML probabilities for all open PO lines & target cutoffs in one vectorized pass
    if ml_model is not None and ml_model.metrics.available:
        prefetch_pairs: list[tuple[str, str]] = []
        cutoffs_seen: set[str] = set()
        for eff_d, _pl in effective_lines:
            c_str = eff_d if horizon == "on_planned_date" else _month_end(eff_d[:7])
            cutoffs_seen.add(c_str)
        for pol_items in po_pool.values():
            for item in pol_items:
                exp_d = item["expedite_days"]
                lid = item["po_line_id"]
                for c_str in cutoffs_seen:
                    if exp_d > 0:
                        t_str = (parse_date(c_str) + timedelta(days=exp_d)).isoformat()
                        prefetch_pairs.append((lid, t_str))
                    else:
                        prefetch_pairs.append((lid, c_str))
        ml_model.prefetch_po_line_probs(prefetch_pairs)

    eff_gamma_base = (
        (0.35 if (ml_model is not None and ml_model.metrics.available) else 0.22)
        if gamma is None
        else gamma
    )

    # Track remaining pre-as_of_date built quantities per (so_id, fg_code, month)
    rem_built_by_key: dict[tuple[str, str, str], float] = dict(state.actual_built_in_month_pre_t)

    # Role defaults for chase ownership
    people_by_role = {(p.department, p.role): p for p in ds.people.values()}
    npd_head = people_by_role.get(("NPD", "NPD head"))
    purchase_head = people_by_role.get(("Procurement", "Purchase head"))
    iqc_inspector = people_by_role.get(("Quality", "IQC inspector"))
    planning_head = people_by_role.get(("Planning", "Planning head"))

    as_of_d = parse_date(as_of_date)
    scored_target_lines: list[ScoredPlanLine] = []
    unpriced_lines_count = 0
    ledger_reconciled_lines_count = 0

    for eff_date, pl in effective_lines:
        eff_month = eff_date[:7]
        so = ds.sales_orders[pl.so_id]
        cust = ds.customers[so.customer_id]
        fg_prod = ds.products.get(pl.fg_code)
        fg_name = fg_prod.name if fg_prod else pl.fg_code

        sol = ds.so_lines_by_key.get((pl.so_id, pl.fg_code))
        is_orphan_fg = sol is None
        unit_price = sol.unit_price if sol else None
        est_price = unit_price if unit_price is not None else ds.fg_median_price.get(pl.fg_code, 0.0)
        is_price_est = unit_price is None

        # Allocate actual builds realized before as_of_date in that month
        built_key = (pl.so_id, pl.fg_code, eff_month)
        avail_built = rem_built_by_key.get(built_key, 0.0)
        actual_built_qty = min(pl.planned_qty, avail_built)
        rem_built_by_key[built_key] = max(0.0, avail_built - actual_built_qty)

        rem_qty = max(0.0, pl.planned_qty - actual_built_qty)
        bom_lines = ds.bom_by_fg.get(pl.fg_code, [])
        bom_approved = bool(bom_lines) and (
            all(b.bom_status == "approved" for b in bom_lines)
            or (overrides is not None and pl.fg_code in overrides.approve_bom_fgs)
        )

        # Target delivery cutoff date for unbuilt remainder
        if horizon == "on_planned_date":
            target_cutoff = eff_date
        else:
            target_cutoff = _month_end(eff_month)
        cutoff_d = parse_date(target_cutoff)
        days_left = (cutoff_d - as_of_d).days

        rm_details: list[RMAllocationDetail] = []
        used_ledger_recon = False

        if rem_qty <= 0:
            # Already 100% built before as_of_date
            confirmed_stock_qty = 0.0
            expected_supply_qty = 0.0
            expected_buildable_qty = actual_built_qty
            primary_rm = None
            primary_stage = "Built (actual)"
        elif not bom_approved:
            confirmed_stock_qty = 0.0
            expected_supply_qty = 0.0
            expected_buildable_qty = actual_built_qty
            owner_npd = npd_head.name if npd_head else "Tarun Joshi"
            for b in bom_lines:
                rm_p = ds.products.get(b.rm_code)
                needed = rem_qty * b.qty_per_fg
                rm_details.append(
                    RMAllocationDetail(
                        rm_code=b.rm_code,
                        rm_name=rm_p.name if rm_p else b.rm_code,
                        category=rm_p.category if rm_p else "",
                        qty_per_fg=b.qty_per_fg,
                        qty_needed=needed,
                        stock_used=0.0,
                        stock_provenance="none",
                        iqc_expected=0.0,
                        po_expected=0.0,
                        po_capacity_nominal=0.0,
                        unraised_expected=0.0,
                        expected_cov=0.0,
                        shortfall_to_stock=needed,
                        expected_gap=needed,
                        stage="BOM not approved",
                        owner_name=owner_npd,
                        owner_role="NPD head",
                        primary_po_id=None,
                        primary_po_line_id=None,
                        primary_vendor_id=None,
                        primary_vendor_name=None,
                        primary_vendor_lane=None,
                        po_age_days=None,
                        promised_date=None,
                        expected_eta=None,
                        p_ready=0.0,
                        is_bottleneck=True,
                    )
                )
            primary_rm = rm_details[0].rm_code if rm_details else None
            primary_stage = "BOM not approved"
        else:
            # Allocate each BOM RM against stock -> IQC -> Open POs -> Unraised feasibility
            stock_covs: list[float] = []
            expected_covs: list[float] = []
            expected_rm_qtys: list[float] = []

            for b in bom_lines:
                rm_code = b.rm_code
                rm_p = ds.products.get(rm_code)
                needed = rem_qty * b.qty_per_fg
                key = (pl.so_id, rm_code)

                # 1. Reconciled Stock or Kanban Free Stock
                if rm_code in ds.free_stock_rms:
                    # Bulk C-class consumables (20k-60k continuous VMI/Kanban stock, zero POs)
                    avail_s = free_pool.get(rm_code, 0.0)
                    take_s = needed if avail_s > 0 else 0.0
                    prov = "free_stock" if take_s > 0 else "none"
                else:
                    avail_s = stock_pool.get(key, 0.0)
                    take_s = min(needed, avail_s)
                    stock_pool[key] = avail_s - take_s
                    if take_s > 0:
                        prov = state.stock_provenance.get(key, "snapshot")
                        if prov == "ledger_reconciled":
                            used_ledger_recon = True
                    else:
                        prov = "none"

                rem_need = needed - take_s
                iqc_exp = 0.0
                po_exp = 0.0
                po_cap_nom = 0.0
                unraised_exp = 0.0

                primary_po_id: str | None = None
                primary_po_line_id: str | None = None
                primary_vid: str | None = None
                primary_vname: str | None = None
                primary_vlane: str | None = None
                po_age: int | None = None
                promised_dt: str | None = None
                eta_dt: str | None = None
                p_ready_disp = 1.0 if take_s >= needed else 0.0

                # 2. Pending IQC receipts
                if rem_need > 1e-6 and iqc_pool.get(key):
                    for item in iqc_pool[key]:
                        if item["qty_rem"] <= 1e-6 or rem_need <= 1e-6:
                            continue
                        usable_cap = item["qty_rem"] * item["yield"]
                        take_iqc = min(rem_need, usable_cap)
                        item["qty_rem"] = max(0.0, item["qty_rem"] - take_iqc / item["yield"])
                        rem_need -= take_iqc
                        p_iqc = 0.96 if days_left >= 2 else (0.55 if days_left == 1 else 0.0)
                        iqc_exp += take_iqc * p_iqc
                        if primary_po_id is None:
                            primary_po_id = item["po_id"]
                            primary_po_line_id = item["po_line_id"]
                            primary_vid = item["vendor_id"]
                            v_obj = ds.vendors.get(primary_vid)
                            primary_vname = v_obj.name if v_obj else primary_vid
                            primary_vlane = v_obj.lane if v_obj else None
                            eta_dt = item["eta"]
                            p_ready_disp = p_iqc

                # 3. Open PO lines (approved + draft)
                has_unapproved_po = False
                has_approved_po = False
                if rem_need > 1e-6 and po_pool.get(key):
                    for item in po_pool[key]:
                        if item["qty_rem"] <= 1e-6 or rem_need <= 1e-6:
                            continue
                        usable_cap = item["qty_rem"] * item["yield"]
                        take_po = min(rem_need, usable_cap)
                        item["qty_rem"] = max(0.0, item["qty_rem"] - take_po / item["yield"])
                        rem_need -= take_po
                        po_cap_nom += take_po

                        # Adjust target date by any What-If expedite days
                        eff_target_d = cutoff_d + timedelta(days=item["expedite_days"])
                        force_app = bool(overrides and item["po_id"] in overrides.approve_po_ids)
                        if ml_model is not None and ml_model.metrics.available:
                            p_po, est_eta = ml_model.estimate_po_line_prob_override(
                                item["po_line_id"],
                                eff_target_d.isoformat(),
                                force_approved=force_app,
                            )
                        else:
                            p_po, est_eta = lt.estimate_open_po_prob(
                                vendor_id=item["vendor_id"],
                                is_approved=item["is_approved"],
                                created_date=item["created_date"],
                                approved_date=item["approved_date"],
                                target_date=eff_target_d.isoformat(),
                                promised_date=item["promised_date"],
                                naive_mode=naive_mode,
                            )
                        po_exp += take_po * p_po
                        if item["is_approved"]:
                            has_approved_po = True
                        else:
                            has_unapproved_po = True

                        if primary_po_id is None:
                            primary_po_id = item["po_id"]
                            primary_po_line_id = item["po_line_id"]
                            primary_vid = item["vendor_id"]
                            v_obj = ds.vendors.get(primary_vid)
                            primary_vname = v_obj.name if v_obj else primary_vid
                            primary_vlane = v_obj.lane if v_obj else None
                            po_age = item["age_days"]
                            promised_dt = item["promised_date"]
                            eta_dt = est_eta
                            p_ready_disp = p_po

                # 4. Remainder with NO PO raised yet
                if rem_need > 1e-6:
                    p_un = 0.0 if naive_mode else lt.estimate_unraised_po_prob(days_left)
                    unraised_exp = rem_need * p_un
                    if primary_po_id is None:
                        p_ready_disp = p_un

                exp_total = min(needed, take_s + iqc_exp + po_exp + unraised_exp)
                stock_cov = take_s / needed
                exp_cov = exp_total / needed
                stock_covs.append(stock_cov)
                expected_covs.append(exp_cov)
                expected_rm_qtys.append(exp_total)

                # Determine stage and owner for this RM
                if take_s >= needed - 1e-6:
                    stage = "Ready in stores"
                    owner_name = "Stores"
                    owner_role = "Stores"
                elif iqc_exp > 0 and po_cap_nom == 0 and rem_need <= 1e-6:
                    stage = "In quality check"
                    owner_name = iqc_inspector.name if iqc_inspector else "Anjali Verma"
                    owner_role = "IQC inspector"
                elif rem_need > 1e-6 and not has_approved_po and not has_unapproved_po:
                    if take_s > 0 or iqc_exp > 0:
                        stage = "Short / PO balance needed"
                    else:
                        stage = "PO not raised"
                    owner_name = purchase_head.name if purchase_head else "Manish Gupta"
                    owner_role = "Purchase head"
                elif has_unapproved_po and not has_approved_po:
                    stage = "PO awaiting approval"
                    owner_name = purchase_head.name if purchase_head else "Manish Gupta"
                    owner_role = "Purchase head"
                elif take_s > 0 or iqc_exp > 0:
                    stage = "Partly received / open PO"
                    po_obj = ds.purchase_orders.get(primary_po_id) if primary_po_id else None
                    buyer = ds.people.get(po_obj.buyer_id) if po_obj else None
                    owner_name = buyer.name if buyer else (purchase_head.name if purchase_head else "Manish Gupta")
                    owner_role = buyer.role if buyer else "Buyer"
                else:
                    stage = "PO raised (with supplier)"
                    po_obj = ds.purchase_orders.get(primary_po_id) if primary_po_id else None
                    buyer = ds.people.get(po_obj.buyer_id) if po_obj else None
                    owner_name = buyer.name if buyer else (purchase_head.name if purchase_head else "Manish Gupta")
                    owner_role = buyer.role if buyer else "Buyer"

                rm_details.append(
                    RMAllocationDetail(
                        rm_code=rm_code,
                        rm_name=rm_p.name if rm_p else rm_code,
                        category=rm_p.category if rm_p else "",
                        qty_per_fg=b.qty_per_fg,
                        qty_needed=needed,
                        stock_used=take_s,
                        stock_provenance=prov,
                        iqc_expected=iqc_exp,
                        po_expected=po_exp,
                        po_capacity_nominal=po_cap_nom,
                        unraised_expected=unraised_exp,
                        expected_cov=exp_cov,
                        shortfall_to_stock=max(0.0, needed - take_s),
                        expected_gap=max(0.0, needed - exp_total),
                        stage=stage,
                        owner_name=owner_name,
                        owner_role=owner_role,
                        primary_po_id=primary_po_id,
                        primary_po_line_id=primary_po_line_id,
                        primary_vendor_id=primary_vid,
                        primary_vendor_name=primary_vname,
                        primary_vendor_lane=primary_vlane,
                        po_age_days=po_age,
                        promised_date=promised_dt,
                        expected_eta=eta_dt,
                        p_ready=p_ready_disp,
                        is_bottleneck=False,
                    )
                )

            # Compute stock kit floor + joint supply lift across remaining units
            min_stock_cov = min(stock_covs) if stock_covs else 1.0
            confirmed_stock_qty = rem_qty * min_stock_cov
            unstocked_qty = max(0.0, rem_qty - confirmed_stock_qty)

            if unstocked_qty <= 1e-6:
                expected_supply_qty = 0.0
                primary_rm = None
                primary_stage = "Ready in stores"
            else:
                marginal_covs: list[float] = []
                for idx, b in enumerate(bom_lines):
                    kit_rm_used = confirmed_stock_qty * b.qty_per_fg
                    rem_exp_rm = max(0.0, expected_rm_qtys[idx] - kit_rm_used)
                    denom = unstocked_qty * b.qty_per_fg
                    m_r = min(1.0, rem_exp_rm / denom) if denom > 0 else 1.0
                    marginal_covs.append(m_r)

                min_idx = min(range(len(marginal_covs)), key=lambda i: marginal_covs[i])
                min_m = marginal_covs[min_idx]
                eff_gamma = 0.0 if naive_mode else eff_gamma_base
                if eff_gamma > 0 and min_m > 0:
                    coupling = 1.0
                    for i, m_r in enumerate(marginal_covs):
                        if i != min_idx and m_r < 0.999:
                            coupling *= max(m_r, 0.05) ** eff_gamma
                    joint_m = min_m * coupling
                else:
                    joint_m = min_m

                expected_supply_qty = unstocked_qty * joint_m
                # Mark bottleneck RMs
                for d_obj, m_r in zip(rm_details, marginal_covs):
                    if m_r <= min_m + 0.08 and d_obj.expected_cov < 0.999:
                        d_obj.is_bottleneck = True
                primary_rm = rm_details[min_idx].rm_code
                primary_stage = rm_details[min_idx].stage

            expected_buildable_qty = min(pl.planned_qty, actual_built_qty + confirmed_stock_qty + expected_supply_qty)

        # Only record lines belonging to the requested target `month`
        if eff_month != month:
            continue

        if is_price_est:
            unpriced_lines_count += 1
        if used_ledger_recon:
            ledger_reconciled_lines_count += 1

        at_risk_qty = max(0.0, pl.planned_qty - expected_buildable_qty)
        p_val = pl.planned_qty * (unit_price if unit_price is not None else 0.0)
        e_val = expected_buildable_qty * (unit_price if unit_price is not None else 0.0)
        r_val = max(0.0, p_val - e_val)
        is_after_due = eff_date > so.due_date

        scored_target_lines.append(
            ScoredPlanLine(
                plan_line_id=pl.plan_line_id,
                plan_version=pl.plan_version,
                plan_status=pl.plan_status,
                build_date=eff_date,
                month=eff_month,
                so_id=pl.so_id,
                so_due_date=so.due_date,
                so_status=so.status,
                customer_id=so.customer_id,
                customer_name=cust.name,
                fg_code=pl.fg_code,
                fg_name=fg_name,
                bom_status="approved" if bom_approved else "pending",
                unit_price=unit_price,
                effective_unit_price=est_price,
                is_price_estimated=is_price_est,
                is_cancelled_so=(so.status == "cancelled"),
                is_orphan_fg=is_orphan_fg,
                is_after_due_date=is_after_due,
                planned_qty=pl.planned_qty,
                actual_built_qty=actual_built_qty,
                remaining_qty=rem_qty,
                confirmed_stock_qty=confirmed_stock_qty,
                expected_supply_qty=expected_supply_qty,
                expected_buildable_qty=expected_buildable_qty,
                at_risk_qty=at_risk_qty,
                planned_value=p_val,
                expected_value=e_val,
                value_at_risk=r_val,
                readiness_pct=(expected_buildable_qty / pl.planned_qty * 100.0) if pl.planned_qty > 0 else 100.0,
                primary_bottleneck_rm=primary_rm,
                primary_bottleneck_stage=primary_stage,
                rm_details=sorted(rm_details, key=lambda d: (d.expected_cov, -d.shortfall_to_stock)),
            )
        )

    tot_planned = sum(l.planned_qty for l in scored_target_lines)
    tot_actual = sum(l.actual_built_qty for l in scored_target_lines)
    tot_stock = sum(l.confirmed_stock_qty for l in scored_target_lines)
    tot_supply = sum(l.expected_supply_qty for l in scored_target_lines)
    tot_exp = sum(l.expected_buildable_qty for l in scored_target_lines)
    tot_risk = sum(l.at_risk_qty for l in scored_target_lines)

    tot_pval = sum(l.planned_value for l in scored_target_lines)
    tot_eval = sum(l.expected_value for l in scored_target_lines)
    tot_rval = sum(l.value_at_risk for l in scored_target_lines)
    after_due_val = sum(l.planned_value for l in scored_target_lines if l.is_after_due_date)

    return ScoringResult(
        as_of_date=as_of_date,
        month=month,
        horizon=horizon,
        include_cancelled=include_cancelled,
        reconcile_missing_snapshots=reconcile_missing_snapshots,
        model_mode=(
            "naive_v1"
            if naive_mode
            else ("ml_v4" if (ml_model is not None and ml_model.metrics.available) else "calibrated_v2")
        ),
        snapshot_anchor_date=state.snapshot_anchor_date,
        planned_qty=tot_planned,
        actual_built_qty=tot_actual,
        confirmed_stock_qty=tot_stock,
        expected_supply_qty=tot_supply,
        expected_buildable_qty=tot_exp,
        at_risk_qty=tot_risk,
        readiness_units_pct=(tot_exp / tot_planned * 100.0) if tot_planned > 0 else 100.0,
        planned_value=tot_pval,
        expected_value=tot_eval,
        value_at_risk=tot_rval,
        readiness_value_pct=(tot_eval / tot_pval * 100.0) if tot_pval > 0 else 100.0,
        after_due_date_planned_value=after_due_val,
        cancelled_excluded_qty=cancelled_excluded_qty,
        unpriced_lines_count=unpriced_lines_count,
        ledger_reconciled_lines_count=ledger_reconciled_lines_count,
        lines=scored_target_lines,
        lead_time_model=lt,
        pit_state=state,
    )
