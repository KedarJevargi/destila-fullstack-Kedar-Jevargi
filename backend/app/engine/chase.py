from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from app.engine.dataset import FactoryDataset
from app.engine.ml_lead_time import fit_ml_arrival_model
from app.engine.scorer import ScoringResult, WhatIfOverrides, score_month


@dataclass
class ChaseAction:
    action_id: str
    action_type: str  # approve_bom | clear_iqc | approve_po | expedite_po | raise_po | hygiene_cancel | hygiene_orphan_fg
    title: str
    detail: str
    owner_name: str
    owner_role: str
    stage: str
    severity: str  # Critical | High | Watch
    so_id: str
    customer_name: str
    fg_code: str
    fg_name: str
    rm_code: str | None
    rm_name: str | None
    po_id: str | None
    vendor_id: str | None
    vendor_name: str | None
    earliest_build_date: str
    affected_lines_count: int
    shortfall_rm_qty: float
    exposed_units: float
    exposed_value_inr: float
    standalone_unlock_units: float
    standalone_unlock_value_inr: float
    co_blockers_count: int
    what_if_preset: dict


@dataclass
class ChaseBundle:
    bundle_id: str
    title: str
    so_id: str
    customer_name: str
    fg_code: str
    fg_name: str
    action_ids: list[str]
    action_titles: list[str]
    owners: list[str]
    bundle_unlock_units: float
    bundle_unlock_value_inr: float
    what_if_preset: dict


def build_chase_list(
    ds: FactoryDataset,
    res: ScoringResult,
    *,
    compute_exact_unlock_top_n: int = 25,
) -> list[ChaseAction]:
    """Generate a ranked, deduplicated Chase List from a ScoringResult."""
    # Group blockers by actionable target key so multi-day lines collapse cleanly
    grouped: dict[tuple[str, str], dict] = {}
    people_by_role = {(p.department, p.role): p for p in ds.people.values()}
    planner = people_by_role.get(("Planning", "Planner"))
    planning_head = people_by_role.get(("Planning", "Planning head"))
    purchase_head = people_by_role.get(("Procurement", "Purchase head"))

    # Track co-blockers per (so_id, fg_code)
    blockers_per_fg: dict[tuple[str, str], set[str]] = defaultdict(set)
    for line in res.lines:
        for d in line.rm_details:
            if d.expected_cov < 0.999:
                blockers_per_fg[(line.so_id, line.fg_code)].add(d.rm_code)

    for line in res.lines:
        if line.is_orphan_fg:
            key = ("hygiene_orphan_fg", f"{line.so_id}:{line.fg_code}")
            if key not in grouped:
                grouped[key] = {
                    "action_type": "hygiene_orphan_fg",
                    "target_id": line.fg_code,
                    "title": f"Verify orphan FG {line.fg_code} on {line.so_id}",
                    "detail": f"Scheduled on plan ({line.planned_qty:.0f} pcs) but missing from sales_order_lines (no unit price).",
                    "owner_name": planning_head.name if planning_head else "Sameer Khanna",
                    "owner_role": "Planning head",
                    "stage": "Plan / SO mismatch",
                    "severity": "High",
                    "so_id": line.so_id,
                    "customer_name": line.customer_name,
                    "fg_code": line.fg_code,
                    "fg_name": line.fg_name,
                    "rm_code": None,
                    "rm_name": None,
                    "po_id": None,
                    "vendor_id": None,
                    "vendor_name": None,
                    "earliest_build_date": line.build_date,
                    "affected_lines": set(),
                    "shortfall_rm": 0.0,
                    "exposed_units": 0.0,
                    "exposed_value": 0.0,
                    "preset": {},
                }
            g = grouped[key]
            g["affected_lines"].add(line.plan_line_id)
            g["exposed_units"] += line.at_risk_qty
            g["earliest_build_date"] = min(g["earliest_build_date"], line.build_date)
            continue

        if line.is_cancelled_so:
            key = ("hygiene_cancel", line.so_id)
            if key not in grouped:
                grouped[key] = {
                    "action_type": "hygiene_cancel",
                    "target_id": line.so_id,
                    "title": f"Remove cancelled order {line.so_id} from plan",
                    "detail": f"{line.so_id} is cancelled in sales_orders but still consumes capacity on {line.month} plan.",
                    "owner_name": planner.name if planner else "Divya Rao",
                    "owner_role": "Planner",
                    "stage": "Cancelled SO on plan",
                    "severity": "High",
                    "so_id": line.so_id,
                    "customer_name": line.customer_name,
                    "fg_code": line.fg_code,
                    "fg_name": line.fg_name,
                    "rm_code": None,
                    "rm_name": None,
                    "po_id": None,
                    "vendor_id": None,
                    "vendor_name": None,
                    "earliest_build_date": line.build_date,
                    "affected_lines": set(),
                    "shortfall_rm": 0.0,
                    "exposed_units": 0.0,
                    "exposed_value": 0.0,
                    "preset": {},
                }
            g = grouped[key]
            g["affected_lines"].add(line.plan_line_id)
            g["exposed_units"] += line.planned_qty
            g["exposed_value"] += line.planned_value
            continue

        if line.at_risk_qty <= 1e-3:
            continue

        if line.bom_status == "pending":
            key = ("approve_bom", line.fg_code)
            if key not in grouped:
                d0 = line.rm_details[0] if line.rm_details else None
                grouped[key] = {
                    "action_type": "approve_bom",
                    "target_id": line.fg_code,
                    "title": f"Approve BOM for {line.fg_code} ({line.fg_name})",
                    "detail": f"BOM pending with NPD; blocks procurement for {len(line.rm_details)} parts.",
                    "owner_name": d0.owner_name if d0 else "Tarun Joshi",
                    "owner_role": "NPD head",
                    "stage": "BOM not approved",
                    "severity": "Critical",
                    "so_id": line.so_id,
                    "customer_name": line.customer_name,
                    "fg_code": line.fg_code,
                    "fg_name": line.fg_name,
                    "rm_code": None,
                    "rm_name": None,
                    "po_id": None,
                    "vendor_id": None,
                    "vendor_name": None,
                    "earliest_build_date": line.build_date,
                    "affected_lines": set(),
                    "shortfall_rm": 0.0,
                    "exposed_units": 0.0,
                    "exposed_value": 0.0,
                    "preset": {"approve_bom_fgs": [line.fg_code]},
                }
            g = grouped[key]
            g["affected_lines"].add(line.plan_line_id)
            g["exposed_units"] += line.at_risk_qty
            g["exposed_value"] += line.value_at_risk
            g["earliest_build_date"] = min(g["earliest_build_date"], line.build_date)
            continue

        for d in line.rm_details:
            if d.expected_cov >= 0.995:
                continue
            if d.stage == "In quality check" and d.primary_po_id:
                atype = "clear_iqc"
                target_id = f"{d.primary_po_line_id or d.primary_po_id}:{d.rm_code}:{line.so_id}"
                title = f"Clear IQC on {d.primary_po_id} ({d.rm_name})"
                detail = f"Receipt at stores awaiting QC inspection for {line.so_id} / {line.fg_code}."
                preset = {"mark_po_arrived": [d.primary_po_line_id or d.primary_po_id]}
            elif d.stage == "PO awaiting approval" and d.primary_po_id:
                atype = "approve_po"
                target_id = d.primary_po_id
                title = f"Approve {d.primary_po_id} ({d.primary_vendor_name or 'Vendor'})"
                detail = f"Draft PO waiting {d.po_age_days or 0}d for approval; blocks {d.rm_code}."
                preset = {"approve_po_ids": [d.primary_po_id]}
            elif d.primary_po_id:
                atype = "expedite_po"
                target_id = f"{d.primary_po_line_id or d.primary_po_id}:{d.rm_code}:{line.so_id}"
                title = f"Chase {d.primary_vendor_name or d.primary_po_id} on {d.primary_po_id} ({d.rm_code})"
                detail = (
                    f"PO age {d.po_age_days or 0}d (promised {d.promised_date or '—'}, est. ETA {d.expected_eta or '—'}); "
                    f"expected coverage {d.expected_cov*100:.0f}%."
                )
                preset = {"mark_po_arrived": [d.primary_po_line_id or d.primary_po_id]}
            else:
                atype = "raise_po"
                target_id = f"{line.so_id}:{d.rm_code}"
                title = f"Raise PO for {d.rm_code} ({d.rm_name}) on {line.so_id}"
                detail = f"No open PO covers {d.shortfall_to_stock:.0f} pcs shortfall for {line.fg_code}."
                preset = {"extra_stock": [{"so_id": line.so_id, "rm_code": d.rm_code, "qty": round(d.shortfall_to_stock, 0)}]}

            key = (atype, target_id)
            if key not in grouped:
                grouped[key] = {
                    "action_type": atype,
                    "target_id": target_id,
                    "title": title,
                    "detail": detail,
                    "owner_name": d.owner_name if d.owner_name != "Stores" else (purchase_head.name if purchase_head else "Manish Gupta"),
                    "owner_role": d.owner_role,
                    "stage": d.stage,
                    "severity": "Critical" if d.expected_cov < 0.35 or line.build_date <= res.as_of_date else ("High" if d.expected_cov < 0.75 else "Watch"),
                    "so_id": line.so_id,
                    "customer_name": line.customer_name,
                    "fg_code": line.fg_code,
                    "fg_name": line.fg_name,
                    "rm_code": d.rm_code,
                    "rm_name": d.rm_name,
                    "po_id": d.primary_po_id,
                    "vendor_id": d.primary_vendor_id,
                    "vendor_name": d.primary_vendor_name,
                    "earliest_build_date": line.build_date,
                    "affected_lines": set(),
                    "affected_fgs": set(),
                    "shortfall_rm": 0.0,
                    "exposed_units": 0.0,
                    "exposed_value": 0.0,
                    "preset": preset,
                }
            g = grouped[key]
            g["affected_lines"].add(line.plan_line_id)
            g["affected_fgs"].add(line.fg_code)
            g["shortfall_rm"] += d.expected_gap
            g["exposed_units"] += line.at_risk_qty * (1.0 - d.expected_cov)
            g["exposed_value"] += line.value_at_risk * (1.0 - d.expected_cov)
            g["earliest_build_date"] = min(g["earliest_build_date"], line.build_date)

    # Sort candidates by exposed value (then exposed units) before computing exact What-If unlock
    sorted_items = sorted(
        grouped.values(),
        key=lambda x: (-x["exposed_value"], -x["exposed_units"], x["earliest_build_date"]),
    )

    # Precompute ML model once if needed for simulations
    is_ml_mode = res.model_mode.startswith("ml_")
    ml_model = (
        fit_ml_arrival_model(ds, res.as_of_date, res.lead_time_model)
        if is_ml_mode
        else None
    )

    actions: list[ChaseAction] = []
    for idx, g in enumerate(sorted_items):
        unlock_u = 0.0
        unlock_v = 0.0
        preset = g["preset"]
        detail_str = g["detail"]
        if g["action_type"] == "raise_po":
            fgs = sorted(g.get("affected_fgs", {g["fg_code"]}))
            fg_label = fgs[0] if len(fgs) == 1 else f"{len(fgs)} FGs ({', '.join(fgs[:3])})"
            detail_str = f"No open PO covers {g['shortfall_rm']:.0f} pcs shortfall for {fg_label}."
        if idx < compute_exact_unlock_top_n and preset:
            ov = WhatIfOverrides(
                mark_po_arrived=set(preset.get("mark_po_arrived", [])),
                approve_po_ids=set(preset.get("approve_po_ids", [])),
                approve_bom_fgs=set(preset.get("approve_bom_fgs", [])),
                extra_stock={
                    (e["so_id"], e["rm_code"]): float(e["qty"])
                    for e in preset.get("extra_stock", [])
                },
            )
            sim = score_month(
                ds,
                as_of_date=res.as_of_date,
                month=res.month,
                horizon=res.horizon,
                include_cancelled=res.include_cancelled,
                reconcile_missing_snapshots=res.reconcile_missing_snapshots,
                naive_mode=(res.model_mode == "naive_v1"),
                use_ml=is_ml_mode,
                overrides=ov,
                precomputed_state=res.pit_state,
                precomputed_lt=res.lead_time_model,
                precomputed_ml=ml_model,
            )
            unlock_u = max(0.0, sim.expected_buildable_qty - res.expected_buildable_qty)
            unlock_v = max(0.0, sim.expected_value - res.expected_value)
            # For raise_po, update extra_stock to total shortfall across lines
            if g["action_type"] == "raise_po" and g["rm_code"]:
                preset = {
                    "extra_stock": [{"so_id": g["so_id"], "rm_code": g["rm_code"], "qty": round(g["shortfall_rm"], 0)}]
                }

        co_cnt = max(0, len(blockers_per_fg.get((g["so_id"], g["fg_code"]), set())) - 1)
        actions.append(
            ChaseAction(
                action_id=f"{g['action_type']}::{g['target_id']}",
                action_type=g["action_type"],
                title=g["title"],
                detail=detail_str,
                owner_name=g["owner_name"],
                owner_role=g["owner_role"],
                stage=g["stage"],
                severity=g["severity"],
                so_id=g["so_id"],
                customer_name=g["customer_name"],
                fg_code=g["fg_code"],
                fg_name=g["fg_name"],
                rm_code=g["rm_code"],
                rm_name=g["rm_name"],
                po_id=g["po_id"],
                vendor_id=g["vendor_id"],
                vendor_name=g["vendor_name"],
                earliest_build_date=g["earliest_build_date"],
                affected_lines_count=len(g["affected_lines"]),
                shortfall_rm_qty=round(g["shortfall_rm"], 1),
                exposed_units=round(g["exposed_units"], 1),
                exposed_value_inr=round(g["exposed_value"], 0),
                standalone_unlock_units=round(unlock_u, 1),
                standalone_unlock_value_inr=round(unlock_v, 0),
                co_blockers_count=co_cnt,
                what_if_preset=preset,
            )
        )

    # Sort highest standalone unlock value first, then exposed value
    actions.sort(
        key=lambda a: (-a.standalone_unlock_value_inr, -a.exposed_value_inr, -a.exposed_units, a.earliest_build_date)
    )
    return actions


def build_chase_bundles(
    ds: FactoryDataset,
    res: ScoringResult,
    actions: list[ChaseAction],
    *,
    max_bundles: int = 5,
) -> list[ChaseBundle]:
    """Identify minimal multi-action bundles that unlock co-blocked order-FG kits together."""
    by_sf: dict[tuple[str, str], list[ChaseAction]] = defaultdict(list)
    for a in actions:
        if a.what_if_preset and a.action_type not in ("hygiene_cancel", "hygiene_orphan_fg"):
            by_sf[(a.so_id, a.fg_code)].append(a)

    # Focus on co-blocked order-FGs with 2..4 actionable blockers & high exposed value
    candidates = [
        (k, acts)
        for k, acts in by_sf.items()
        if 2 <= len(acts) <= 5
    ]
    candidates.sort(key=lambda kv: -sum(a.exposed_value_inr for a in kv[1]))

    is_ml_mode = res.model_mode.startswith("ml_")
    ml_model = (
        fit_ml_arrival_model(ds, res.as_of_date, res.lead_time_model)
        if is_ml_mode
        else None
    )

    bundles: list[ChaseBundle] = []
    for (so_id, fg_code), acts in candidates[:10]:
        top_acts = sorted(acts, key=lambda a: -a.exposed_value_inr)[:3]
        merged_mark: set[str] = set()
        merged_app_po: set[str] = set()
        merged_app_bom: set[str] = set()
        merged_extra: dict[tuple[str, str], float] = {}

        for a in top_acts:
            p = a.what_if_preset
            merged_mark.update(p.get("mark_po_arrived", []))
            merged_app_po.update(p.get("approve_po_ids", []))
            merged_app_bom.update(p.get("approve_bom_fgs", []))
            for e in p.get("extra_stock", []):
                ek = (e["so_id"], e["rm_code"])
                merged_extra[ek] = merged_extra.get(ek, 0.0) + float(e["qty"])

        ov = WhatIfOverrides(
            mark_po_arrived=merged_mark,
            approve_po_ids=merged_app_po,
            approve_bom_fgs=merged_app_bom,
            extra_stock=merged_extra,
        )
        sim = score_month(
            ds,
            as_of_date=res.as_of_date,
            month=res.month,
            horizon=res.horizon,
            include_cancelled=res.include_cancelled,
            reconcile_missing_snapshots=res.reconcile_missing_snapshots,
            naive_mode=(res.model_mode == "naive_v1"),
            use_ml=is_ml_mode,
            overrides=ov,
            precomputed_state=res.pit_state,
            precomputed_lt=res.lead_time_model,
            precomputed_ml=ml_model,
        )
        u_gain = max(0.0, sim.expected_buildable_qty - res.expected_buildable_qty)
        v_gain = max(0.0, sim.expected_value - res.expected_value)
        best_single_v = max((a.standalone_unlock_value_inr for a in top_acts), default=0.0)
        # Keep bundles that unlock materially more than any individual action alone
        if v_gain > best_single_v + 50000:
            bundles.append(
                ChaseBundle(
                    bundle_id=f"bundle::{so_id}::{fg_code}",
                    title=f"Unlock {so_id} · {fg_code} ({len(top_acts)} co-blockers)",
                    so_id=so_id,
                    customer_name=top_acts[0].customer_name,
                    fg_code=fg_code,
                    fg_name=top_acts[0].fg_name,
                    action_ids=[a.action_id for a in top_acts],
                    action_titles=[a.title for a in top_acts],
                    owners=sorted({a.owner_name for a in top_acts}),
                    bundle_unlock_units=round(u_gain, 1),
                    bundle_unlock_value_inr=round(v_gain, 0),
                    what_if_preset={
                        "mark_po_arrived": sorted(merged_mark),
                        "approve_po_ids": sorted(merged_app_po),
                        "approve_bom_fgs": sorted(merged_app_bom),
                        "extra_stock": [
                            {"so_id": k[0], "rm_code": k[1], "qty": q} for k, q in merged_extra.items()
                        ],
                    },
                )
            )

    bundles.sort(key=lambda b: -b.bundle_unlock_value_inr)
    return bundles[:max_bundles]
