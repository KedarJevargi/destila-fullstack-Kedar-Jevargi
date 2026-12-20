from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import timedelta

import numpy as np

from app.engine.dataset import FactoryDataset, parse_date


@dataclass
class VendorDriftAlert:
    vendor_id: str
    vendor_name: str
    lane: str
    status: str  # Slowing | Quality Drift | Improving | Stable
    baseline_median_days: float
    recent_median_days: float
    lead_time_delta_days: float
    lead_time_z_score: float
    baseline_rej_pct: float
    recent_rej_pct: float
    rej_delta_pp: float
    recent_receipts_count: int
    active_open_pos: int


def detect_vendor_drift(ds: FactoryDataset, as_of_date: str) -> list[VendorDriftAlert]:
    """Compare trailing 30-day supplier delivery cycle & IQC rejection rate against prior history < as_of_date."""
    as_of_d = parse_date(as_of_date)
    recent_start = (as_of_d - timedelta(days=30)).isoformat()

    base_cycles: dict[str, list[int]] = defaultdict(list)
    rec_cycles: dict[str, list[int]] = defaultdict(list)
    base_qc: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])  # passed, rej
    rec_qc: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    open_pos_by_v: dict[str, set[str]] = defaultdict(set)

    for po in ds.purchase_orders.values():
        if po.created_at[:10] >= as_of_date:
            continue
        vid = po.vendor_id
        for ln in ds.po_lines_by_po.get(po.po_id, []):
            pass_sum = 0.0
            for rc in ds.receipts_by_pol.get(ln.po_line_id, []):
                if rc.grn_date >= as_of_date:
                    continue
                qc = ds.qc_by_receipt.get(rc.receipt_id)
                if qc and qc.checked_at[:10] < as_of_date:
                    pass_sum += qc.qty_passed
                    bucket_qc = rec_qc[vid] if rc.grn_date >= recent_start else base_qc[vid]
                    bucket_qc[0] += qc.qty_passed
                    bucket_qc[1] += qc.qty_rejected
                    if po.approved_at and po.approved_at[:10] < as_of_date:
                        cyc = max(0, (parse_date(rc.grn_date) - parse_date(po.approved_at)).days) + max(
                            0, (parse_date(qc.checked_at) - parse_date(rc.grn_date)).days
                        )
                        if rc.grn_date >= recent_start:
                            rec_cycles[vid].append(cyc)
                        else:
                            base_cycles[vid].append(cyc)
            if pass_sum < 0.90 * ln.qty:
                open_pos_by_v[vid].add(po.po_id)

    alerts: list[VendorDriftAlert] = []
    for vid, v in ds.vendors.items():
        bc = base_cycles.get(vid, [])
        rc = rec_cycles.get(vid, [])
        if len(bc) < 4 or len(rc) < 3:
            continue

        b_med = float(np.median(bc))
        r_med = float(np.median(rc))
        delta_d = r_med - b_med
        mad = float(np.median(np.abs(np.asarray(bc) - b_med)))
        scale = max(2.5, 1.4826 * mad)
        z = delta_d / scale

        bp, br = base_qc[vid]
        rp, rr = rec_qc[vid]
        b_rej_pct = (br / (bp + br) * 100.0) if (bp + br) > 0 else 0.0
        r_rej_pct = (rr / (rp + rr) * 100.0) if (rp + rr) > 0 else 0.0
        rej_delta = r_rej_pct - b_rej_pct

        if delta_d >= 3.5 and z >= 1.0:
            status = "Slowing"
        elif rej_delta >= 1.2:
            status = "Quality Drift"
        elif delta_d <= -3.5 and z <= -1.0:
            status = "Improving"
        else:
            status = "Stable"

        if status != "Stable":
            alerts.append(
                VendorDriftAlert(
                    vendor_id=vid,
                    vendor_name=v.name,
                    lane=v.lane,
                    status=status,
                    baseline_median_days=round(b_med, 1),
                    recent_median_days=round(r_med, 1),
                    lead_time_delta_days=round(delta_d, 1),
                    lead_time_z_score=round(z, 2),
                    baseline_rej_pct=round(b_rej_pct, 2),
                    recent_rej_pct=round(r_rej_pct, 2),
                    rej_delta_pp=round(rej_delta, 2),
                    recent_receipts_count=len(rc),
                    active_open_pos=len(open_pos_by_v.get(vid, set())),
                )
            )

    alerts.sort(
        key=lambda a: (
            0 if a.status == "Slowing" else (1 if a.status == "Quality Drift" else 2),
            -abs(a.lead_time_delta_days),
            -a.active_open_pos,
        )
    )
    return alerts
