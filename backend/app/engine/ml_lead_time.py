from __future__ import annotations

import math
import threading
import warnings
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.engine.dataset import FactoryDataset, parse_date
from app.engine.lead_time import LeadTimeModel, fit_lead_time_model

FEATURE_NAMES = [
    "horizon_days",
    "is_approved",
    "age_since_approved",
    "age_since_created",
    "age_ratio_to_med",
    "is_import",
    "sibling_received_pct",
    "self_rec_pct",
    "self_pass_pct",
    "iqc_pend_frac",
    "has_own_rej",
    "rej_frac",
    "is_rec_short",
    "has_rec",
    "days_since_last_rec",
    "n_receipts",
    "promised_slack_days",
    "so_due_slack_days",
    "vendor_med_cycle",
    "vendor_med_cycle_30d",
    "vendor_drift_delta",
    "vendor_comp_rate",
    "vendor_open_backlog",
    "vendor_rej_rate",
    "buyer_med_approval_lag",
    "log_qty",
    "n_lines_po",
    "promised_pre_app",
    "rem_ratio",
    "slack_vs_med",
]

FEATURE_LABELS = {
    "horizon_days": "Days remaining in target window",
    "is_approved": "PO approval status",
    "age_since_approved": "PO age since approval",
    "age_since_created": "Total PO age since creation",
    "age_ratio_to_med": "Age vs vendor median lead time",
    "is_import": "Import vs Domestic lane",
    "sibling_received_pct": "Sibling PO line delivery progress",
    "self_rec_pct": "Physical receipt progress",
    "self_pass_pct": "QC-passed progress",
    "iqc_pend_frac": "Fraction currently in IQC queue",
    "has_own_rej": "Prior IQC rejection on this line",
    "rej_frac": "Line IQC rejection share",
    "is_rec_short": "Received-short (stuck after QC rej)",
    "has_rec": "Any prior receipt recorded",
    "days_since_last_rec": "Days since last receipt",
    "n_receipts": "Number of partial receipts",
    "promised_slack_days": "Days vs supplier promised date",
    "so_due_slack_days": "Days vs customer SO due date",
    "vendor_med_cycle": "Vendor historical cycle time",
    "vendor_med_cycle_30d": "Vendor trailing 30d cycle time",
    "vendor_drift_delta": "Vendor 30d slowdown vs baseline",
    "vendor_comp_rate": "Vendor historical completion rate",
    "vendor_open_backlog": "Vendor active open PO congestion",
    "vendor_rej_rate": "Vendor historical IQC rejection rate",
    "buyer_med_approval_lag": "Buyer historical approval speed",
    "log_qty": "Order line quantity scale",
    "n_lines_po": "Total lines on this PO",
    "promised_pre_app": "Promised date predates approval",
    "rem_ratio": "Remaining window / 30d cycle",
    "slack_vs_med": "Buffer vs expected remaining days",
}


@dataclass
class FeatureDriver:
    feature: str
    label: str
    value_display: str
    impact_pct: float


@dataclass
class MLModelMetrics:
    training_samples: int
    positive_rate: float
    train_brier: float
    available: bool
    feature_importances: list[dict]
    model_version: str = "ml_v4"
    val_samples: int = 0
    val_brier: float = 0.0
    val_logloss: float = 0.0
    val_auc: float = 0.0
    val_ece: float = 0.0
    ensemble_weights: dict[str, float] = field(default_factory=dict)
    platt_calibrated: bool = False
    best_lr_c: float = 0.25


def _logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(pc / (1.0 - pc))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error across equal-width probability bins."""
    if len(y_true) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(y_true))
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob < hi if i < n_bins - 1 else y_prob <= hi)
        if np.any(mask):
            ece += (float(np.sum(mask)) / n) * abs(float(np.mean(y_true[mask])) - float(np.mean(y_prob[mask])))
    return ece


def compute_reliability_bins(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 8) -> list[dict]:
    """Return reliability curve bins for Back-test UI visualization."""
    if len(y_true) == 0:
        return []
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    out: list[dict] = []
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob < hi if i < n_bins - 1 else y_prob <= hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        out.append(
            {
                "bin_label": f"{int(lo * 100)}–{int(hi * 100)}%",
                "count": cnt,
                "pred_mean_pct": round(float(np.mean(y_prob[mask])) * 100.0, 1),
                "actual_pct": round(float(np.mean(y_true[mask])) * 100.0, 1),
            }
        )
    return out


def _precompute_pol_meta(ds: FactoryDataset) -> list[dict]:
    pol_meta: list[dict] = []
    po_lines_pre: dict[str, list[tuple[str, float, list[tuple[date, date | None, float, float, float]]]]] = defaultdict(list)
    for ln in ds.po_lines:
        recs = []
        for r in ds.receipts_by_pol.get(ln.po_line_id, []):
            qc = ds.qc_by_receipt.get(r.receipt_id)
            recs.append(
                (
                    parse_date(r.grn_date),
                    parse_date(qc.checked_at) if qc else None,
                    r.qty,
                    qc.qty_passed if qc else 0.0,
                    qc.qty_rejected if qc else 0.0,
                )
            )
        recs.sort(key=lambda x: x[0])
        po_lines_pre[ln.po_id].append((ln.po_line_id, ln.qty, recs))

    for po in ds.purchase_orders.values():
        c_d = parse_date(po.created_at)
        a_d = parse_date(po.approved_at) if po.approved_at else None
        is_imp = 1.0 if ds.vendors[po.vendor_id].lane == "Import" else 0.0
        so = ds.sales_orders.get(po.so_id)
        so_due_d = parse_date(so.due_date) if so else None
        n_lines_po = float(len(po_lines_pre[po.po_id]))
        for lid, lqty, recs in po_lines_pre[po.po_id]:
            ln = ds.po_lines_by_id[lid]
            prom_d = parse_date(ln.promised_date)
            pol_meta.append(
                {
                    "po_id": po.po_id,
                    "po_line_id": lid,
                    "vendor_id": po.vendor_id,
                    "buyer_id": po.buyer_id,
                    "created_d": c_d,
                    "approved_d": a_d,
                    "prom_d": prom_d,
                    "so_due_d": so_due_d,
                    "is_import": is_imp,
                    "qty": lqty,
                    "log_qty": math.log1p(lqty),
                    "n_lines_po": n_lines_po,
                    "prom_pre_app": 1.0 if (a_d and prom_d < a_d) else 0.0,
                    "recs": recs,
                }
            )
    return pol_meta


def _compute_snap_stats(pol_meta: list[dict], ds: FactoryDataset, snap_d: date) -> dict:
    v_cycles: dict[str, list[int]] = defaultdict(list)
    v_cycles_30: dict[str, list[int]] = defaultdict(list)
    v_pass: dict[str, float] = defaultdict(float)
    v_rej: dict[str, float] = defaultdict(float)
    v_open: dict[str, int] = defaultdict(int)
    v_comp_n: dict[str, int] = defaultdict(int)
    v_tot_n: dict[str, int] = defaultdict(int)
    b_lags: dict[str, list[int]] = defaultdict(list)
    po_rec_pct: dict[str, dict[str, float]] = defaultdict(dict)
    cut30 = snap_d - timedelta(days=30)

    for m in pol_meta:
        if m["created_d"] >= snap_d:
            continue
        app_d = m["approved_d"] if (m["approved_d"] and m["approved_d"] < snap_d) else None
        if app_d:
            b_lags[m["buyer_id"]].append(max(0, (app_d - m["created_d"]).days))
        rec_pre = passed_pre = 0.0
        for g_d, q_d, rq, rp, rr in m["recs"]:
            if g_d < snap_d:
                rec_pre += rq
                if q_d and q_d < snap_d:
                    passed_pre += rp
                    v_pass[m["vendor_id"]] += rp
                    v_rej[m["vendor_id"]] += rr
                    if app_d:
                        cyc = max(0, (g_d - app_d).days) + max(0, (q_d - g_d).days)
                        v_cycles[m["vendor_id"]].append(cyc)
                        if g_d >= cut30:
                            v_cycles_30[m["vendor_id"]].append(cyc)
        pct = min(1.0, rec_pre / m["qty"]) if m["qty"] > 0 else 0.0
        po_rec_pct[m["po_id"]][m["po_line_id"]] = pct
        if rec_pre < 0.95 * m["qty"]:
            v_open[m["vendor_id"]] += 1
        if (snap_d - m["created_d"]).days >= 21:
            v_tot_n[m["vendor_id"]] += 1
            if passed_pre >= 0.90 * m["qty"]:
                v_comp_n[m["vendor_id"]] += 1

    v_med: dict[str, float] = {}
    v_med30: dict[str, float] = {}
    v_rr: dict[str, float] = {}
    v_comp: dict[str, float] = {}
    for vid, v in ds.vendors.items():
        vc = sorted(v_cycles.get(vid, []))
        base = float(vc[len(vc) // 2]) if vc else (12.0 if v.lane == "Domestic" else 14.0)
        vc30 = sorted(v_cycles_30.get(vid, []))
        v_med[vid] = base
        v_med30[vid] = float(vc30[len(vc30) // 2]) if len(vc30) >= 3 else base
        vp, vr = v_pass.get(vid, 0.0), v_rej.get(vid, 0.0)
        v_rr[vid] = (vr + 3.0) / (vp + vr + 160.0)
        v_comp[vid] = (v_comp_n[vid] + 3.0) / (v_tot_n[vid] + 6.0)

    b_med = {bid: (float(sorted(xs)[len(xs) // 2]) if xs else 2.0) for bid, xs in b_lags.items()}
    return {
        "v_med": v_med,
        "v_med30": v_med30,
        "v_rr": v_rr,
        "v_comp": v_comp,
        "v_open": v_open,
        "b_med": b_med,
        "po_rec_pct": po_rec_pct,
    }


def _build_row(m: dict, snap_d: date, horizon_days: int, st: dict) -> tuple[list[float], dict[str, str]]:
    app_d = m["approved_d"] if (m["approved_d"] and m["approved_d"] < snap_d) else None
    is_app = 1.0 if app_d else 0.0
    age_app = max(0, (snap_d - app_d).days) if app_d else 0
    age_created = max(0, (snap_d - m["created_d"]).days)
    vm = st["v_med"][m["vendor_id"]]
    vm30 = st["v_med30"][m["vendor_id"]]
    age_ratio = min(6.0, float(age_app) / max(3.0, vm)) if is_app else min(6.0, float(age_created) / max(5.0, vm + 3.0))

    sib_map = st["po_rec_pct"][m["po_id"]]
    sib_vals = [v for k, v in sib_map.items() if k != m["po_line_id"]]
    sib_pct = float(sum(sib_vals) / len(sib_vals)) if sib_vals else 0.0

    rec_pre = passed_pre = rej_pre = iqc_pend_qty = 0.0
    last_rec_d: date | None = None
    n_recs = 0
    for g_d, q_d, rq, rp, rr in m["recs"]:
        if g_d < snap_d:
            n_recs += 1
            rec_pre += rq
            last_rec_d = g_d if (last_rec_d is None or g_d > last_rec_d) else last_rec_d
            if q_d and q_d < snap_d:
                passed_pre += rp
                rej_pre += rr
            else:
                iqc_pend_qty += rq

    lqty = max(1e-6, m["qty"])
    self_rec_pct = min(1.0, rec_pre / lqty)
    self_pass_pct = min(1.0, passed_pre / lqty)
    iqc_pend_frac = min(1.0, iqc_pend_qty / lqty)
    has_own_rej = 1.0 if rej_pre > 0 else 0.0
    rej_frac = min(1.0, rej_pre / max(1e-6, rec_pre)) if rec_pre > 0 else 0.0
    is_rec_short = 1.0 if (self_rec_pct >= 0.90 and self_pass_pct < 0.90 and iqc_pend_qty <= 1e-6) else 0.0
    has_rec = 1.0 if last_rec_d is not None else 0.0
    days_last_rec = float(min(90, (snap_d - last_rec_d).days)) if last_rec_d else -1.0

    prom_slack = float(max(-60, min(60, (m["prom_d"] - snap_d).days)))
    so_slack = float(max(-60, min(60, (m["so_due_d"] - snap_d).days))) if m["so_due_d"] else 0.0
    h_clip = float(max(0, min(60, horizon_days)))
    drift_delta = vm30 - vm
    rem_ratio = h_clip / max(3.0, vm30)
    exp_rem = max(0.0, vm30 - float(age_app if is_app else age_created))
    slack_vs_med = h_clip - exp_rem
    v_open_n = int(st["v_open"].get(m["vendor_id"], 1))
    v_rr = float(st["v_rr"][m["vendor_id"]])
    v_comp = float(st["v_comp"][m["vendor_id"]])
    b_lag = float(st["b_med"].get(m["buyer_id"], 2.0))
    prom_pre = m["prom_pre_app"] if is_app else 0.0

    row = [
        h_clip,
        is_app,
        float(age_app),
        float(age_created),
        age_ratio,
        m["is_import"],
        sib_pct,
        self_rec_pct,
        self_pass_pct,
        iqc_pend_frac,
        has_own_rej,
        rej_frac,
        is_rec_short,
        has_rec,
        days_last_rec,
        float(n_recs),
        prom_slack,
        so_slack,
        vm,
        vm30,
        drift_delta,
        v_comp,
        float(v_open_n),
        v_rr,
        b_lag,
        m["log_qty"],
        m["n_lines_po"],
        prom_pre,
        rem_ratio,
        slack_vs_med,
    ]
    disp = {
        "horizon_days": f"{horizon_days}d",
        "is_approved": "Approved" if is_app else "Draft (unapproved)",
        "age_since_approved": f"{age_app}d" if is_app else "Not approved",
        "age_since_created": f"{age_created}d",
        "age_ratio_to_med": f"{age_ratio:.2f}x",
        "is_import": "Import" if m["is_import"] > 0.5 else "Domestic",
        "sibling_received_pct": f"{sib_pct*100:.0f}%",
        "self_rec_pct": f"{self_rec_pct*100:.0f}%",
        "self_pass_pct": f"{self_pass_pct*100:.0f}%",
        "iqc_pend_frac": f"{iqc_pend_frac*100:.0f}%",
        "has_own_rej": "Yes" if has_own_rej else "No",
        "rej_frac": f"{rej_frac*100:.1f}%",
        "is_rec_short": "Yes (stuck short)" if is_rec_short else "No",
        "has_rec": "Yes" if has_rec else "No",
        "days_since_last_rec": f"{int(days_last_rec)}d" if has_rec else "No receipt",
        "n_receipts": f"{n_recs}",
        "promised_slack_days": f"{int(prom_slack):+d}d",
        "so_due_slack_days": f"{int(so_slack):+d}d",
        "vendor_med_cycle": f"{vm:.1f}d",
        "vendor_med_cycle_30d": f"{vm30:.1f}d",
        "vendor_drift_delta": f"{drift_delta:+.1f}d",
        "vendor_comp_rate": f"{v_comp*100:.0f}%",
        "vendor_open_backlog": f"{v_open_n} open lines",
        "vendor_rej_rate": f"{v_rr*100:.1f}%",
        "buyer_med_approval_lag": f"{b_lag:.1f}d",
        "log_qty": f"{m['qty']:.0f} pcs",
        "n_lines_po": f"{int(m['n_lines_po'])}",
        "promised_pre_app": "Yes" if prom_pre else "No",
        "rem_ratio": f"{rem_ratio:.2f}x",
        "slack_vs_med": f"{slack_vs_med:+.1f}d",
    }
    return row, disp


class MLPOArrivalModel:
    """Zero-leakage v4 calibrated survival ensemble (HGB + Logistic + Right-Censored KM)
    with walk-forward temporal CV ensemble weighting and optional Platt calibration.
    """

    def __init__(
        self,
        *,
        as_of_date: str,
        ds: FactoryDataset,
        lt: LeadTimeModel,
        hgb: HistGradientBoostingClassifier | None,
        logreg: Pipeline | None,
        medians: np.ndarray,
        metrics: MLModelMetrics,
        meta_by_pol: dict[str, dict],
        snap_stats_at_t: dict,
        w_hgb: float = 0.35,
        w_lr: float = 0.55,
        w_km: float = 0.10,
        platt_a: float = 1.0,
        platt_b: float = 0.0,
    ) -> None:
        self.as_of_date = as_of_date
        self.ds = ds
        self.lt = lt
        self.hgb = hgb
        self.logreg = logreg
        self.medians = medians
        self.metrics = metrics
        self.meta_by_pol = meta_by_pol
        self.snap_stats_at_t = snap_stats_at_t
        self.w_hgb = w_hgb
        self.w_lr = w_lr
        self.w_km = w_km
        self.platt_a = platt_a
        self.platt_b = platt_b
        self._cache: dict[tuple[str, str], tuple[float, str]] = {}
        self._pred_lock = threading.Lock()
        if logreg is not None:
            sc = logreg.named_steps["sc"]
            clf = logreg.named_steps["clf"]
            self._lr_mean = np.asarray(sc.mean_, dtype=float)
            self._lr_scale = np.where(np.asarray(sc.scale_, dtype=float) > 0, np.asarray(sc.scale_, dtype=float), 1.0)
            self._lr_coef = np.asarray(clf.coef_[0], dtype=float)
            self._lr_intercept = float(clf.intercept_[0])
        else:
            self._lr_mean = None
            self._lr_scale = None
            self._lr_coef = None
            self._lr_intercept = 0.0

    def _combine_batch(self, p_hgb: np.ndarray, p_lr: np.ndarray, p_km: np.ndarray) -> np.ndarray:
        p_raw = np.clip(self.w_hgb * p_hgb + self.w_lr * p_lr + self.w_km * p_km, 0.02, 0.98)
        if abs(self.platt_a - 1.0) > 1e-4 or abs(self.platt_b) > 1e-4:
            z = self.platt_a * np.log(p_raw / (1.0 - p_raw)) + self.platt_b
            p_raw = _sigmoid(z)
        return np.clip(p_raw, 0.02, 0.97)

    def _predict_batch(self, X: np.ndarray, p_km_arr: np.ndarray) -> np.ndarray:
        if not self.metrics.available or self.hgb is None or self._lr_coef is None:
            return p_km_arr
        p_hgb = self.hgb.predict_proba(X)[:, 1] if self.w_hgb > 0 else np.zeros(len(X), dtype=float)
        if self.w_lr > 0 and self._lr_mean is not None and self._lr_scale is not None:
            z_lr = ((X - self._lr_mean) / self._lr_scale) @ self._lr_coef + self._lr_intercept
            p_lr = _sigmoid(z_lr)
        else:
            p_lr = np.zeros(len(X), dtype=float)
        return self._combine_batch(p_hgb, p_lr, p_km_arr)

    def _combine(self, p_hgb: float, p_lr: float, p_km: float) -> float:
        p_raw = self.w_hgb * p_hgb + self.w_lr * p_lr + self.w_km * p_km
        p_raw = min(0.98, max(0.02, p_raw))
        if abs(self.platt_a - 1.0) > 1e-4 or abs(self.platt_b) > 1e-4:
            z = self.platt_a * math.log(p_raw / (1.0 - p_raw)) + self.platt_b
            p_raw = 1.0 / (1.0 + math.exp(-max(-15.0, min(15.0, z))))
        return min(0.97, max(0.02, p_raw))

    def _predict_vec(self, x_row: np.ndarray, p_km: float) -> float:
        return float(self._predict_batch(x_row.reshape(1, -1), np.array([p_km], dtype=float))[0])

    def prefetch_po_line_probs(self, pairs: list[tuple[str, str]]) -> None:
        """Batch-evaluate and cache uncached (po_line_id, target_date) pairs in one vectorized pass."""
        if not pairs:
            return
        with self._pred_lock:
            missing = list({ck for ck in pairs if ck not in self._cache})
        if not missing:
            return

        as_of_d = parse_date(self.as_of_date)
        batch_keys: list[tuple[str, str]] = []
        batch_etas: list[str] = []
        batch_rows: list[list[float]] = []
        batch_kms: list[float] = []
        resolved: dict[tuple[str, str], tuple[float, str]] = {}

        for po_line_id, target_date in missing:
            ln = self.ds.po_lines_by_id.get(po_line_id)
            if ln is None:
                continue
            po = self.ds.purchase_orders[ln.po_id]
            is_app = bool(po.approved_at and po.approved_at[:10] < self.as_of_date)
            app_date = po.approved_at[:10] if is_app and po.approved_at else None
            _, eta_str = self.lt.estimate_open_po_prob(
                vendor_id=po.vendor_id,
                is_approved=is_app,
                created_date=po.created_at[:10],
                approved_date=app_date,
                target_date=target_date,
                promised_date=ln.promised_date,
                naive_mode=False,
            )
            days_left = (parse_date(target_date) - as_of_d).days
            if days_left <= 0:
                resolved[(po_line_id, target_date)] = (0.0, eta_str)
                continue
            p_km = self._po_km_prob(po_line_id, target_date)
            m = self.meta_by_pol.get(po_line_id)
            if not self.metrics.available or m is None:
                resolved[(po_line_id, target_date)] = (p_km, eta_str)
                continue
            row, _ = _build_row(m, as_of_d, days_left, self.snap_stats_at_t)
            batch_keys.append((po_line_id, target_date))
            batch_etas.append(eta_str)
            batch_rows.append(row)
            batch_kms.append(p_km)

        if batch_rows:
            X = np.asarray(batch_rows, dtype=float)
            p_km_arr = np.asarray(batch_kms, dtype=float)
            preds = self._predict_batch(X, p_km_arr)
            for ck, eta_str, p_val in zip(batch_keys, batch_etas, preds):
                resolved[ck] = (float(p_val), eta_str)

        with self._pred_lock:
            self._cache.update(resolved)

    def estimate_po_line_prob_override(
        self,
        po_line_id: str,
        target_date: str,
        *,
        force_approved: bool = False,
    ) -> tuple[float, str]:
        """Score a What-If mutated PO line strictly within the same v4 ML model (no v2 fallback)."""
        if not force_approved:
            return self.estimate_po_line_prob(po_line_id, target_date)
        ln = self.ds.po_lines_by_id[po_line_id]
        po = self.ds.purchase_orders[ln.po_id]
        as_of_d = parse_date(self.as_of_date)
        days_left = (parse_date(target_date) - as_of_d).days
        _, eta_str = self.lt.estimate_open_po_prob(
            vendor_id=po.vendor_id,
            is_approved=True,
            created_date=po.created_at[:10],
            approved_date=self.as_of_date,
            target_date=target_date,
            promised_date=ln.promised_date,
            naive_mode=False,
        )
        if days_left <= 0:
            return (0.0, eta_str)
        p_km = self.lt.estimate_km_prob(
            vendor_id=po.vendor_id,
            is_approved=True,
            created_date=po.created_at[:10],
            approved_date=self.as_of_date,
            target_date=target_date,
        )
        m = self.meta_by_pol.get(po_line_id)
        if not self.metrics.available or m is None:
            return (p_km, eta_str)
        m_mut = dict(m)
        m_mut["approved_d"] = as_of_d - timedelta(days=1)
        row, _ = _build_row(m_mut, as_of_d, days_left, self.snap_stats_at_t)
        return (self._predict_vec(np.asarray(row, dtype=float), p_km), eta_str)

    def _po_km_prob(self, po_line_id: str, target_date: str) -> float:
        ln = self.ds.po_lines_by_id[po_line_id]
        po = self.ds.purchase_orders[ln.po_id]
        is_app = bool(po.approved_at and po.approved_at[:10] < self.as_of_date)
        app_date = po.approved_at[:10] if is_app and po.approved_at else None
        return self.lt.estimate_km_prob(
            vendor_id=po.vendor_id,
            is_approved=is_app,
            created_date=po.created_at[:10],
            approved_date=app_date,
            target_date=target_date,
        )

    def estimate_po_line_prob(self, po_line_id: str, target_date: str) -> tuple[float, str]:
        """Predict calibrated P(clears >=90% QC <= target_date) and expected ETA string."""
        ck = (po_line_id, target_date)
        with self._pred_lock:
            cached = self._cache.get(ck)
        if cached is not None:
            return cached
        self.prefetch_po_line_probs([ck])
        with self._pred_lock:
            return self._cache.get(ck, (0.0, target_date))

    def explain_po_line(self, po_line_id: str, target_date: str) -> tuple[float, list[FeatureDriver]]:
        """Return predicted probability and top counterfactual drivers vs median baseline (batched)."""
        as_of_d = parse_date(self.as_of_date)
        days_left = max(1, (parse_date(target_date) - as_of_d).days)
        p_final, _ = self.estimate_po_line_prob(po_line_id, target_date)

        m = self.meta_by_pol.get(po_line_id)
        if not self.metrics.available or m is None:
            return (p_final, [])

        p_km = self._po_km_prob(po_line_id, target_date)
        row, disp = _build_row(m, as_of_d, days_left, self.snap_stats_at_t)
        vec = np.array(row, dtype=float)

        feat_indices = [
            idx for idx, fname in enumerate(FEATURE_NAMES) if fname not in ("horizon_days", "rem_ratio", "slack_vs_med")
        ]
        batch = np.repeat(vec.reshape(1, -1), len(feat_indices) + 1, axis=0)
        for row_i, f_idx in enumerate(feat_indices, start=1):
            batch[row_i, f_idx] = self.medians[f_idx]
        preds = self._predict_batch(batch, np.full(len(batch), p_km, dtype=float))
        p_full = float(preds[0])

        drivers: list[FeatureDriver] = []
        for row_i, f_idx in enumerate(feat_indices, start=1):
            fname = FEATURE_NAMES[f_idx]
            diff_pp = round((p_full - float(preds[row_i])) * 100.0, 1)
            if abs(diff_pp) >= 0.5:
                drivers.append(
                    FeatureDriver(
                        feature=fname,
                        label=FEATURE_LABELS[fname],
                        value_display=disp[fname],
                        impact_pct=diff_pp,
                    )
                )
        drivers.sort(key=lambda d: -abs(d.impact_pct))
        return (p_final, drivers[:5])


_MODEL_CACHE: dict[tuple[int, str], MLPOArrivalModel] = {}
_CACHE_LOCK = threading.Lock()
_KEY_LOCKS: dict[tuple[int, str], threading.Lock] = {}


def clear_ml_cache() -> None:
    with _CACHE_LOCK:
        _MODEL_CACHE.clear()
        _KEY_LOCKS.clear()


def _optimize_simplex_weights(
    y_val: np.ndarray,
    p_hgb: np.ndarray,
    p_lr: np.ndarray,
    p_km: np.ndarray,
) -> tuple[float, float, float, float]:
    """Grid-search convex (w_hgb, w_lr, w_km) minimizing walk-forward LogLoss."""
    best_ll = 999.0
    best_w = (0.35, 0.55, 0.10)
    steps = [i * 0.05 for i in range(21)]
    for w_h in steps:
        for w_l in steps:
            w_k = 1.0 - w_h - w_l
            if w_k < -1e-9:
                continue
            w_k = max(0.0, w_k)
            p_mix = np.clip(w_h * p_hgb + w_l * p_lr + w_k * p_km, 1e-4, 1.0 - 1e-4)
            ll = float(-np.mean(y_val * np.log(p_mix) + (1.0 - y_val) * np.log(1.0 - p_mix)))
            if ll < best_ll:
                best_ll = ll
                best_w = (round(w_h, 2), round(w_l, 2), round(w_k, 2))
    return best_w[0], best_w[1], best_w[2], best_ll


def _fit_platt_safe(y_val: np.ndarray, p_val: np.ndarray) -> tuple[float, float, bool]:
    """Fit bounded Platt scaling only when it materially improves walk-forward LogLoss."""
    if len(y_val) < 250 or len(set(y_val.tolist())) < 2:
        return 1.0, 0.0, False
    z = _logit(p_val).reshape(-1, 1)
    base_ll = float(log_loss(y_val, np.clip(p_val, 1e-4, 1.0 - 1e-4)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cal = LogisticRegression(C=1.0, max_iter=300)
        cal.fit(z, y_val)
    a = float(np.clip(cal.coef_[0, 0], 0.65, 1.35))
    b = float(np.clip(cal.intercept_[0], -0.45, 0.45))
    p_cal = np.clip(_sigmoid(a * z[:, 0] + b), 1e-4, 1.0 - 1e-4)
    cal_ll = float(log_loss(y_val, p_cal))
    if cal_ll + 0.002 < base_ll:
        return a, b, True
    return 1.0, 0.0, False


def fit_ml_arrival_model(
    ds: FactoryDataset,
    as_of_date: str,
    lt: LeadTimeModel | None = None,
) -> MLPOArrivalModel:
    """Fit leak-free v4 calibrated survival ensemble trained strictly on outcomes closing < `as_of_date`.
    Uses per-key single-flight locking to prevent concurrent training stampedes.
    """
    ck = (id(ds), as_of_date)
    with _CACHE_LOCK:
        cached = _MODEL_CACHE.get(ck)
        if cached is not None:
            return cached
        key_lock = _KEY_LOCKS.setdefault(ck, threading.Lock())

    with key_lock:
        with _CACHE_LOCK:
            cached = _MODEL_CACHE.get(ck)
            if cached is not None:
                return cached
        model = _fit_ml_arrival_model_uncached(ds, as_of_date, lt)
        with _CACHE_LOCK:
            _MODEL_CACHE[ck] = model
        return model


def _fit_ml_arrival_model_uncached(
    ds: FactoryDataset,
    as_of_date: str,
    lt: LeadTimeModel | None = None,
) -> MLPOArrivalModel:
    ck = (id(ds), as_of_date)

    lt_model = lt or fit_lead_time_model(ds, as_of_date)
    as_of_d = parse_date(as_of_date)
    pol_meta = _precompute_pol_meta(ds)
    meta_by_pol = {m["po_line_id"]: m for m in pol_meta}
    snap_stats_at_t = _compute_snap_stats(pol_meta, ds, as_of_d)

    warnings.filterwarnings("ignore", category=FutureWarning, module=r"sklearn\.linear_model")
    start_snap = date(2026, 7, 27)
    horizons = [5, 10, 14, 21, 30]
    X_rows: list[list[float]] = []
    y_rows: list[int] = []
    w_rows: list[float] = []
    snap_dates: list[date] = []
    out_dates: list[date] = []
    row_meta_ids: list[str] = []
    row_horizons: list[int] = []

    cur_snap = start_snap
    while cur_snap <= as_of_d - timedelta(days=5):
        st = _compute_snap_stats(pol_meta, ds, cur_snap)
        rec_wt = 0.5 ** (max(0, (as_of_d - cur_snap).days) / 45.0)

        for m in pol_meta:
            if m["created_d"] >= cur_snap:
                continue
            passed_cur = sum(rp for g_d, q_d, rq, rp, rr in m["recs"] if g_d < cur_snap and q_d and q_d < cur_snap)
            if passed_cur >= 0.90 * m["qty"]:
                continue
            base_row, _ = _build_row(m, cur_snap, 14, st)
            vm30 = base_row[19]
            age_ref = base_row[2] if base_row[1] > 0.5 else base_row[3]
            exp_rem = max(0.0, vm30 - age_ref)

            for h in horizons:
                outcome_d = cur_snap + timedelta(days=h)
                if outcome_d >= as_of_d:
                    continue
                passed_out = sum(
                    rp for g_d, q_d, rq, rp, rr in m["recs"] if g_d <= outcome_d and q_d and q_d <= outcome_d
                )
                label = 1 if passed_out >= 0.90 * m["qty"] else 0
                r = list(base_row)
                hf = float(h)
                r[0] = hf
                r[28] = hf / max(3.0, vm30)
                r[29] = hf - exp_rem
                X_rows.append(r)
                y_rows.append(label)
                w_rows.append(rec_wt)
                snap_dates.append(cur_snap)
                out_dates.append(outcome_d)
                row_meta_ids.append(m["po_line_id"])
                row_horizons.append(h)

        cur_snap += timedelta(days=4)

    if len(X_rows) < 120 or len(set(y_rows)) < 2:
        model = MLPOArrivalModel(
            as_of_date=as_of_date,
            ds=ds,
            lt=lt_model,
            hgb=None,
            logreg=None,
            medians=np.zeros(len(FEATURE_NAMES)),
            metrics=MLModelMetrics(len(X_rows), 0.0, 0.0, False, []),
            meta_by_pol=meta_by_pol,
            snap_stats_at_t=snap_stats_at_t,
        )
        _MODEL_CACHE[ck] = model
        return model

    X = np.array(X_rows, dtype=float)
    y = np.asarray(y_rows, dtype=int)
    w = np.asarray(w_rows, dtype=float)
    medians = np.median(X, axis=0)

    # Strict walk-forward temporal CV: zero target-window overlap (train outcome_d < val_start <= val snap_d)
    max_snap = max(snap_dates)
    val_start = max_snap - timedelta(days=18)
    tr_mask = np.array([od < val_start for od in out_dates], dtype=bool)
    va_mask = np.array([sd >= val_start for sd in snap_dates], dtype=bool)

    best_c = 0.25
    w_hgb, w_lr, w_km = 0.35, 0.55, 0.10
    platt_a, platt_b, platt_used = 1.0, 0.0, False
    val_samples = 0
    val_brier = 0.0
    val_ll = 0.0
    val_auc = 0.0
    val_ece = 0.0

    if int(np.sum(tr_mask)) >= 500 and int(np.sum(va_mask)) >= 200 and len(set(y[tr_mask].tolist())) == 2 and len(set(y[va_mask].tolist())) == 2:
        X_tr, y_tr, w_tr = X[tr_mask], y[tr_mask], w[tr_mask]
        X_va, y_va = X[va_mask], y[va_mask]

        hgb_cv = HistGradientBoostingClassifier(
            max_depth=3,
            learning_rate=0.05,
            max_iter=120,
            min_samples_leaf=35,
            l2_regularization=8.0,
            random_state=42,
        )
        hgb_cv.fit(X_tr, y_tr, sample_weight=w_tr)
        p_hgb_va = hgb_cv.predict_proba(X_va)[:, 1]

        best_lr_ll = 999.0
        p_lr_va = np.full(len(y_va), 0.5)
        for c_cand in (0.08, 0.25, 0.8):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                lr_cv = Pipeline(
                    [
                        ("sc", StandardScaler()),
                        ("clf", LogisticRegression(C=c_cand, max_iter=500, random_state=42)),
                    ]
                )
                lr_cv.fit(X_tr, y_tr, clf__sample_weight=w_tr)
            p_cand = lr_cv.predict_proba(X_va)[:, 1]
            cand_ll = float(log_loss(y_va, np.clip(p_cand, 1e-4, 1.0 - 1e-4)))
            if cand_ll < best_lr_ll:
                best_lr_ll = cand_ll
                best_c = c_cand
                p_lr_va = p_cand

        # Nested right-censored KM evaluated strictly at val_start (zero leakage)
        lt_cv = fit_lead_time_model(ds, val_start.isoformat())
        km_va_list: list[float] = []
        va_indices = np.where(va_mask)[0]
        for idx_r in va_indices:
            lid = row_meta_ids[idx_r]
            sd = snap_dates[idx_r]
            hd = row_horizons[idx_r]
            m_obj = meta_by_pol[lid]
            is_app_r = bool(m_obj["approved_d"] and m_obj["approved_d"] < sd)
            app_s = m_obj["approved_d"].isoformat() if (is_app_r and m_obj["approved_d"]) else None
            # Shift KM curve query by using target_date = val_start + h via temporary helper call
            lane_r = ds.vendors[m_obj["vendor_id"]].lane
            l_curve = lt_cv.lane_km_curve.get(lane_r, [])
            v_curve = lt_cv.vendor_km_curve.get(m_obj["vendor_id"], [])
            n_v = lt_cv.vendor_km_events.get(m_obj["vendor_id"], 0)
            wv = n_v / (n_v + 12.0)
            if is_app_r and app_s:
                age_r = max(0, (sd - m_obj["approved_d"]).days)
                pl = lt_cv._km_cond_prob(l_curve, age_r, age_r + hd)
                pv = lt_cv._km_cond_prob(v_curve, age_r, age_r + hd) if v_curve else pl
                km_va_list.append(min(0.97, max(0.02, wv * pv + (1.0 - wv) * pl)))
            else:
                wait_r = max(0, (sd - m_obj["created_d"]).days)
                eff_h = max(0, hd - (3 if lane_r == "Domestic" else 7))
                if eff_h <= 0:
                    km_va_list.append(0.02)
                else:
                    pl = lt_cv._km_cond_prob(l_curve, 0, eff_h)
                    pv = lt_cv._km_cond_prob(v_curve, 0, eff_h) if v_curve else pl
                    dec = 0.88 if wait_r <= 14 else (0.72 if wait_r <= 35 else 0.55)
                    km_va_list.append(min(0.92, max(0.02, (wv * pv + (1.0 - wv) * pl) * dec)))
        p_km_va = np.asarray(km_va_list, dtype=float)

        w_hgb, w_lr, w_km, _ = _optimize_simplex_weights(y_va, p_hgb_va, p_lr_va, p_km_va)
        p_ens_va = np.clip(w_hgb * p_hgb_va + w_lr * p_lr_va + w_km * p_km_va, 1e-4, 1.0 - 1e-4)
        platt_a, platt_b, platt_used = _fit_platt_safe(y_va, p_ens_va)
        if platt_used:
            p_ens_va = np.clip(_sigmoid(platt_a * _logit(p_ens_va) + platt_b), 1e-4, 1.0 - 1e-4)

        val_samples = int(len(y_va))
        val_brier = float(brier_score_loss(y_va, p_ens_va))
        val_ll = float(log_loss(y_va, p_ens_va))
        val_auc = float(roc_auc_score(y_va, p_ens_va))
        val_ece = compute_ece(y_va, p_ens_va)

    # Refit final learners on ALL closed snapshots < as_of_date with validated hyperparams
    hgb = HistGradientBoostingClassifier(
        max_depth=3,
        learning_rate=0.05,
        max_iter=120,
        min_samples_leaf=35,
        l2_regularization=8.0,
        random_state=42,
    )
    hgb.fit(X, y, sample_weight=w)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        logreg = Pipeline(
            [
                ("sc", StandardScaler()),
                ("clf", LogisticRegression(C=best_c, max_iter=500, random_state=42)),
            ]
        )
        logreg.fit(X, y, clf__sample_weight=w)

    p_tr_all = np.clip(
        w_hgb * hgb.predict_proba(X)[:, 1] + w_lr * logreg.predict_proba(X)[:, 1] + w_km * 0.5,
        1e-4,
        1.0 - 1e-4,
    )
    train_brier = float(brier_score_loss(y, p_tr_all))

    coefs = np.abs(logreg.named_steps["clf"].coef_[0])
    coef_sum = float(np.sum(coefs)) or 1.0
    feat_imp = sorted(
        [
            {
                "feature": FEATURE_NAMES[i],
                "label": FEATURE_LABELS[FEATURE_NAMES[i]],
                "weight_pct": round(float(coefs[i] / coef_sum * 100.0), 1),
            }
            for i in range(len(FEATURE_NAMES))
        ],
        key=lambda r: -r["weight_pct"],
    )[:8]

    metrics = MLModelMetrics(
        training_samples=len(X_rows),
        positive_rate=round(float(np.mean(y)), 3),
        train_brier=round(val_brier if val_samples > 0 else train_brier, 4),
        available=True,
        feature_importances=feat_imp,
        model_version="ml_v4",
        val_samples=val_samples,
        val_brier=round(val_brier if val_samples > 0 else train_brier, 4),
        val_logloss=round(val_ll, 4),
        val_auc=round(val_auc, 4),
        val_ece=round(val_ece, 4),
        ensemble_weights={"hgb": w_hgb, "logreg": w_lr, "km": w_km},
        platt_calibrated=platt_used,
        best_lr_c=best_c,
    )
    model = MLPOArrivalModel(
        as_of_date=as_of_date,
        ds=ds,
        lt=lt_model,
        hgb=hgb,
        logreg=logreg,
        medians=medians,
        metrics=metrics,
        meta_by_pol=meta_by_pol,
        snap_stats_at_t=snap_stats_at_t,
        w_hgb=w_hgb,
        w_lr=w_lr,
        w_km=w_km,
        platt_a=platt_a,
        platt_b=platt_b,
    )
    _MODEL_CACHE[ck] = model
    return model
