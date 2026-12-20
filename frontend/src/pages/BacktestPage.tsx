import { useEffect, useState } from "react";
import { api, fmtNum, fmtPct } from "../api/client";
import type { BacktestResponse } from "../types";

export function BacktestPage() {
  const [preset, setPreset] = useState<"nov" | "dec">("nov");
  const [data, setData] = useState<BacktestResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    const params =
      preset === "nov"
        ? { as_of_date: "2026-11-01", month: "2026-11" }
        : { as_of_date: "2026-12-01", month: "2026-12", actual_cutoff_date: "2026-12-14" };
    api
      .backtest(params)
      .then((res) => {
        if (!cancelled) {
          setData(res);
          setHoverIdx(null);
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [preset]);

  const hoveredItem = hoverIdx !== null && data ? data.comparisons[hoverIdx] : null;
  const maxScatterQty = data
    ? Math.max(10, ...data.comparisons.map((c) => Math.max(c.v3_ml_pred_qty, c.actual_built_qty)))
    : 100;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
      <div className="card" style={{ padding: "14px 18px", display: "flex", flexWrap: "wrap", justifyContent: "space-between", alignItems: "center", gap: 12 }}>
        <div>
          <h2 style={{ margin: 0, fontSize: 20 }}>Point-in-Time Back-test &amp; Model Calibration</h2>
          <div style={{ fontSize: 13, color: "var(--muted)" }}>
            Strict zero-leakage replay using ONLY POs, approvals, receipts, QC, and snapshots dated before the cut-off.
          </div>
        </div>
        <div style={{ display: "flex", gap: 8 }}>
          <button type="button" className={`pill-btn ${preset === "nov" ? "brand-active" : ""}`} onClick={() => setPreset("nov")}>
            1 Nov 2026 → Full November
          </button>
          <button type="button" className={`pill-btn ${preset === "dec" ? "brand-active" : ""}`} onClick={() => setPreset("dec")}>
            1 Dec 2026 → Dec 1–14 Mid-Month
          </button>
        </div>
      </div>

      {loading && !data && <div className="card">Running zero-leakage historical replay &amp; ML training...</div>}

      {data && (
        <>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(185px, 1fr))", gap: 14 }}>
            <div className="card">
              <div className="card-title">Stock-Only Floor ({data.as_of_date})</div>
              <div className="kpi-val num">{fmtPct(data.stock_only_pct)}</div>
              <div className="kpi-sub num">{fmtNum(data.stock_only_qty)} / {fmtNum(data.planned_qty)} units</div>
            </div>

            <div className="card">
              <div className="card-title">v1 Naive (Promised Date)</div>
              <div className="kpi-val num" style={{ color: "var(--warn)" }}>{fmtPct(data.v1_naive_pct)}</div>
              <div className="kpi-sub num">Order MAE: {data.v1_order_mae_units}u ({data.v1_order_mae_pct}pp)</div>
            </div>

            <div className="card">
              <div className="card-title">v2 Empirical Calibrated</div>
              <div className="kpi-val num">{fmtPct(data.v2_calibrated_pct)}</div>
              <div className="kpi-sub num">
                {fmtNum(data.v2_calibrated_pred_qty)}u · MAE: {data.v2_order_mae_units}u · RMSE: {data.v2_order_rmse_units}u
              </div>
            </div>

            <div className="card" style={{ boxShadow: "0 0 0 2px var(--brand), var(--card)" }}>
              <div className="card-title">v4 ML Calibrated Survival</div>
              <div className="kpi-val num" style={{ color: "var(--brand-h)" }}>{fmtPct(data.v3_ml_pct)}</div>
              <div className="kpi-sub num">
                {fmtNum(data.v3_ml_pred_qty)}u · MAE: <b>{data.v3_order_mae_units}u</b> · RMSE: <b>{data.v3_order_rmse_units}u</b>
              </div>
            </div>

            <div className="card" style={{ background: "var(--ok-soft)" }}>
              <div className="card-title">Actual Built (Matched to Plan)</div>
              <div className="kpi-val num" style={{ color: "var(--ok)" }}>
                {preset === "nov" ? fmtPct(data.actual_matched_pct) : fmtPct(data.window_actual_matched_pct)}
              </div>
              <div className="kpi-sub num">
                {preset === "nov"
                  ? `${fmtNum(data.actual_matched_qty)}u matched (${fmtPct(data.actual_raw_pct)} incl. ${fmtNum(data.actual_spillover_qty)}u Oct spillover)`
                  : `Dec 1–14 window (${fmtNum(data.window_planned_qty)}u planned); raw incl. Nov spillover = ${fmtNum(data.actual_raw_month_total_qty)}u`}
              </div>
            </div>
          </div>

          {data.po_metrics && data.po_metrics.eval_count > 0 && (
            <div className="grid g2">
              <div className="card">
                <div className="card-title">
                  Out-of-Sample PO-Line Probability Accuracy ({fmtNum(data.po_metrics.eval_count)} open lines, actual {fmtPct(data.po_metrics.actual_rate_pct)})
                </div>
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Model</th>
                      <th className="text-right">Mean Pred</th>
                      <th className="text-right">Bias</th>
                      <th className="text-right">Brier ↓</th>
                      <th className="text-right">LogLoss ↓</th>
                      <th className="text-right">AUC ↑</th>
                      <th className="text-right">ECE ↓</th>
                    </tr>
                  </thead>
                  <tbody>
                    {[
                      { label: "v2 Empirical (Legacy)", m: data.po_metrics.v2_emp, hi: false },
                      { label: "KM Right-Censored", m: data.po_metrics.km_surv, hi: false },
                      { label: "v4 ML Calibrated", m: data.po_metrics.ml_v4, hi: true },
                    ].map((row) => (
                      <tr key={row.label} className={row.hi ? "row-selected" : ""}>
                        <td style={{ fontWeight: row.hi ? 700 : 500 }}>{row.label}</td>
                        <td className="text-right num">{fmtPct(row.m.mean_pred_pct)}</td>
                        <td className="text-right num" style={{ color: Math.abs(row.m.bias_pp) <= 5 ? "var(--ok)" : "var(--danger)" }}>
                          {row.m.bias_pp >= 0 ? "+" : ""}{row.m.bias_pp.toFixed(1)}pp
                        </td>
                        <td className="text-right num" style={{ fontWeight: row.hi ? 700 : 400 }}>{row.m.brier.toFixed(4)}</td>
                        <td className="text-right num" style={{ fontWeight: row.hi ? 700 : 400 }}>{row.m.logloss.toFixed(4)}</td>
                        <td className="text-right num" style={{ fontWeight: row.hi ? 700 : 400 }}>{row.m.auc.toFixed(4)}</td>
                        <td className="text-right num" style={{ fontWeight: row.hi ? 700 : 400 }}>{row.m.ece.toFixed(4)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                <div style={{ fontSize: 12, color: "var(--muted)", marginTop: 8 }}>
                  Walk-forward CV weights:{" "}
                  <span className="mono">
                    HGB {Math.round((data.ml_metrics?.ensemble_weights?.hgb ?? 0) * 100)}% / LR{" "}
                    {Math.round((data.ml_metrics?.ensemble_weights?.logreg ?? 0) * 100)}% / KM{" "}
                    {Math.round((data.ml_metrics?.ensemble_weights?.km ?? 0) * 100)}%
                  </span>
                  {data.ml_metrics?.platt_calibrated ? " · Platt calibrated" : " · Identity calibration"}
                  {data.ml_metrics?.val_samples ? ` · Val rows: ${fmtNum(data.ml_metrics.val_samples)}` : ""}
                </div>
              </div>

              <div className="card">
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
                  <div className="card-title" style={{ margin: 0 }}>
                    Reliability / Calibration Curve (Predicted vs Actual %)
                  </div>
                  <div style={{ display: "flex", gap: 10, fontSize: 11.5, color: "var(--muted)" }}>
                    <span><span style={{ display: "inline-block", width: 8, height: 8, background: "var(--brand)", borderRadius: 99, marginRight: 4 }} />v4 ML</span>
                    <span><span style={{ display: "inline-block", width: 8, height: 8, background: "#8c8984", borderRadius: 99, marginRight: 4 }} />v2 Emp</span>
                  </div>
                </div>
                <svg viewBox="0 0 380 220" style={{ width: "100%", height: "auto", background: "var(--s2)", borderRadius: 10 }}>
                  <line x1={42} y1={18} x2={42} y2={188} stroke="var(--hair)" />
                  <line x1={42} y1={188} x2={358} y2={188} stroke="var(--hair)" />
                  <line x1={42} y1={188} x2={358} y2={18} stroke="var(--muted)" strokeDasharray="4 4" strokeWidth={1.2} />
                  <text x={200} y={208} textAnchor="middle" fontSize="10" fill="var(--muted)">Predicted Arrival Probability (%)</text>
                  <text x={14} y={104} textAnchor="middle" fontSize="10" fill="var(--muted)" transform="rotate(-90 14 104)">Actual Rate (%)</text>
                  {data.po_metrics.reliability_v2.length > 1 && (
                    <polyline
                      fill="none"
                      stroke="#8c8984"
                      strokeWidth={2}
                      strokeDasharray="3 3"
                      points={data.po_metrics.reliability_v2
                        .map((b) => `${42 + (b.pred_mean_pct / 100) * 316},${188 - (b.actual_pct / 100) * 170}`)
                        .join(" ")}
                    />
                  )}
                  {data.po_metrics.reliability_v4.length > 1 && (
                    <polyline
                      fill="none"
                      stroke="var(--brand)"
                      strokeWidth={2.5}
                      points={data.po_metrics.reliability_v4
                        .map((b) => `${42 + (b.pred_mean_pct / 100) * 316},${188 - (b.actual_pct / 100) * 170}`)
                        .join(" ")}
                    />
                  )}
                  {data.po_metrics.reliability_v2.map((b) => (
                    <circle
                      key={`v2-${b.bin_label}`}
                      cx={42 + (b.pred_mean_pct / 100) * 316}
                      cy={188 - (b.actual_pct / 100) * 170}
                      r={3.5}
                      fill="#8c8984"
                    >
                      <title>{`v2 ${b.bin_label} (n=${b.count}): Pred ${b.pred_mean_pct}% vs Actual ${b.actual_pct}%`}</title>
                    </circle>
                  ))}
                  {data.po_metrics.reliability_v4.map((b) => (
                    <circle
                      key={`v4-${b.bin_label}`}
                      cx={42 + (b.pred_mean_pct / 100) * 316}
                      cy={188 - (b.actual_pct / 100) * 170}
                      r={4.5}
                      fill="var(--brand)"
                    >
                      <title>{`v4 ${b.bin_label} (n=${b.count}): Pred ${b.pred_mean_pct}% vs Actual ${b.actual_pct}%`}</title>
                    </circle>
                  ))}
                </svg>
              </div>
            </div>
          )}

          <div className="grid g2">
            <div className="card">
              <div className="card-title">Calibration Waterfall: Why v2 &amp; v4 ML Beat v1</div>
              <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                {[
                  { label: "1. Stock-only floor (no incoming POs)", pct: data.stock_only_pct, color: "#7a9e7a" },
                  { label: "2. v1 Naive (trusted promised_date; missed approval & age hazard)", pct: data.v1_naive_pct, color: "#d49b2a" },
                  { label: "3. v2 Calibrated (empirical vendor/lane CDF + age decay + yield)", pct: data.v2_calibrated_pct, color: "#6e6c68" },
                  { label: "4. v4 ML Survival (walk-forward HGB + Logistic + KM, 30 signals)", pct: data.v3_ml_pct, color: "var(--brand)" },
                  {
                    label: preset === "nov" ? "5. Actual Built (matched to Nov plan)" : "5. Actual Built so far (Dec 1–14 matched)",
                    pct: preset === "nov" ? data.actual_matched_pct : data.window_actual_matched_pct,
                    color: "var(--ok)",
                  },
                  { label: "6. Ex-post physical supply ceiling (all QC passed in window)", pct: data.ex_post_supply_ceiling_pct, color: "#444" },
                ].map((bar) => (
                  <div key={bar.label}>
                    <div style={{ display: "flex", justifyContent: "space-between", fontSize: 13, marginBottom: 4 }}>
                      <span>{bar.label}</span>
                      <b className="num">{fmtPct(bar.pct)}</b>
                    </div>
                    <div style={{ height: 10, borderRadius: 999, background: "var(--s2)", overflow: "hidden" }}>
                      <div style={{ width: `${Math.min(100, bar.pct)}%`, height: "100%", background: bar.color }} />
                    </div>
                  </div>
                ))}
              </div>
              <div style={{ marginTop: 14, fontSize: 13, color: "var(--muted)" }}>
                Exact-day schedule adherence: model predicted <b>{fmtPct(data.v2_exact_day_pred_pct)}</b> vs actual{" "}
                <b>{fmtPct(data.actual_exact_day_pct)}</b> (shop floor runs burst catch-up up to 1,490u/day once kits clear QC).
              </div>
            </div>

            <div className="card">
              <div className="card-title">
                v4 ML Diagnostics &amp; Feature Importance ({fmtNum(data.ml_metrics?.training_samples || 0)} pre-cutoff rows)
              </div>
              <div style={{ fontSize: 12.5, color: "var(--muted)", marginBottom: 10 }}>
                Walk-forward validation (<span className="mono">&lt; {data.as_of_date}</span>) · Val Brier:{" "}
                <b className="mono">{data.ml_metrics?.val_brier ?? data.ml_metrics?.train_brier ?? "—"}</b> · Val LogLoss:{" "}
                <b className="mono">{data.ml_metrics?.val_logloss ?? "—"}</b> · Val AUC:{" "}
                <b className="mono">{data.ml_metrics?.val_auc ?? "—"}</b>
              </div>
              <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                {(data.ml_metrics?.feature_importances || []).slice(0, 7).map((fi) => (
                  <div key={fi.feature}>
                    <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12.5, marginBottom: 3 }}>
                      <span>{fi.label}</span>
                      <b className="num">{fi.weight_pct.toFixed(1)}%</b>
                    </div>
                    <div style={{ height: 7, borderRadius: 999, background: "var(--s2)", overflow: "hidden" }}>
                      <div style={{ width: `${Math.min(100, fi.weight_pct * 2)}%`, height: "100%", background: "var(--brand)" }} />
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>

          <div className="grid g2">
            <div className="card">
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
                <div className="card-title" style={{ margin: 0 }}>
                  Order-FG Scatter: v4 ML Predicted vs Actual Built (Units)
                </div>
                {hoveredItem && (
                  <span className="badge badge-brand mono">
                    {hoveredItem.so_id} · Pred {fmtNum(hoveredItem.v3_ml_pred_qty, 0)}u · Act {fmtNum(hoveredItem.actual_built_qty, 0)}u
                  </span>
                )}
              </div>
              <svg viewBox="0 0 380 240" style={{ width: "100%", height: "auto", background: "var(--s2)", borderRadius: 10 }}>
                <line x1={42} y1={20} x2={42} y2={205} stroke="var(--hair)" />
                <line x1={42} y1={205} x2={360} y2={205} stroke="var(--hair)" />
                <line x1={42} y1={205} x2={355} y2={20} stroke="var(--muted)" strokeDasharray="4 4" strokeWidth={1.2} />
                <text x={200} y={228} textAnchor="middle" fontSize="10" fill="var(--muted)">
                  v4 ML Predicted Units (max {fmtNum(maxScatterQty, 0)})
                </text>
                <text x={14} y={115} textAnchor="middle" fontSize="10" fill="var(--muted)" transform="rotate(-90 14 115)">
                  Actual Built
                </text>
                {data.comparisons.map((c, idx) => {
                  const x = 42 + (c.v3_ml_pred_qty / maxScatterQty) * 310;
                  const y = 205 - (c.actual_built_qty / maxScatterQty) * 180;
                  const active = hoverIdx === idx;
                  return (
                    <circle
                      key={`${c.so_id}-${c.fg_code}`}
                      cx={x}
                      cy={y}
                      r={active ? 6 : 4}
                      fill={Math.abs(c.error_v3_units) <= 50 ? "var(--ok)" : "var(--brand)"}
                      fillOpacity={active ? 1 : 0.78}
                      stroke={active ? "var(--ink)" : "none"}
                      strokeWidth={1.5}
                      style={{ cursor: "pointer" }}
                      onMouseEnter={() => setHoverIdx(idx)}
                      onMouseLeave={() => setHoverIdx(null)}
                    >
                      <title>{`${c.so_id} (${c.fg_code}): Planned ${c.planned_qty}u · v4 ML ${c.v3_ml_pred_qty}u · Actual ${c.actual_built_qty}u`}</title>
                    </circle>
                  );
                })}
              </svg>
            </div>

            <div className="card">
              <div className="card-title">
                Unplanned / Spillover Builds in {data.month} ({data.spillover_items.length} order-FGs, {fmtNum(data.actual_spillover_qty)}u)
              </div>
              <div style={{ fontSize: 13, color: "var(--muted)", marginBottom: 8 }}>
                Units built during {data.month} for prior-month orders not on {data.month}&apos;s plan—separated so raw totals don&apos;t flatter plan accuracy.
              </div>
              <div className="table-wrap" style={{ maxHeight: 225, overflowY: "auto" }}>
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Order</th>
                      <th>Customer</th>
                      <th>FG</th>
                      <th className="text-right">Built Qty</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.spillover_items.map((sp) => (
                      <tr key={`${sp.so_id}-${sp.fg_code}`}>
                        <td className="mono">{sp.so_id}</td>
                        <td>{sp.customer_name}</td>
                        <td className="mono">{sp.fg_code}</td>
                        <td className="text-right num">{fmtNum(sp.built_qty)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>

          <div className="card">
            <div className="card-title">
              Order &amp; Product Residual Attribution ({data.comparisons.length} planned order-FGs, sorted by |error|)
            </div>
            <div className="table-wrap" style={{ maxHeight: 420, overflowY: "auto" }}>
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Order / FG</th>
                    <th>Customer</th>
                    <th className="text-right">Planned</th>
                    <th className="text-right">Stock</th>
                    <th className="text-right">v1</th>
                    <th className="text-right">v2</th>
                    <th className="text-right">v4 ML</th>
                    <th className="text-right">Actual</th>
                    <th className="text-right">Err (v4)</th>
                    <th>Attribution</th>
                  </tr>
                </thead>
                <tbody>
                  {data.comparisons.map((c) => (
                    <tr key={`${c.so_id}-${c.fg_code}`}>
                      <td>
                        <div className="mono" style={{ fontWeight: 600 }}>
                          {c.so_id} · {c.fg_code}
                        </div>
                        <div style={{ fontSize: 12, color: "var(--muted)" }}>{c.fg_name}</div>
                      </td>
                      <td>{c.customer_name}</td>
                      <td className="text-right num">{fmtNum(c.planned_qty)}</td>
                      <td className="text-right num">{fmtNum(c.stock_only_qty)}</td>
                      <td className="text-right num">{fmtNum(c.v1_naive_pred_qty)}</td>
                      <td className="text-right num">{fmtNum(c.v2_calibrated_pred_qty)}</td>
                      <td className="text-right num" style={{ fontWeight: 600 }}>{fmtNum(c.v3_ml_pred_qty)}</td>
                      <td className="text-right num" style={{ fontWeight: 700, color: "var(--ok)" }}>
                        {fmtNum(c.actual_built_qty)}
                      </td>
                      <td
                        className="text-right num"
                        style={{ color: c.error_v3_units >= 0 ? "var(--ok)" : "var(--danger)", fontWeight: 600 }}
                      >
                        {c.error_v3_units >= 0 ? "+" : ""}
                        {fmtNum(c.error_v3_units)}
                      </td>
                      <td style={{ fontSize: 12.5, color: "var(--muted)" }}>{c.attribution}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
