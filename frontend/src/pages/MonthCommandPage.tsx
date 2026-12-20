import { Activity, AlertTriangle, ArrowRight, Layers, PlayCircle, TrendingDown } from "lucide-react";
import { fmtINR, fmtNum, fmtPct, monthLabel } from "../api/client";
import { DailySpreadChart } from "../components/DailySpreadChart";
import type { ChaseAction, MonthScoreResponse, WhatIfPreset } from "../types";

export interface TrajectoryItem {
  month: string;
  readiness_units_pct: number;
  planned_qty: number;
  expected_buildable_qty: number;
  value_at_risk: number;
}

interface Props {
  score: MonthScoreResponse | null;
  loading: boolean;
  trajectory: TrajectoryItem[];
  onSelectMonth: (month: string) => void;
  onDrillDay: (buildDate: string) => void;
  onDrillOrder: (soId: string) => void;
  onOpenChase: () => void;
  onOpenDataHealth: () => void;
  onSimulateAction: (action: ChaseAction) => void;
  onSimulatePreset: (preset: WhatIfPreset) => void;
}

export function MonthCommandPage({
  score,
  loading,
  trajectory,
  onSelectMonth,
  onDrillDay,
  onDrillOrder,
  onOpenChase,
  onOpenDataHealth,
  onSimulateAction,
  onSimulatePreset,
}: Props) {
  if (loading && !score) {
    return (
      <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
        <div className="skeleton-box" style={{ height: 150 }} />
        <div className="grid g4">
          <div className="skeleton-box" />
          <div className="skeleton-box" />
          <div className="skeleton-box" />
          <div className="skeleton-box" />
        </div>
        <div className="skeleton-box" style={{ height: 220 }} />
      </div>
    );
  }
  if (!score) return null;

  const builtPct = score.planned_qty > 0 ? (score.actual_built_qty / score.planned_qty) * 100 : 0;
  const stockPct = score.planned_qty > 0 ? (score.confirmed_stock_qty / score.planned_qty) * 100 : 0;
  const supPct = score.planned_qty > 0 ? (score.expected_supply_qty / score.planned_qty) * 100 : 0;
  const riskPct = score.planned_qty > 0 ? (score.at_risk_qty / score.planned_qty) * 100 : 0;
  const mc = score.monte_carlo;
  const isMl = score.model_mode === "ml_v4" || score.model_mode === "ml_v3";

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
      {trajectory.length > 0 && (
        <div className="grid g4" style={{ gap: 10 }}>
          {trajectory.map((t) => {
            const active = t.month === score.month;
            return (
              <button
                key={t.month}
                type="button"
                onClick={() => onSelectMonth(t.month)}
                className="card clickable"
                style={{
                  textAlign: "left",
                  padding: "10px 14px",
                  border: active ? "2px solid var(--brand)" : "1px solid var(--hair)",
                  background: active ? "var(--brand-soft)" : "var(--s1)",
                }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                  <span style={{ fontSize: 12.5, fontWeight: 700, color: active ? "var(--brand-h)" : "var(--ink)" }}>
                    {monthLabel(t.month)}
                  </span>
                  <span className="num" style={{ fontSize: 16, fontWeight: 800, color: active ? "var(--brand-h)" : "var(--ink)" }}>
                    {fmtPct(t.readiness_units_pct)}
                  </span>
                </div>
                <div style={{ height: 5, borderRadius: 999, background: "var(--s3)", margin: "6px 0", overflow: "hidden" }}>
                  <div
                    style={{
                      width: `${Math.min(100, t.readiness_units_pct)}%`,
                      height: "100%",
                      background: t.readiness_units_pct >= 80 ? "var(--ok)" : t.readiness_units_pct >= 55 ? "#D49B2A" : "var(--brand)",
                    }}
                  />
                </div>
                <div className="num" style={{ fontSize: 11.5, color: "var(--muted)" }}>
                  {fmtNum(t.expected_buildable_qty)}/{fmtNum(t.planned_qty)}u · Risk {fmtINR(t.value_at_risk)}
                </div>
              </button>
            );
          })}
        </div>
      )}

      <div className="hero-banner" style={{ opacity: loading ? 0.88 : 1, transition: "opacity 0.15s" }}>
        <div style={{ maxWidth: 820 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap", fontSize: 12, textTransform: "uppercase", letterSpacing: "0.08em", color: "var(--tan)", fontWeight: 700 }}>
            <span>
              {monthLabel(score.month)} · As of {score.as_of_date} ·{" "}
              {score.horizon === "within_month" ? "Within-Month Completion" : "On-Planned-Date Adherence"}
            </span>
            <span
              style={{
                background: isMl ? "rgba(218,108,58,0.22)" : "rgba(255,255,255,0.12)",
                color: "#fff",
                padding: "2px 8px",
                borderRadius: 999,
                fontSize: 10.5,
                letterSpacing: "0.04em",
              }}
            >
              {isMl ? "ML Survival (v4)" : "Empirical Hazard (v2)"}
            </span>
          </div>
          <h1>
            {fmtPct(score.readiness_units_pct)} of {monthLabel(score.month)} plan expected to build ({fmtINR(score.expected_value)} of{" "}
            {fmtINR(score.planned_value)})
          </h1>
          <p>
            <b>{fmtNum(score.actual_built_qty + score.confirmed_stock_qty)}</b> units are already built or kit-ready in stores;{" "}
            <b>{fmtNum(score.expected_supply_qty)}</b> more expected via PO/IQC;{" "}
            <b style={{ color: "#f6b593" }}>{fmtNum(score.at_risk_qty)} units ({fmtINR(score.value_at_risk)})</b> remain at risk.
          </p>
        </div>

        <div style={{ textAlign: "right" }}>
          <div style={{ fontSize: 11, textTransform: "uppercase", letterSpacing: "0.08em", color: "#a8a6a2" }}>
            Plan Readiness Score
          </div>
          <div className="hero-score-big num">{fmtPct(score.readiness_units_pct)}</div>
          <div style={{ fontSize: 12.5, color: "#cfcdc9", marginTop: 4 }} className="num">
            Value-weighted: {fmtPct(score.readiness_value_pct)}
          </div>
          {mc && (
            <div style={{ fontSize: 11.5, color: "var(--tan)", marginTop: 3 }} className="num">
              80% CI: {fmtPct(mc.p10_readiness_units_pct)} – {fmtPct(mc.p90_readiness_units_pct)}
            </div>
          )}
        </div>
      </div>

      {(score.cancelled_excluded_qty > 0 || score.unpriced_lines_count > 0 || score.ledger_reconciled_lines_count > 0) && (
        <div className="callout-warn" style={{ display: "flex", flexWrap: "wrap", alignItems: "center", justifyContent: "space-between", gap: 10 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
            <AlertTriangle size={16} />
            <span>
              <b>Data Integrity Guardrails Active:</b>{" "}
              {score.cancelled_excluded_qty > 0 && (
                <span>Excluded {fmtNum(score.cancelled_excluded_qty)} cancelled units (SO-113). </span>
              )}
              {score.unpriced_lines_count > 0 && (
                <span>{score.unpriced_lines_count} plan lines have no SO unit price (SO-128 / CH-60-BB). </span>
              )}
              {score.ledger_reconciled_lines_count > 0 && (
                <span>
                  {score.ledger_reconciled_lines_count} plan lines use QC-ledger stock for RMs missing from{" "}
                  <span className="mono">inventory_snapshots</span>.
                </span>
              )}
            </span>
          </div>
          <button type="button" className="btn btn-sm" onClick={onOpenDataHealth}>
            Inspect Data Health <ArrowRight size={13} />
          </button>
        </div>
      )}

      <div className="grid g4">
        <div className="card">
          <div className="card-title">1. Plan Readiness (Units)</div>
          <div className="kpi-val num">{fmtPct(score.readiness_units_pct)}</div>
          <div className="kpi-sub num">
            {fmtNum(score.expected_buildable_qty)} / {fmtNum(score.planned_qty)} units
          </div>
          <div className="stack-bar" title="Built | Stores Ready | Expected Supply | Blocked">
            <div style={{ width: `${builtPct}%`, background: "#2b5e2b" }} />
            <div style={{ width: `${stockPct}%`, background: "var(--ok)" }} />
            <div style={{ width: `${supPct}%`, background: "#D49B2A" }} />
            <div style={{ width: `${riskPct}%`, background: "var(--brand)" }} />
          </div>
          {mc && (
            <div className="kpi-sub num" style={{ marginTop: 6, fontSize: 11.5 }}>
              Monte Carlo P10/P50/P90:{" "}
              <b>
                {fmtPct(mc.p10_readiness_units_pct)} / {fmtPct(mc.p50_readiness_units_pct)} / {fmtPct(mc.p90_readiness_units_pct)}
              </b>
            </div>
          )}
        </div>

        <div className="card">
          <div className="card-title">2. Value at Risk</div>
          <div className="kpi-val num" style={{ color: "var(--brand-h)" }}>
            {fmtINR(score.value_at_risk)}
          </div>
          <div className="kpi-sub num">
            Out of {fmtINR(score.planned_value)} planned ({fmtPct(100 - score.readiness_value_pct)} at risk)
          </div>
          {mc && (
            <div className="kpi-sub num" style={{ fontSize: 11.5 }}>
              VaR 80% range: <b>{fmtINR(mc.p10_var_inr)}</b> – <b>{fmtINR(mc.p90_var_inr)}</b> ({mc.n_simulations} runs)
            </div>
          )}
          {score.after_due_date_planned_value > 0 && (
            <div className="kpi-sub" style={{ color: "var(--warn)", fontSize: 11.5 }}>
              {fmtINR(score.after_due_date_planned_value)} scheduled past customer due date
            </div>
          )}
        </div>

        <div className="card">
          <div className="card-title">3. Supply Breakdown</div>
          <div className="kpi-val num">{fmtNum(score.actual_built_qty + score.confirmed_stock_qty)}u</div>
          <div className="kpi-sub num">
            Built: <b>{fmtNum(score.actual_built_qty)}</b> · In stores: <b>{fmtNum(score.confirmed_stock_qty)}</b>
          </div>
          <div className="kpi-sub num">
            Expected PO/IQC lift: <b>+{fmtNum(score.expected_supply_qty)}u</b>
          </div>
        </div>

        <div className="card">
          <div className="card-title">4. Anchor &amp; Model</div>
          <div className="kpi-val num" style={{ fontSize: 22 }}>
            {score.snapshot_anchor_date || "Ledger Only"}
          </div>
          <div className="kpi-sub">
            Rolled forward to <span className="mono">{score.as_of_date}</span>
          </div>
          <div className="kpi-sub" style={{ display: "flex", gap: 6, flexWrap: "wrap", marginTop: 4 }}>
            <span className="badge badge-neutral">{score.reconcile_missing_snapshots ? "Reconciled" : "Strict"}</span>
            <span className={`badge ${isMl ? "badge-brand" : "badge-neutral"}`}>
              {isMl ? `ML v4 (${fmtNum(score.ml_metrics?.training_samples || 0)} rows)` : "Empirical v2"}
            </span>
          </div>
        </div>
      </div>

      {score.drift_alerts && score.drift_alerts.length > 0 && (
        <div className="card" style={{ padding: "12px 16px" }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8, flexWrap: "wrap", gap: 8 }}>
            <div className="card-title" style={{ margin: 0, display: "flex", alignItems: "center", gap: 6 }}>
              <TrendingDown size={15} color="var(--brand)" />
              Early-Warning Supplier Drift Detector (Trailing 30d vs Prior Baseline)
            </div>
            <span style={{ fontSize: 12, color: "var(--muted)" }}>
              {score.drift_alerts.length} supplier(s) showing significant lead-time slowdown or IQC quality drop
            </span>
          </div>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(240px, 1fr))", gap: 10 }}>
            {score.drift_alerts.map((d) => (
              <div
                key={d.vendor_id}
                style={{
                  border: "1px solid var(--hair)",
                  background: d.status === "Quality Drift" ? "var(--danger-soft)" : "var(--warn-soft)",
                  borderRadius: 10,
                  padding: "9px 12px",
                }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6 }}>
                  <span style={{ fontWeight: 700, fontSize: 13 }}>{d.vendor_name}</span>
                  <span className={`badge ${d.status === "Quality Drift" ? "badge-danger" : "badge-warn"}`}>
                    {d.status}
                  </span>
                </div>
                <div style={{ fontSize: 12, color: "var(--muted)", marginTop: 3 }}>
                  {d.lane} · {d.active_open_pos} open PO(s)
                </div>
                <div className="num" style={{ fontSize: 12.5, marginTop: 4, fontWeight: 600 }}>
                  {d.lead_time_delta_days >= 3
                    ? `Cycle ${d.baseline_median_days}d → ${d.recent_median_days}d (+${d.lead_time_delta_days}d)`
                    : `IQC Rej ${d.baseline_rej_pct}% → ${d.recent_rej_pct}% (+${d.rej_delta_pp}pp)`}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      <div className="card">
        <div className="card-title">Daily Plan Spread &amp; Readiness (Click Any Day to Drill Down)</div>
        <DailySpreadChart days={score.days} onSelectDay={onDrillDay} />
      </div>

      <div className="grid g2">
        <div className="card">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 10 }}>
            <div className="card-title" style={{ margin: 0 }}>
              What To Chase First (Top 5 Leverage Actions)
            </div>
            <button type="button" className="btn btn-sm" onClick={onOpenChase}>
              Full Chase List <ArrowRight size={13} />
            </button>
          </div>
          <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            {score.top_chase_actions.map((a, idx) => (
              <div
                key={a.action_id}
                style={{
                  border: "1px solid var(--hair)",
                  borderRadius: 10,
                  padding: "10px 12px",
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "center",
                  gap: 12,
                }}
              >
                <div style={{ minWidth: 0 }}>
                  <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                    <span className="mono" style={{ fontWeight: 700, color: "var(--brand-h)" }}>
                      #{idx + 1}
                    </span>
                    <span style={{ fontWeight: 600 }}>{a.title}</span>
                    <span className={`badge ${a.severity === "Critical" ? "badge-danger" : "badge-warn"}`}>
                      {a.severity}
                    </span>
                  </div>
                  <div style={{ fontSize: 12.5, color: "var(--muted)", marginTop: 3 }}>
                    Owner: <b>{a.owner_name}</b> ({a.owner_role}) · Need by <span className="mono">{a.earliest_build_date}</span>
                    {a.co_blockers_count > 0 && ` · +${a.co_blockers_count} co-blocker(s)`}
                  </div>
                </div>
                <div style={{ textAlign: "right", flexShrink: 0 }}>
                  <div className="num" style={{ fontWeight: 700, color: "var(--ok)" }}>
                    {a.standalone_unlock_value_inr > 0
                      ? `+${fmtINR(a.standalone_unlock_value_inr)}`
                      : `Exposes ${fmtINR(a.exposed_value_inr)}`}
                  </div>
                  <div style={{ marginTop: 4 }}>
                    <button type="button" className="btn btn-sm" onClick={() => onSimulateAction(a)}>
                      <PlayCircle size={12} /> What-If
                    </button>
                  </div>
                </div>
              </div>
            ))}
          </div>

          {score.top_bundles && score.top_bundles.length > 0 && (
            <div style={{ marginTop: 14, paddingTop: 12, borderTop: "1px solid var(--hair)" }}>
              <div className="card-title" style={{ display: "flex", alignItems: "center", gap: 6, marginBottom: 8 }}>
                <Layers size={14} color="var(--brand)" />
                Multi-Part Kit Bundles (Co-Blocker Joint Unlocks)
              </div>
              <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                {score.top_bundles.slice(0, 2).map((b) => (
                  <div
                    key={b.bundle_id}
                    style={{
                      background: "var(--s2)",
                      borderRadius: 10,
                      padding: "9px 12px",
                      display: "flex",
                      justifyContent: "space-between",
                      alignItems: "center",
                      gap: 10,
                    }}
                  >
                    <div style={{ minWidth: 0 }}>
                      <div style={{ fontWeight: 600, fontSize: 13 }}>{b.title}</div>
                      <div style={{ fontSize: 12, color: "var(--muted)" }}>
                        {b.customer_name} · Owners: {b.owners.join(", ")}
                      </div>
                    </div>
                    <div style={{ textAlign: "right", flexShrink: 0 }}>
                      <div className="num" style={{ fontWeight: 700, color: "var(--ok)", fontSize: 13 }}>
                        +{fmtINR(b.bundle_unlock_value_inr)} ({fmtNum(b.bundle_unlock_units, 0)}u)
                      </div>
                      <button
                        type="button"
                        className="btn btn-sm btn-primary"
                        style={{ marginTop: 4 }}
                        onClick={() => onSimulatePreset(b.what_if_preset)}
                      >
                        <PlayCircle size={12} /> Simulate Bundle
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>

        <div className="card">
          <div className="card-title">Where Risk Sits by Bottleneck Stage &amp; Top Orders</div>
          <div style={{ display: "flex", flexDirection: "column", gap: 8, marginBottom: 14 }}>
            {score.stage_breakdown.map((sb) => (
              <div
                key={sb.stage}
                style={{
                  display: "grid",
                  gridTemplateColumns: "1fr auto auto",
                  gap: 12,
                  alignItems: "center",
                  padding: "6px 0",
                  borderBottom: "1px solid var(--s3)",
                }}
              >
                <div>
                  <span style={{ fontWeight: 600 }}>{sb.stage}</span>{" "}
                  <span style={{ fontSize: 12, color: "var(--muted)" }}>({sb.lines_count} lines)</span>
                </div>
                <div className="num" style={{ color: "var(--muted)", fontSize: 13 }}>
                  {fmtNum(sb.at_risk_units)}u short
                </div>
                <div className="num" style={{ fontWeight: 700, color: "var(--brand-h)" }}>
                  {fmtINR(sb.value_at_risk)}
                </div>
              </div>
            ))}
          </div>

          <div className="card-title" style={{ marginTop: 14, display: "flex", alignItems: "center", gap: 6 }}>
            <Activity size={13} />
            Top At-Risk Sales Orders (Click to Drill Down)
          </div>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Order</th>
                  <th>Customer</th>
                  <th className="text-right">Score</th>
                  <th className="text-right">P(Full Ship)</th>
                  <th className="text-right">Value at Risk</th>
                </tr>
              </thead>
              <tbody>
                {score.orders.slice(0, 6).map((o) => (
                  <tr key={o.so_id} className="clickable" onClick={() => onDrillOrder(o.so_id)}>
                    <td className="mono" style={{ fontWeight: 600 }}>
                      {o.so_id}
                    </td>
                    <td>{o.customer_name}</td>
                    <td className="text-right num">
                      <span
                        className={`badge ${
                          o.readiness_units_pct >= 80
                            ? "badge-ok"
                            : o.readiness_units_pct >= 45
                              ? "badge-warn"
                              : "badge-danger"
                        }`}
                      >
                        {fmtPct(o.readiness_units_pct)}
                      </span>
                    </td>
                    <td className="text-right num" style={{ fontSize: 12.5, color: "var(--muted)" }}>
                      {fmtPct(o.full_ship_prob_pct)}
                    </td>
                    <td className="text-right num" style={{ fontWeight: 600 }}>
                      {fmtINR(o.value_at_risk)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
}
