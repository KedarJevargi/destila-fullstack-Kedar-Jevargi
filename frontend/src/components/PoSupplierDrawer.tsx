import { useEffect, useState } from "react";
import { X } from "lucide-react";
import { api, fmtNum, fmtPct } from "../api/client";
import type { PODetailResponse } from "../types";

interface Props {
  poId: string | null;
  asOfDate: string;
  targetDate?: string;
  onClose: () => void;
}

export function PoSupplierDrawer({ poId, asOfDate, targetDate, onClose }: Props) {
  const [data, setData] = useState<PODetailResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    if (poId) window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [poId, onClose]);

  useEffect(() => {
    if (!poId) {
      setData(null);
      return;
    }
    let cancelled = false;
    setError(null);
    api
      .poDetail(poId, asOfDate, targetDate)
      .then((res) => {
        if (!cancelled) setData(res);
      })
      .catch((err: Error) => {
        if (!cancelled) setError(err.message);
      });
    return () => {
      cancelled = true;
    };
  }, [poId, asOfDate, targetDate]);

  if (!poId) return null;

  return (
    <div className="drawer-backdrop" onClick={onClose}>
      <div className="drawer-panel" onClick={(e) => e.stopPropagation()}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 16 }}>
          <div>
            <div className="ctrl-label">PO &amp; Supplier Dossier (as of {asOfDate})</div>
            <h2 style={{ margin: "2px 0 0", fontSize: 22 }}>{poId}</h2>
          </div>
          <button type="button" className="btn" onClick={onClose} aria-label="Close drawer">
            <X size={16} /> Close (Esc)
          </button>
        </div>

        {error && <div className="callout-warn">{error}</div>}
        {!data && !error && <div className="skeleton-box" />}

        {data && (
          <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
            <div className="grid g2">
              <div className="card" style={{ padding: 14 }}>
                <div className="card-title">Purchase Order Timeline</div>
                <div>
                  Status:{" "}
                  <span className={`badge ${data.status === "approved" ? "badge-ok" : "badge-danger"}`}>
                    {data.status}
                  </span>{" "}
                  <span className="badge badge-neutral">{data.age_days}d age</span>
                </div>
                <div style={{ marginTop: 8, fontSize: 13 }}>
                  Order: <b className="mono">{data.so_id}</b> · Buyer: <b>{data.buyer_name}</b>
                </div>
                <div style={{ marginTop: 8, display: "flex", flexDirection: "column", gap: 4, fontSize: 12.5 }}>
                  <div>
                    <span className="ctrl-label">1. Created:</span>{" "}
                    <span className="mono">{data.created_at}</span>
                  </div>
                  <div>
                    <span className="ctrl-label">2. Approved:</span>{" "}
                    <span className="mono">{data.approved_at || "Awaiting approval"}</span>
                  </div>
                  <div>
                    <span className="ctrl-label">3. Billing:</span> {data.currency}
                  </div>
                </div>
              </div>

              <div className="card" style={{ padding: 14 }}>
                <div className="card-title">Supplier Reliability (&lt; {asOfDate})</div>
                <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                  <span style={{ fontWeight: 700, fontSize: 15 }}>{data.vendor.name}</span>
                  {data.vendor.drift_status && data.vendor.drift_status !== "Stable" && (
                    <span
                      className={`badge ${
                        data.vendor.drift_status === "Improving" ? "badge-ok" : "badge-danger"
                      }`}
                    >
                      {data.vendor.drift_status}
                      {data.vendor.drift_status === "Quality Drift" && data.vendor.drift_rej_delta_pp
                        ? ` (${data.vendor.drift_rej_delta_pp > 0 ? "+" : ""}${data.vendor.drift_rej_delta_pp.toFixed(2)}pp rej)`
                        : data.vendor.drift_delta_days
                          ? ` (${data.vendor.drift_delta_days > 0 ? "+" : ""}${data.vendor.drift_delta_days}d)`
                          : ""}
                    </span>
                  )}
                </div>
                <div style={{ fontSize: 12.5, color: "var(--muted)", margin: "4px 0 10px" }}>
                  {data.vendor.country} · {data.vendor.lane}
                </div>
                <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                  <span className="badge badge-neutral">
                    Med Cycle: {data.vendor.historical_median_cycle_days}d
                  </span>
                  <span className="badge badge-warn">
                    Late vs Promised: {fmtPct(data.vendor.historical_late_pct)}
                  </span>
                  <span className="badge badge-ok">
                    IQC Yield: {data.vendor.historical_yield_pct.toFixed(1)}%
                  </span>
                </div>
              </div>
            </div>

            {data.lines.map((ln) => (
              <div key={ln.po_line_id} className="card" style={{ padding: 14 }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: 8 }}>
                  <div>
                    <div className="mono" style={{ fontWeight: 700 }}>
                      {ln.po_line_id} · {ln.rm_code}
                    </div>
                    <div style={{ fontSize: 13.5, color: "var(--muted)" }}>{ln.rm_name}</div>
                  </div>
                  <span className={`badge ${ln.open_qty > 0 ? "badge-brand" : "badge-ok"}`}>
                    Open: {fmtNum(ln.open_qty)} / {fmtNum(ln.qty_ordered)}
                  </span>
                </div>

                <div style={{ fontSize: 12.5, marginTop: 8, color: "var(--muted)" }}>
                  Promised: <span className="mono">{ln.promised_date}</span>
                  {ln.promised_before_approved && (
                    <span className="badge badge-warn" style={{ marginLeft: 8 }}>
                      Promised &lt; Approved
                    </span>
                  )}
                  {" · "}Received: <b>{fmtNum(ln.qty_received_as_of)}</b> · QC Passed:{" "}
                  <b>{fmtNum(ln.qty_passed_as_of)}</b> · Rejected: <b>{fmtNum(ln.qty_rejected_as_of)}</b>
                </div>

                {ln.ml_arrival_prob_pct !== undefined && ln.open_qty > 0 && (
                  <div style={{ marginTop: 12, padding: 10, borderRadius: 10, background: "var(--s2)" }}>
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 6 }}>
                      <span className="ctrl-label">
                        ML Arrival Odds by {ln.ml_target_date}
                      </span>
                      <span
                        className={`badge ${
                          ln.ml_arrival_prob_pct >= 70
                            ? "badge-ok"
                            : ln.ml_arrival_prob_pct >= 40
                              ? "badge-warn"
                              : "badge-danger"
                        }`}
                      >
                        {ln.ml_arrival_prob_pct.toFixed(1)}%
                      </span>
                    </div>
                    {ln.ml_drivers && ln.ml_drivers.length > 0 && (
                      <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                        {ln.ml_drivers.map((drv) => (
                          <div
                            key={drv.feature}
                            style={{
                              display: "flex",
                              justifyContent: "space-between",
                              fontSize: 12,
                              alignItems: "center",
                            }}
                          >
                            <span>
                              {drv.label} (<b className="mono">{drv.value_display}</b>)
                            </span>
                            <span
                              className="num"
                              style={{
                                fontWeight: 700,
                                color: drv.impact_pct >= 0 ? "var(--ok)" : "var(--danger)",
                              }}
                            >
                              {drv.impact_pct >= 0 ? "+" : ""}
                              {drv.impact_pct.toFixed(1)} pp
                            </span>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                )}

                {ln.receipts.length > 0 && (
                  <table className="data-table" style={{ marginTop: 10 }}>
                    <thead>
                      <tr>
                        <th>Receipt</th>
                        <th>Gate</th>
                        <th>GRN</th>
                        <th className="text-right">Qty</th>
                        <th>IQC</th>
                      </tr>
                    </thead>
                    <tbody>
                      {ln.receipts.map((r) => (
                        <tr key={r.receipt_id}>
                          <td className="mono">{r.receipt_id}</td>
                          <td className="mono">{r.gate_date || "—"}</td>
                          <td className="mono">{r.grn_date}</td>
                          <td className="text-right num">{fmtNum(r.qty)}</td>
                          <td>
                            <span className={`badge ${r.qc_status === "Checked" ? "badge-ok" : "badge-warn"}`}>
                              {r.qc_status}
                            </span>
                            {r.qc_status === "Checked" && (
                              <span style={{ marginLeft: 6, fontSize: 12 }} className="num">
                                ({fmtNum(r.qty_passed)} pass / {fmtNum(r.qty_rejected)} rej)
                              </span>
                            )}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
