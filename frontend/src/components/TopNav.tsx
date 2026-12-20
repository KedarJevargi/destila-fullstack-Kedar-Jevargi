import { useEffect, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  BarChart3,
  CheckSquare,
  GitBranch,
  Inbox,
  Sliders,
  SlidersHorizontal,
} from "lucide-react";
import { monthLabel } from "../api/client";
import type { TabKey } from "../types";

interface Props {
  activeTab: TabKey;
  onSelectTab: (tab: TabKey) => void;
  asOfDate: string;
  onChangeAsOfDate: (dt: string) => void;
  month: string;
  onChangeMonth: (m: string) => void;
  horizon: string;
  onChangeHorizon: (h: string) => void;
  reconcileStock: boolean;
  onToggleReconcileStock: () => void;
  includeCancelled: boolean;
  onToggleIncludeCancelled: () => void;
  useMl: boolean;
  onToggleUseMl: () => void;
  availableMonths: string[];
  dqCount: number;
}

const TABS: { key: TabKey; label: string; icon: typeof Activity }[] = [
  { key: "command", label: "Month Command", icon: Activity },
  { key: "explore", label: "Drill-Down", icon: GitBranch },
  { key: "chase", label: "Chase List", icon: CheckSquare },
  { key: "what-if", label: "What-If", icon: Sliders },
  { key: "backtest", label: "Back-test", icon: BarChart3 },
  { key: "data-health", label: "Data Health", icon: AlertTriangle },
  { key: "inbox", label: "Value Chain Inbox", icon: Inbox },
];

const AS_OF_PRESETS = [
  { date: "2026-12-15", label: "15 Dec (Today)" },
  { date: "2026-12-01", label: "1 Dec" },
  { date: "2026-11-01", label: "1 Nov (Back-test)" },
];

export function TopNav({
  activeTab,
  onSelectTab,
  asOfDate,
  onChangeAsOfDate,
  month,
  onChangeMonth,
  horizon,
  onChangeHorizon,
  reconcileStock,
  onToggleReconcileStock,
  includeCancelled,
  onToggleIncludeCancelled,
  useMl,
  onToggleUseMl,
  availableMonths,
  dqCount,
}: Props) {
  const [settingsOpen, setSettingsOpen] = useState(false);
  const popRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const onDocClick = (e: MouseEvent) => {
      if (popRef.current && !popRef.current.contains(e.target as Node)) {
        setSettingsOpen(false);
      }
    };
    document.addEventListener("mousedown", onDocClick);
    return () => document.removeEventListener("mousedown", onDocClick);
  }, []);

  const showScoreContext =
    activeTab === "command" || activeTab === "explore" || activeTab === "chase" || activeTab === "what-if";

  const customSettingsCount =
    (horizon !== "within_month" ? 1 : 0) +
    (!reconcileStock ? 1 : 0) +
    (includeCancelled ? 1 : 0) +
    (!useMl ? 1 : 0);

  return (
    <header className="topbar">
      <div className="topbar-inner">
        <div className="brand">
          <span className="brand-dot" />
          <span>Destila</span>
          <span className="brand-sub">· Plan Readiness</span>
        </div>

        <nav className="nav-tabs" aria-label="Primary navigation">
          {TABS.map((t) => {
            const Icon = t.icon;
            const active = activeTab === t.key;
            return (
              <button
                key={t.key}
                type="button"
                className={`nav-tab ${active ? "active" : ""}`}
                onClick={() => onSelectTab(t.key)}
              >
                <Icon size={15} />
                <span>{t.label}</span>
                {t.key === "data-health" && dqCount > 0 && <span className="nav-badge">{dqCount}</span>}
              </button>
            );
          })}
        </nav>
      </div>

      {showScoreContext && (
        <div className="context-bar">
          <div className="context-inner" style={{ justifyContent: "space-between" }}>
            <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: 14 }}>
              <div className="ctrl-group">
                <span className="ctrl-label">As-of Date</span>
                {AS_OF_PRESETS.map((p) => (
                  <button
                    key={p.date}
                    type="button"
                    className={`pill-btn ${asOfDate === p.date ? "brand-active" : ""}`}
                    onClick={() => {
                      onChangeAsOfDate(p.date);
                      if (p.date === "2026-11-01") onChangeMonth("2026-11");
                      else if (p.date === "2026-12-01") onChangeMonth("2026-12");
                    }}
                  >
                    {p.label}
                  </button>
                ))}
                <input
                  type="date"
                  className="ctrl-input mono"
                  value={asOfDate}
                  min="2026-10-01"
                  max="2026-12-31"
                  aria-label="Custom as-of date"
                  onChange={(e) => e.target.value && onChangeAsOfDate(e.target.value)}
                />
              </div>

              <div className="ctrl-group">
                <span className="ctrl-label">Plan Month</span>
                {(availableMonths.length ? availableMonths : ["2026-10", "2026-11", "2026-12", "2027-01"]).map(
                  (m) => (
                    <button
                      key={m}
                      type="button"
                      className={`pill-btn ${month === m ? "active" : ""}`}
                      onClick={() => onChangeMonth(m)}
                    >
                      {monthLabel(m)}
                    </button>
                  )
                )}
              </div>
            </div>

            <div className="popover-anchor" ref={popRef}>
              <button
                type="button"
                className={`btn btn-sm ${customSettingsCount > 0 ? "btn-primary" : ""}`}
                onClick={() => setSettingsOpen((o) => !o)}
              >
                <SlidersHorizontal size={13} />
                Model Settings {useMl ? "(ML v4)" : "(v2)"}
                {customSettingsCount > 0 && ` · ${customSettingsCount} modified`}
              </button>

              {settingsOpen && (
                <div className="popover-panel">
                  <div className="card-title" style={{ margin: 0 }}>
                    Engine &amp; Hygiene Controls
                  </div>

                  <div>
                    <div className="ctrl-label" style={{ marginBottom: 4 }}>
                      Forecasting Model
                    </div>
                    <div style={{ display: "flex", gap: 6 }}>
                      <button
                        type="button"
                        className={`pill-btn ${useMl ? "brand-active" : ""}`}
                        onClick={() => !useMl && onToggleUseMl()}
                      >
                        ML Survival (v4)
                      </button>
                      <button
                        type="button"
                        className={`pill-btn ${!useMl ? "active" : ""}`}
                        onClick={() => useMl && onToggleUseMl()}
                      >
                        Empirical (v2)
                      </button>
                    </div>
                  </div>

                  <div>
                    <div className="ctrl-label" style={{ marginBottom: 4 }}>
                      Completion Horizon
                    </div>
                    <select
                      className="ctrl-select"
                      style={{ width: "100%" }}
                      value={horizon}
                      onChange={(e) => onChangeHorizon(e.target.value)}
                    >
                      <option value="within_month">Within Month (Finish in month)</option>
                      <option value="on_planned_date">On Planned Date (Exact day)</option>
                    </select>
                  </div>

                  <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 13, cursor: "pointer" }}>
                    <input type="checkbox" checked={reconcileStock} onChange={onToggleReconcileStock} />
                    <span>Reconcile missing-snapshot RMs from QC ledger</span>
                  </label>

                  <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 13, cursor: "pointer" }}>
                    <input type="checkbox" checked={includeCancelled} onChange={onToggleIncludeCancelled} />
                    <span>Include cancelled orders (SO-113 · 300u)</span>
                  </label>
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </header>
  );
}
