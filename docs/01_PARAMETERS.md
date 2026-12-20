# Score Parameters (`01_PARAMETERS.md`)

## Core Definition: Plan Readiness Score

For any `as_of_date = T` and plan month `M` (under either **`within_month`** completion or **`on_planned_date`** adherence):

- Each plan line $i$ (`build_date`, `so_id`, `fg_code`, `planned_qty` $Q_i$, FG order price $P_i$) is decomposed into four additive, strictly bounded quantities:
  $$Q_i = q^{\text{actual\_built}}_i + q^{\text{confirmed\_stock}}_i + q^{\text{expected\_supply}}_i + q^{\text{at\_risk}}_i$$
- **Plan Readiness Score (Units)** $= \frac{\sum_i (q^{\text{actual\_built}}_i + q^{\text{confirmed\_stock}}_i + q^{\text{expected\_supply}}_i)}{\sum_i Q_i}$
- **Plan Readiness Score (Value)** $= \frac{\sum_i \hat{q}_i P_i}{\sum_i Q_i P_i}$, and **Value at Risk** $= \sum_i (Q_i - \hat{q}_i) P_i$.
- Every aggregate (Month, Day, Sales Order, Finished Good) is an exact sum of its underlying scored plan lines so numbers always agree across screens.

---

## Parameters Kept (With Data Rationale & Calculation)

### 1. Point-in-Time Reconciled Usable Stock (`point_in_time.py`)
- **What**: Available usable RM stock at start of day `T` per `(so_id, rm_code)` plus Kanban free stock.
- **Why**: `inventory_snapshots.csv` only records Mondays (`2026-10-05`–`2026-12-14`) plus `2026-12-15`, omits 3 RMs (`RM-MTB-75`, `RM-ICH-0001`, `RM-BKP-60`), and contains 8 `(so_id, rm_code)` balances with zero receipt records.
- **How**: Anchor on latest snapshot $S \le T$, roll forward via `QC passed in [S, T) - BOM consumed by actuals in [S, T)`. When snapshot rows are missing for an RM, reconstruct from `QC passed (< T) - consumed (< T)` (controlled by the visible UI reconciliation toggle). When snapshot exceeds ledger, floor at snapshot (`unlogged_grn` flag).
- **Data used**: `inventory_snapshots`, `quality_checks`, `receipts`, `purchase_order_lines`, `purchase_orders`, `production_actuals`, `bom`.

### 2. Continuously Replenished Free-Stock Kanban Rule (`scorer.py`)
- **What**: Bulk C-class consumables (`so_id = ""` in `inventory_snapshots`: 10 RMs including `RM-SCR-0408`, `RM-LBL-0001`, `RM-CRD-0001`, etc.) are treated as continuously replenished Kanban stock whenever snapshot > 0.
- **Why**: All 10 items maintain `20,070–59,472` pcs on hand across every snapshot, have **0 POs** in `purchase_orders.csv`, and **0 blockers** in `value_chain_inbox.csv`. Treating a single Monday snapshot as a non-replenished 60-day cap artificially exhausts screws (`RM-SCR-0408`) after ~3 days of production.
- **Data used**: `inventory_snapshots`, `purchase_order_lines`.

### 3. Empirical Vendor/Lane Lead-Time CDF (`lead_time.py`)
- **What**: Conditional probability $P(L \le \text{age} + \Delta \mid L > \text{age})$ that an open PO clears GRN + IQC within the remaining horizon $\Delta$, learned **strictly on events $< T$**.
- **Why**: Over 80% of deliveries arrive past `promised_date` (median slip: `+10d` Domestic, `+16d` Import), and 539 lines have `promised_date < approved_at`.
- **How**: Shrink per-vendor empirical `max(0, grn_date - approved_at) + (checked_at - grn_date)` samples toward `lane` (`Domestic` / `Import`) via weight $w = n / (n + 8)$.
- **Data used**: `purchase_orders`, `purchase_order_lines`, `receipts`, `quality_checks`, `vendors`.

### 4. PO-Age Stuck Hazard Decay (`lead_time.py`)
- **What**: Multiplier on arrival probability based on PO age since approval (`<=14d`: `1.00`, `15–25d`: `0.80`, `26–45d`: `0.78`, `>45d`: `0.72`).
- **Why**: Empirical check on `2026-11-01` open approved POs showed POs aged `0–14d` arrived in-month at **76.9–82.7%**, whereas POs aged `15d+` dropped to **62.7–68.6%**—an older unreceived PO signals a stuck supplier rather than imminent delivery.
- **Data used**: `purchase_orders`, `receipts`.

### 5. Internal Approval Wait for Draft POs & Stage-0 BOM Gate (`lead_time.py`, `scorer.py`)
- **What**: Draft POs (`approved_at` empty before `T`) must clear empirical `lane` approval wait (`created -> approved` p90: 8d Domestic, 22d Import) before supplier lead time begins. Pending BOMs (`CH-90-BC`, `HB-4B-BR`) score `0%` until NPD approves.
- **Why**: Draft POs on `2026-11-01` arrived in November only **52.1%** of the time (vs 73%+ for approved POs).
- **Data used**: `purchase_orders`, `vendors`, `bom`.

### 6. Original Parameter #1 — Vendor IQC Quality Yield Haircut (`lead_time.py`)
- **What**: Open PO & IQC-pending quantities are multiplied by vendor-specific empirical IQC pass yield `(passed + 200 * global_yield) / (passed + rejected + 200)` (~97.4%–98.6%).
- **Why**: `181` rows in `value_chain_inbox.csv` sit in `Received, short` due to partial IQC rejections leaving builds short by 1–5% after delivery.
- **Data used**: `quality_checks`, `receipts`, `purchase_order_lines`, `purchase_orders`.

### 7. Original Parameter #2 — Cross-Month FIFO Kit Allocation & Joint Coupling (`scorer.py`)
- **What**:
  - **Cross-Month FIFO**: Allocates reconciled stock and PO capacity chronologically from `min(month, T[:7])` through `month` so orders spanning Dec & Jan (`SO-168`, `SO-170`, `SO-172`, `SO-174`, `SO-176`, `SO-179`) never double-count stock.
  - **Joint Multi-Blocker Coupling (`γ = 0.35` for `ml_v4`, `0.22` for legacy `v2`)**: Above the deterministic stock kit floor, remaining units scale by $m_{\min} \cdot \prod_{r \neq r_{\min}} \max(m_r, 0.05)^{\gamma}$. Calibrated strictly on `2026-10-01` → `2026-10` (`48.2%` vs `48.7%` actual) once `v4` eliminated `v2`'s `+13–18pp` PO survivorship bias.
- **Data used**: `production_plan`, `bom`, `sales_orders`.

### 8. Original Parameter #3 — Customer Due-Date Deferral Guard (`scorer.py`, `simulator.py`)
- **What**: Tracks `after_due_date_planned_value` (350 plan lines build after `so.due_date`) and emits an explicit **Deferral Gaming Alert** in What-If whenever deferring a hard build into next month lifts current-month % only by shrinking its denominator.
- **Data used**: `production_plan`, `sales_orders`.

### 9. Calibrated ML PO Arrival Survival Ensemble (`ml_lead_time.py` + `lead_time.py` — `v4 ML`, default)
- **What**: Replaces the biased `50/50` empirical `v2` blend with a **30-feature zero-leakage ensemble** combining regularized `HistGradientBoostingClassifier`, regularized `LogisticRegression`, and a **right-censored Kaplan-Meier survival curve** (`estimate_km_prob` in `lead_time.py`).
- **Key High-Signal Additions (`v3` → `v4`)**:
  - **Stuck-Short & Rejection State**: `is_rec_short` (physical receipt `>= 90%`, QC-passed `< 90%`, no pending QC — `72` Nov 1 lines cleared at `0.0%`, `v4` predicted `2.0%` vs `v2` `54.3%`), `has_own_rej`, `rej_frac`.
  - **Receipt Progress & Recency**: `self_rec_pct`, `self_pass_pct`, `iqc_pend_frac`, `has_rec`, `days_since_last_rec`, `n_receipts`, `n_lines_po`.
  - **Draft Age & Schedule Slack**: `age_since_created` (fixes old unapproved draft POs), `promised_slack_days`, `so_due_slack_days`, `rem_ratio`, `slack_vs_med`.
  - **Vendor Dynamics**: `vendor_med_cycle_30d`, `vendor_drift_delta`, `vendor_comp_rate`.
- **Walk-Forward Temporal CV & Recency Weighting**: Trained on a dense 4-day rolling panel (horizons `[5, 10, 14, 21, 30]`, exponential recency half-life `45d`, strictly `outcome_d < as_of_date`). Base-learner weights `(w_hgb, w_lr, w_km)` and `LogisticRegression(C)` are tuned by minimizing **LogLoss** on a leak-free temporal validation slice (`train outcome_d < val_start <= val snap_d`), with bounded Platt scaling applied only when LogLoss drops `> 0.002`.
- **UI Toggle**: Switchable anytime between `ML Survival (v4)` and `Empirical Hazard (v2)` via `Model Settings` in the header.

### 10. Correlated Monte Carlo Readiness Bands (`monte_carlo.py`)
- **What**: Runs `400` deterministic-seed correlated Gaussian-copula simulations (`PO` + `vendor` latents) over BOM kit constraints to compute `P10 / P50 / P90` monthly readiness %, Value-at-Risk `80%` range, and per-order `P(Full Ship)`.
- **Why**: Multi-part builds experience downside convexity ($E[\min_r X_r] \le \min_r E[X_r]$); on Dec 15 (`2026-12`), deterministic `ml_v4` readiness is `42.2%` while correlated `P10/P50/P90` spans `32.3% / 39.8% / 47.9%`.

### 11. Supplier Drift Detector & Multi-Part Kit Bundles (`drift.py`, `chase.py`)
- **Supplier Drift (`drift.py`)**: Compares each vendor's trailing 30-day cycle time and IQC rejection rate against its prior `< as_of_date` baseline to flag `Slowing` (`>= +3d` / elevated z-score) or `Quality Drift` (`>= +2pp` IQC rejection rise).
- **Multi-Part Kit Bundles (`chase.py`)**: Groups co-blocking Chase items by `(so_id, fg_code)` and evaluates joint bundle unlock via What-If so cross-owner co-blockers are cleared together.

---

## Parameters Tried and Dropped (With Evidence)

1. **Same-Truck Multi-Line PO Boost — Dropped**: Across 375 completed multi-line POs, only **4.3%** had all lines land on the same GRN date (only 22.9% within 3 days; max spread 103 days). Treating lines on a PO as arriving together artificially over-correlated delivery odds.
2. **Raw Material `unit_price` Risk Weighting — Dropped**: Identical RM SKUs show `50×–217×` unit price variation in `purchase_order_lines.csv` (e.g., `RM-BAF-60` ranges from `₹10.81` to `₹2,349.19`), making RM cost unreliable. Value at Risk is computed strictly from FG `sales_order_lines.unit_price`.
3. **Raw `promised_date` Anchoring (`v1` Naive) — Replaced**: Promised dates were set before internal approval on 539 lines and missed >80% of the time, causing `v1` to over-predict November (`71.2%` vs `54.0%` actual). Replaced by approval-anchored empirical CDFs (`v2`: `55.3%` vs `54.0%`).
