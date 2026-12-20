# Back-Test Report (`03_BACKTEST.md`)

## 1 November 2026 Back-Test (Primary Validation)

### Strict Zero-Leakage Protocol
At `as_of_date = 2026-11-01`, the engine strictly hides all data dated `>= 2026-11-01`:
- **Plan**: `2026-11 final` (`208` plan lines, `21,800` units across `57` `(so_id, fg_code)` pairs).
- **Inventory**: Latest morning snapshot `2026-10-26` rolled forward with `quality_checks` (`checked_at < 2026-11-01`) minus `production_actuals` (`build_date < 2026-11-01`), reconciled with ledger for omitted RMs.
- **POs & Empirical Lead Times**: Only POs created `< 2026-11-01`, approvals `< 2026-11-01`, and vendor/lane CDFs fitted exclusively on receipts/QC dated `< 2026-11-01`.

### Headline Results (`2026-11`)

| Metric | Units | % of 21,800 Nov Plan | Notes |
|---|---:|---:|---|
| **Stock-Only Baseline** (Oct 31 kit-complete) | 5,102 | **23.4%** | Confirmed ready without any Nov deliveries |
| **`v1` Naive Model** (trusted `promised_date`) | 15,517 | **71.2%** | Over-predicted by **+17.2 pp** (Order MAE: `126.4u` / `34.4pp`) |
| **`v2` Calibrated Model** (legacy empirical CDF, `γ=0.22`) | 12,061 | **55.3%** | Order MAE: `117.7u`, Order RMSE: `217.3u` |
| **`v3` ML Survival** (14 features, 50/50 `v2` blend) | 12,255 | **56.2%** | Order MAE: `117.3u`, Order RMSE: `198.6u` |
| **`v4` ML Calibrated Survival** (30 features, walk-forward CV, `γ=0.35`) | 12,099 | **55.5%** | Best Order MAE (**`117.1u`**) & RMSE (**`191.8u`**, `-25.5u` vs `v2`) |
| **Actual Built — Matched to Nov Plan** | **11,770** | **54.0%** | Ground truth for Nov plan completion |
| **Ex-Post Supply Ceiling** (all QC passed by Nov 30) | 12,061 | **55.3%** | Theoretical max buildable from physical Nov supply |
| **Actual Raw Nov Total** (incl. Oct spillover) | 14,670 | 67.3% | Includes **2,900** units across 15 unbuilt Oct `(so, fg)`s |

### Out-of-Sample PO-Line Probability Accuracy (Zero Leakage)

| Cutoff → Target | Model | Mean Pred | Actual Rate | Bias | Brier ↓ | LogLoss ↓ | ROC-AUC ↑ | ECE ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Oct 1 → Oct 31** (`n=461`) | `v2` Empirical | 74.0% | 59.0% | +15.0 pp | 0.2785 | 0.8283 | 0.5965 | 0.2014 |
| | KM Right-Censored | 50.5% | 59.0% | -8.5 pp | 0.2598 | 0.7569 | 0.6000 | 0.1404 |
| | **`v4` ML Calibrated** | **54.9%** | 59.0% | **-4.1 pp** | **0.2065** | **0.5885** | **0.6686** | **0.0489** |
| **Nov 1 → Nov 30** (`n=577`) | `v2` Empirical | 68.9% | 50.4% | +18.4 pp | 0.2788 | 0.7784 | 0.6296 | 0.2039 |
| | KM Right-Censored | 49.0% | 50.4% | -1.4 pp | 0.2492 | 0.7052 | 0.6112 | 0.0809 |
| | **`v4` ML Calibrated** | **54.6%** | 50.4% | **+4.1 pp** | **0.2049** | **0.5789** | **0.7175** | **0.0527** |
| **Dec 1 → Dec 14** (`n=581`) | `v2` Empirical | 39.0% | 26.0% | +13.0 pp | 0.2291 | 0.6591 | 0.5735 | 0.1550 |
| | KM Right-Censored | 25.4% | 26.0% | -0.6 pp | 0.1964 | 0.6057 | 0.5930 | 0.0886 |
| | **`v4` ML Calibrated** | **27.4%** | 26.0% | **+1.4 pp** | **0.1599** | **0.4723** | **0.7374** | **0.0432** |

Key diagnostic finding: on `2026-11-01`, `72` open PO lines were already physically received (`>= 90%`) and partially rejected by QC with zero pending QC (`is_rec_short`); **`0.0%`** cleared in November — `v2` predicted **`54.3%`**, whereas `v4` predicted **`2.0%`**.

### What the Back-Test Taught Us & What Changed

1. **Separated Spillover from True Plan Execution**: Raw November builds were `14,670` (`67.3%`), including **2,900 units (`15` order-FG pairs)** of October carryover builds not on November's plan. True November-plan completion was **`54.0%`**.
2. **Removed Survivorship Bias (`v2` → `KM` + `v4`)**: Fitting CDFs on completed receipts only inflated `v2` PO odds by `+13 to +18 pp` across every month. Right-censored Kaplan-Meier dropped bias to near zero, and removing the hard-coded `50/50` `v2` blend in `v4` cut Brier by `26–30%` and ECE by `72–76%`.
3. **Added Rejection, Draft-Age & Recency Features (`v3` → `v4`)**: `is_rec_short`, `rej_frac`, `n_receipts`, `has_rec`, `days_since_last_rec`, `age_since_created`, `promised_slack_days`, `so_due_slack_days`, and 30d vendor drift pushed Dec ROC-AUC from `0.5735` (`v2`) / `0.6791` (`v3`) to **`0.7374` (`v4`)**.
4. **Oct-Validated Joint Coupling (`γ = 0.35`)**: Once `v4` removed `v2`'s `+18 pp` PO optimism bias, calibrating `γ` strictly on `2026-10-01` → `2026-10` (`48.2%` vs `48.7%` actual) improved both Oct and Nov MAE/RMSE.
5. **Kanban Free-Stock Replenishment**: Detected 10 blank-`so_id` consumables (`20k–60k` every week, `0` POs, `0` blockers) as continuously replenished Kanban stock.

---

## 1 December 2026 Mid-Month Replay (`2026-12`)

- **Full-Month Dec Prediction as of `2026-12-01`** (`24,950` validated units, excl. cancelled `SO-113`):
  - `v2` Calibrated: **`51.7%`** (Order MAE: `160.5u`, RMSE: `225.6u`)
  - **`v4` ML Calibrated**: **`48.6%`** (Order MAE: **`150.4u`**, RMSE: **`209.2u`**)
- By **`2026-12-15`**, `ml_v4` December Plan Readiness sits at **`42.2%`** (`₹12.89 Cr` Value at Risk), with Monte Carlo `P10 / P50 / P90` at **`32.3% / 39.8% / 47.9%`**.
