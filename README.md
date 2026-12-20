# Destila · Plan Readiness Score & Value Chain Decision Layer

Full-stack supply-chain decision platform built for the Destila Full-Stack Engineer take-home assignment.

## What It Answers

1. **"How much of this month's plan can we actually build on time?"**
   - Point-in-time (`as_of_date`) Plan Readiness Score at **Month, Day, Sales Order, Finished Good, and Raw Material** granularity (`Within Month` completion and `On Planned Date` adherence), plus a 4-month trajectory strip (`Oct–Jan`).
   - Zero-leakage **`v3 ML Survival`** ensemble (`HistGradientBoostingClassifier` + `LogisticRegression`, switchable to `v2 Empirical Hazard`) with per-PO explainability drivers, **Monte Carlo `P10/P50/P90` confidence bands**, and a **30d Supplier Drift Detector**.
2. **"What should we chase first to raise it?"**
   - Ranked **Chase List** sorted by standalone ₹ value unlocked, **Multi-Part Kit Bundles** for co-blockers, multi-select batch simulation, saved **"My Queue"** owner filter, CSV export, PO/Supplier ML drawer, and 1-click **What-If Playbooks** with Before/After daily SVG impact chart.
3. **Value Chain Inbox**
   - Dual **CEO Risk Overview** & **Buyer Call Queue** over the `value_chain_inbox.csv` with a 7-stage pipeline funnel, vendor-grouped call list, expandable `Customer → SO → FG → RM` hierarchy tree, clickable PO drawer & Drill-Down links, CSV export, and visible data-hygiene overlay.

---

## Tech Stack

- **Backend**: Python 3.12+ / FastAPI / SQLAlchemy 2.0 / Pydantic v2 / scikit-learn / NumPy / PostgreSQL (with automatic SQLite fallback for zero-dependency local runs)
- **Frontend**: React 18 / TypeScript / Vite / custom SVG visualizations
- **Testing**: `pytest` + FastAPI `TestClient` (`18` tests incl. zero-leakage ML, Monte Carlo, drift, and bundle contracts)

---

## Quick Start

### Option 1: Docker Compose (PostgreSQL + FastAPI + Nginx/React)

1. Place the take-home `data/` directory (`data/tables/*.csv` and `data/bonus/value_chain_inbox.csv`) in the repository root (`./data/` — gitignored).
2. Run:
   ```bash
   docker compose up --build
   ```
3. Open **http://localhost:3000** (API docs at **http://localhost:8000/docs**).

### Option 2: Local One-Command Run (`./run.sh` — SQLite + FastAPI + Built UI)

```bash
./run.sh
```

Then open **http://127.0.0.1:8000**.

---

## Running Tests

```bash
PYTHONPATH=backend .venv/bin/pytest -v backend/tests
```

Covers zero-leakage point-in-time cutoffs (`2026-11-01`), snapshot + QC-ledger reconciliation, duplicate PO line deduplication, cancelled order handling, additive scoring invariants across Month/Day/Order, What-If deferral alerts, and all FastAPI REST contracts.

---

## Project Structure

- `backend/app/db/` — SQLAlchemy ORM schema & idempotent CSV ingestion + data-quality auditor
- `backend/app/engine/` — Point-in-time state builder, empirical lead-time model, FIFO kit allocator/scorer, chase ranker, What-If simulator, back-test runner, and Value Chain Inbox enricher
- `backend/app/api/` — FastAPI routers & Pydantic v2 schemas
- `frontend/src/` — React + TypeScript UI (7 screens + PO/Supplier dossier drawer)
