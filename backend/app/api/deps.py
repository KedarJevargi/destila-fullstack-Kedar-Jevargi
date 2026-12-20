from __future__ import annotations

from functools import lru_cache

from fastapi import Depends
from sqlalchemy.orm import Session

from app.db.session import SessionLocal, get_db
from app.engine.backtest import BacktestReport, run_backtest
from app.engine.chase import ChaseAction, ChaseBundle, build_chase_bundles, build_chase_list
from app.engine.dataset import FactoryDataset, load_dataset
from app.engine.drift import VendorDriftAlert, detect_vendor_drift
from app.engine.ml_lead_time import clear_ml_cache
from app.engine.monte_carlo import MonteCarloSummary, run_monte_carlo_readiness
from app.engine.scorer import ScoringResult, score_month


@lru_cache(maxsize=1)
def get_cached_dataset() -> FactoryDataset:
    with SessionLocal() as db:
        return load_dataset(db)


def reset_dataset_cache() -> None:
    get_cached_dataset.cache_clear()
    _cached_score_month.cache_clear()
    _cached_chase_list.cache_clear()
    _cached_chase_bundles.cache_clear()
    _cached_monte_carlo.cache_clear()
    _cached_drift.cache_clear()
    _cached_backtest.cache_clear()
    clear_ml_cache()


@lru_cache(maxsize=64)
def _cached_score_month(
    as_of_date: str,
    month: str,
    horizon: str,
    include_cancelled: bool,
    reconcile_missing_snapshots: bool,
    naive_mode: bool,
    use_ml: bool,
) -> ScoringResult:
    ds = get_cached_dataset()
    return score_month(
        ds,
        as_of_date=as_of_date,
        month=month,
        horizon=horizon,
        include_cancelled=include_cancelled,
        reconcile_missing_snapshots=reconcile_missing_snapshots,
        naive_mode=naive_mode,
        use_ml=use_ml,
    )


@lru_cache(maxsize=32)
def _cached_chase_list(
    as_of_date: str,
    month: str,
    horizon: str,
    include_cancelled: bool,
    reconcile_missing_snapshots: bool,
    use_ml: bool,
) -> list[ChaseAction]:
    ds = get_cached_dataset()
    res = _cached_score_month(
        as_of_date, month, horizon, include_cancelled, reconcile_missing_snapshots, False, use_ml
    )
    return build_chase_list(ds, res, compute_exact_unlock_top_n=25)


@lru_cache(maxsize=32)
def _cached_chase_bundles(
    as_of_date: str,
    month: str,
    horizon: str,
    include_cancelled: bool,
    reconcile_missing_snapshots: bool,
    use_ml: bool,
) -> list[ChaseBundle]:
    ds = get_cached_dataset()
    res = _cached_score_month(
        as_of_date, month, horizon, include_cancelled, reconcile_missing_snapshots, False, use_ml
    )
    acts = _cached_chase_list(
        as_of_date, month, horizon, include_cancelled, reconcile_missing_snapshots, use_ml
    )
    return build_chase_bundles(ds, res, acts, max_bundles=5)


@lru_cache(maxsize=32)
def _cached_monte_carlo(
    as_of_date: str,
    month: str,
    horizon: str,
    include_cancelled: bool,
    reconcile_missing_snapshots: bool,
    naive_mode: bool,
    use_ml: bool,
) -> MonteCarloSummary:
    res = _cached_score_month(
        as_of_date, month, horizon, include_cancelled, reconcile_missing_snapshots, naive_mode, use_ml
    )
    return run_monte_carlo_readiness(res, n_simulations=400)


@lru_cache(maxsize=16)
def _cached_drift(as_of_date: str) -> list[VendorDriftAlert]:
    return detect_vendor_drift(get_cached_dataset(), as_of_date)


@lru_cache(maxsize=16)
def _cached_backtest(
    as_of_date: str,
    month: str,
    actual_cutoff_date: str | None,
) -> BacktestReport:
    return run_backtest(
        get_cached_dataset(),
        as_of_date=as_of_date,
        month=month,
        actual_cutoff_date=actual_cutoff_date,
    )


def get_backtest_result(
    ds: FactoryDataset,
    *,
    as_of_date: str,
    month: str,
    actual_cutoff_date: str | None = None,
) -> BacktestReport:
    if ds is get_cached_dataset():
        return _cached_backtest(as_of_date, month, actual_cutoff_date)
    return run_backtest(
        ds,
        as_of_date=as_of_date,
        month=month,
        actual_cutoff_date=actual_cutoff_date,
    )


def get_dataset(db: Session = Depends(get_db)) -> FactoryDataset:
    if db.bind is not SessionLocal.kw.get("bind"):
        return load_dataset(db)
    return get_cached_dataset()


def get_score_result(
    ds: FactoryDataset,
    *,
    as_of_date: str,
    month: str,
    horizon: str = "within_month",
    include_cancelled: bool = False,
    reconcile_missing_snapshots: bool = True,
    naive_mode: bool = False,
    use_ml: bool = True,
) -> ScoringResult:
    if ds is get_cached_dataset():
        return _cached_score_month(
            as_of_date, month, horizon, include_cancelled, reconcile_missing_snapshots, naive_mode, use_ml
        )
    return score_month(
        ds,
        as_of_date=as_of_date,
        month=month,
        horizon=horizon,
        include_cancelled=include_cancelled,
        reconcile_missing_snapshots=reconcile_missing_snapshots,
        naive_mode=naive_mode,
        use_ml=use_ml,
    )


def get_chase_actions(ds: FactoryDataset, res: ScoringResult) -> list[ChaseAction]:
    if ds is get_cached_dataset() and res.model_mode in ("ml_v4", "calibrated_v2"):
        return _cached_chase_list(
            res.as_of_date,
            res.month,
            res.horizon,
            res.include_cancelled,
            res.reconcile_missing_snapshots,
            res.model_mode == "ml_v4",
        )
    return build_chase_list(ds, res, compute_exact_unlock_top_n=25)


def get_chase_bundles(
    ds: FactoryDataset, res: ScoringResult, actions: list[ChaseAction]
) -> list[ChaseBundle]:
    if ds is get_cached_dataset() and res.model_mode in ("ml_v4", "calibrated_v2"):
        return _cached_chase_bundles(
            res.as_of_date,
            res.month,
            res.horizon,
            res.include_cancelled,
            res.reconcile_missing_snapshots,
            res.model_mode == "ml_v4",
        )
    return build_chase_bundles(ds, res, actions, max_bundles=5)


def get_monte_carlo(ds: FactoryDataset, res: ScoringResult) -> MonteCarloSummary:
    if ds is get_cached_dataset():
        return _cached_monte_carlo(
            res.as_of_date,
            res.month,
            res.horizon,
            res.include_cancelled,
            res.reconcile_missing_snapshots,
            res.model_mode == "naive_v1",
            res.model_mode == "ml_v4",
        )
    return run_monte_carlo_readiness(res, n_simulations=400)


def get_vendor_drift(ds: FactoryDataset, as_of_date: str) -> list[VendorDriftAlert]:
    if ds is get_cached_dataset():
        return _cached_drift(as_of_date)
    return detect_vendor_drift(ds, as_of_date)
