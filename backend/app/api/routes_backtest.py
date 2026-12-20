from __future__ import annotations

from dataclasses import asdict

from fastapi import APIRouter, Depends, Query

from app.api.deps import get_dataset
from app.engine.backtest import run_backtest
from app.engine.dataset import FactoryDataset
from app.schemas.api import BacktestOrderComparisonSchema, BacktestResponse

router = APIRouter(prefix="/api", tags=["backtest"])


@router.get("/backtest", response_model=BacktestResponse)
def get_backtest(
    as_of_date: str = Query("2026-11-01"),
    month: str = Query("2026-11"),
    actual_cutoff_date: str | None = Query(None),
    ds: FactoryDataset = Depends(get_dataset),
):
    report = run_backtest(
        ds,
        as_of_date=as_of_date,
        month=month,
        actual_cutoff_date=actual_cutoff_date,
    )
    return BacktestResponse(
        as_of_date=report.as_of_date,
        month=report.month,
        actual_cutoff_date=report.actual_cutoff_date,
        planned_qty=report.planned_qty,
        window_planned_qty=report.window_planned_qty,
        window_v2_pred_qty=report.window_v2_pred_qty,
        window_v2_pct=report.window_v2_pct,
        window_actual_matched_pct=report.window_actual_matched_pct,
        stock_only_qty=report.stock_only_qty,
        stock_only_pct=report.stock_only_pct,
        v1_naive_pred_qty=report.v1_naive_pred_qty,
        v1_naive_pct=report.v1_naive_pct,
        v2_calibrated_pred_qty=report.v2_calibrated_pred_qty,
        v2_calibrated_pct=report.v2_calibrated_pct,
        v3_ml_pred_qty=report.v3_ml_pred_qty,
        v3_ml_pct=report.v3_ml_pct,
        v2_exact_day_pred_pct=report.v2_exact_day_pred_pct,
        actual_matched_qty=report.actual_matched_qty,
        actual_matched_pct=report.actual_matched_pct,
        actual_raw_month_total_qty=report.actual_raw_month_total_qty,
        actual_raw_pct=report.actual_raw_pct,
        actual_spillover_qty=report.actual_spillover_qty,
        actual_exact_day_qty=report.actual_exact_day_qty,
        actual_exact_day_pct=report.actual_exact_day_pct,
        ex_post_supply_ceiling_qty=report.ex_post_supply_ceiling_qty,
        ex_post_supply_ceiling_pct=report.ex_post_supply_ceiling_pct,
        v1_order_mae_units=report.v1_order_mae_units,
        v2_order_mae_units=report.v2_order_mae_units,
        v3_order_mae_units=report.v3_order_mae_units,
        v1_order_mae_pct=report.v1_order_mae_pct,
        v2_order_mae_pct=report.v2_order_mae_pct,
        v3_order_mae_pct=report.v3_order_mae_pct,
        v1_order_rmse_units=report.v1_order_rmse_units,
        v2_order_rmse_units=report.v2_order_rmse_units,
        v3_order_rmse_units=report.v3_order_rmse_units,
        po_metrics=report.po_metrics,
        ml_metrics=report.ml_metrics,
        spillover_items=report.spillover_items,
        comparisons=[BacktestOrderComparisonSchema(**asdict(c)) for c in report.comparisons],
    )
