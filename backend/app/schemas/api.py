from __future__ import annotations

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    database_dialect: str
    default_as_of_date: str
    available_months: list[str]
    counts: dict[str, int]


class DailyReadinessItem(BaseModel):
    build_date: str
    planned_qty: float
    actual_built_qty: float
    confirmed_stock_qty: float
    expected_supply_qty: float
    expected_buildable_qty: float
    at_risk_qty: float
    planned_value: float
    expected_value: float
    value_at_risk: float
    readiness_units_pct: float
    readiness_value_pct: float
    orders_count: int
    blocked_lines_count: int


class OrderReadinessItem(BaseModel):
    so_id: str
    customer_id: str
    customer_name: str
    so_due_date: str
    so_status: str
    planned_qty: float
    actual_built_qty: float
    confirmed_stock_qty: float
    expected_supply_qty: float
    expected_buildable_qty: float
    at_risk_qty: float
    planned_value: float
    expected_value: float
    value_at_risk: float
    readiness_units_pct: float
    readiness_value_pct: float
    is_after_due_date: bool
    has_unpriced_fg: bool
    products_count: int
    primary_bottleneck_stage: str
    primary_bottleneck_rm: str | None
    full_ship_prob_pct: float = 0.0


class RMDetailSchema(BaseModel):
    rm_code: str
    rm_name: str
    category: str
    qty_per_fg: float
    qty_needed: float
    stock_used: float
    stock_provenance: str
    iqc_expected: float
    po_expected: float
    po_capacity_nominal: float
    unraised_expected: float
    expected_cov: float
    shortfall_to_stock: float
    expected_gap: float
    stage: str
    owner_name: str
    owner_role: str
    primary_po_id: str | None
    primary_po_line_id: str | None
    primary_vendor_id: str | None
    primary_vendor_name: str | None
    primary_vendor_lane: str | None
    po_age_days: int | None
    promised_date: str | None
    expected_eta: str | None
    p_ready: float
    is_bottleneck: bool


class PlanLineSchema(BaseModel):
    plan_line_id: str
    plan_version: str
    plan_status: str
    build_date: str
    month: str
    so_id: str
    so_due_date: str
    so_status: str
    customer_id: str
    customer_name: str
    fg_code: str
    fg_name: str
    bom_status: str
    unit_price: float | None
    effective_unit_price: float
    is_price_estimated: bool
    is_cancelled_so: bool
    is_orphan_fg: bool
    is_after_due_date: bool
    planned_qty: float
    actual_built_qty: float
    remaining_qty: float
    confirmed_stock_qty: float
    expected_supply_qty: float
    expected_buildable_qty: float
    at_risk_qty: float
    planned_value: float
    expected_value: float
    value_at_risk: float
    readiness_pct: float
    primary_bottleneck_rm: str | None
    primary_bottleneck_stage: str
    rm_details: list[RMDetailSchema] = Field(default_factory=list)


class ChaseActionSchema(BaseModel):
    action_id: str
    action_type: str
    title: str
    detail: str
    owner_name: str
    owner_role: str
    stage: str
    severity: str
    so_id: str
    customer_name: str
    fg_code: str
    fg_name: str
    rm_code: str | None
    rm_name: str | None
    po_id: str | None
    vendor_id: str | None
    vendor_name: str | None
    earliest_build_date: str
    affected_lines_count: int
    shortfall_rm_qty: float
    exposed_units: float
    exposed_value_inr: float
    standalone_unlock_units: float
    standalone_unlock_value_inr: float
    co_blockers_count: int
    what_if_preset: dict


class StageBreakdownItem(BaseModel):
    stage: str
    lines_count: int
    at_risk_units: float
    value_at_risk: float


class MonteCarloSchema(BaseModel):
    n_simulations: int
    p10_readiness_units_pct: float
    p50_readiness_units_pct: float
    p90_readiness_units_pct: float
    p10_var_inr: float
    p50_var_inr: float
    p90_var_inr: float


class VendorDriftAlertSchema(BaseModel):
    vendor_id: str
    vendor_name: str
    lane: str
    status: str
    baseline_median_days: float
    recent_median_days: float
    lead_time_delta_days: float
    lead_time_z_score: float
    baseline_rej_pct: float
    recent_rej_pct: float
    rej_delta_pp: float
    recent_receipts_count: int
    active_open_pos: int


class ChaseBundleSchema(BaseModel):
    bundle_id: str
    title: str
    so_id: str
    customer_name: str
    fg_code: str
    fg_name: str
    action_ids: list[str]
    action_titles: list[str]
    owners: list[str]
    bundle_unlock_units: float
    bundle_unlock_value_inr: float
    what_if_preset: dict


class MonthScoreResponse(BaseModel):
    as_of_date: str
    month: str
    horizon: str
    include_cancelled: bool
    reconcile_missing_snapshots: bool
    model_mode: str
    snapshot_anchor_date: str | None
    planned_qty: float
    actual_built_qty: float
    confirmed_stock_qty: float
    expected_supply_qty: float
    expected_buildable_qty: float
    at_risk_qty: float
    readiness_units_pct: float
    planned_value: float
    expected_value: float
    value_at_risk: float
    readiness_value_pct: float
    after_due_date_planned_value: float
    cancelled_excluded_qty: float
    unpriced_lines_count: int
    ledger_reconciled_lines_count: int
    days: list[DailyReadinessItem]
    orders: list[OrderReadinessItem]
    stage_breakdown: list[StageBreakdownItem]
    top_chase_actions: list[ChaseActionSchema]
    top_bundles: list[ChaseBundleSchema] = Field(default_factory=list)
    monte_carlo: MonteCarloSchema | None = None
    drift_alerts: list[VendorDriftAlertSchema] = Field(default_factory=list)
    ml_metrics: dict = Field(default_factory=dict)


class ChaseListResponse(BaseModel):
    as_of_date: str
    month: str
    total_actions: int
    owners: list[str]
    stages: list[str]
    actions: list[ChaseActionSchema]
    bundles: list[ChaseBundleSchema] = Field(default_factory=list)


class ExtraStockInput(BaseModel):
    so_id: str
    rm_code: str
    qty: float


class WhatIfRequest(BaseModel):
    as_of_date: str = "2026-12-15"
    month: str = "2026-12"
    horizon: str = "within_month"
    include_cancelled: bool = False
    reconcile_missing_snapshots: bool = True
    use_ml: bool = True
    mark_po_arrived: list[str] = Field(default_factory=list)
    expedite_po_days: dict[str, int] = Field(default_factory=dict)
    approve_po_ids: list[str] = Field(default_factory=list)
    approve_bom_fgs: list[str] = Field(default_factory=list)
    defer_plan_lines: dict[str, str] = Field(default_factory=dict)
    extra_stock: list[ExtraStockInput] = Field(default_factory=list)


class WhatIfSummaryBlock(BaseModel):
    planned_qty: float
    expected_buildable_qty: float
    at_risk_qty: float
    readiness_units_pct: float
    planned_value: float
    expected_value: float
    value_at_risk: float
    readiness_value_pct: float


class WhatIfResponse(BaseModel):
    as_of_date: str
    month: str
    baseline: WhatIfSummaryBlock
    scenario: WhatIfSummaryBlock
    delta_units: float
    delta_readiness_units_pct: float
    delta_value_inr: float
    delta_readiness_value_pct: float
    delta_var_inr: float
    deferral_warnings: list[str]
    newly_exposed_bottlenecks: list[dict]
    daily_deltas: list[dict]
    order_deltas: list[dict]


class BacktestOrderComparisonSchema(BaseModel):
    so_id: str
    customer_name: str
    fg_code: str
    fg_name: str
    planned_qty: float
    stock_only_qty: float
    v1_naive_pred_qty: float
    v2_calibrated_pred_qty: float
    v3_ml_pred_qty: float
    actual_built_qty: float
    actual_spillover_qty: float
    error_v2_units: float
    error_v3_units: float
    attribution: str


class BacktestResponse(BaseModel):
    as_of_date: str
    month: str
    actual_cutoff_date: str
    planned_qty: float
    window_planned_qty: float
    window_v2_pred_qty: float
    window_v2_pct: float
    window_actual_matched_pct: float
    stock_only_qty: float
    stock_only_pct: float
    v1_naive_pred_qty: float
    v1_naive_pct: float
    v2_calibrated_pred_qty: float
    v2_calibrated_pct: float
    v3_ml_pred_qty: float
    v3_ml_pct: float
    v2_exact_day_pred_pct: float
    actual_matched_qty: float
    actual_matched_pct: float
    actual_raw_month_total_qty: float
    actual_raw_pct: float
    actual_spillover_qty: float
    actual_exact_day_qty: float
    actual_exact_day_pct: float
    ex_post_supply_ceiling_qty: float
    ex_post_supply_ceiling_pct: float
    v1_order_mae_units: float
    v2_order_mae_units: float
    v3_order_mae_units: float
    v1_order_mae_pct: float
    v2_order_mae_pct: float
    v3_order_mae_pct: float
    v1_order_rmse_units: float = 0.0
    v2_order_rmse_units: float = 0.0
    v3_order_rmse_units: float = 0.0
    po_metrics: dict = Field(default_factory=dict)
    ml_metrics: dict
    spillover_items: list[dict]
    comparisons: list[BacktestOrderComparisonSchema]


class DataQualityIssueSchema(BaseModel):
    id: int
    category: str
    title: str
    severity: str
    table_name: str
    affected_count: int
    summary: str
    handling_rule: str
    examples: list | dict
