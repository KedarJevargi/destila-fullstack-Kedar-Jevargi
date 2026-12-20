export type TabKey =
  | "command"
  | "explore"
  | "chase"
  | "what-if"
  | "backtest"
  | "data-health"
  | "inbox";

export interface HealthResponse {
  status: string;
  database_dialect: string;
  default_as_of_date: string;
  available_months: string[];
  counts: Record<string, number>;
}

export interface DailyReadinessItem {
  build_date: string;
  planned_qty: number;
  actual_built_qty: number;
  confirmed_stock_qty: number;
  expected_supply_qty: number;
  expected_buildable_qty: number;
  at_risk_qty: number;
  planned_value: number;
  expected_value: number;
  value_at_risk: number;
  readiness_units_pct: number;
  readiness_value_pct: number;
  orders_count: number;
  blocked_lines_count: number;
}

export interface OrderReadinessItem {
  so_id: string;
  customer_id: string;
  customer_name: string;
  so_due_date: string;
  so_status: string;
  planned_qty: number;
  actual_built_qty: number;
  confirmed_stock_qty: number;
  expected_supply_qty: number;
  expected_buildable_qty: number;
  at_risk_qty: number;
  planned_value: number;
  expected_value: number;
  value_at_risk: number;
  readiness_units_pct: number;
  readiness_value_pct: number;
  is_after_due_date: boolean;
  has_unpriced_fg: boolean;
  products_count: number;
  primary_bottleneck_stage: string;
  primary_bottleneck_rm: string | null;
  full_ship_prob_pct: number;
}

export interface StageBreakdownItem {
  stage: string;
  lines_count: number;
  at_risk_units: number;
  value_at_risk: number;
}

export interface WhatIfPreset {
  mark_po_arrived?: string[];
  approve_po_ids?: string[];
  approve_bom_fgs?: string[];
  extra_stock?: { so_id: string; rm_code: string; qty: number }[];
}

export interface ChaseAction {
  action_id: string;
  action_type: string;
  title: string;
  detail: string;
  owner_name: string;
  owner_role: string;
  stage: string;
  severity: string;
  so_id: string;
  customer_name: string;
  fg_code: string;
  fg_name: string;
  rm_code: string | null;
  rm_name: string | null;
  po_id: string | null;
  vendor_id: string | null;
  vendor_name: string | null;
  earliest_build_date: string;
  affected_lines_count: number;
  shortfall_rm_qty: number;
  exposed_units: number;
  exposed_value_inr: number;
  standalone_unlock_units: number;
  standalone_unlock_value_inr: number;
  co_blockers_count: number;
  what_if_preset: WhatIfPreset;
}

export interface ChaseBundle {
  bundle_id: string;
  title: string;
  so_id: string;
  customer_name: string;
  fg_code: string;
  fg_name: string;
  action_ids: string[];
  action_titles: string[];
  owners: string[];
  bundle_unlock_units: number;
  bundle_unlock_value_inr: number;
  what_if_preset: WhatIfPreset;
}

export interface MonteCarloSummary {
  n_simulations: number;
  p10_readiness_units_pct: number;
  p50_readiness_units_pct: number;
  p90_readiness_units_pct: number;
  p10_var_inr: number;
  p50_var_inr: number;
  p90_var_inr: number;
}

export interface VendorDriftAlert {
  vendor_id: string;
  vendor_name: string;
  lane: string;
  status: string;
  baseline_median_days: number;
  recent_median_days: number;
  lead_time_delta_days: number;
  lead_time_z_score: number;
  baseline_rej_pct: number;
  recent_rej_pct: number;
  rej_delta_pp: number;
  recent_receipts_count: number;
  active_open_pos: number;
}

export interface MonthScoreResponse {
  as_of_date: string;
  month: string;
  horizon: string;
  include_cancelled: boolean;
  reconcile_missing_snapshots: boolean;
  model_mode: string;
  snapshot_anchor_date: string | null;
  planned_qty: number;
  actual_built_qty: number;
  confirmed_stock_qty: number;
  expected_supply_qty: number;
  expected_buildable_qty: number;
  at_risk_qty: number;
  readiness_units_pct: number;
  planned_value: number;
  expected_value: number;
  value_at_risk: number;
  readiness_value_pct: number;
  after_due_date_planned_value: number;
  cancelled_excluded_qty: number;
  unpriced_lines_count: number;
  ledger_reconciled_lines_count: number;
  days: DailyReadinessItem[];
  orders: OrderReadinessItem[];
  stage_breakdown: StageBreakdownItem[];
  top_chase_actions: ChaseAction[];
  top_bundles: ChaseBundle[];
  monte_carlo: MonteCarloSummary | null;
  drift_alerts: VendorDriftAlert[];
  ml_metrics: {
    training_samples?: number;
    train_brier?: number;
    feature_importances?: { feature: string; label: string; weight_pct: number }[];
  };
}

export interface RMDetail {
  rm_code: string;
  rm_name: string;
  category: string;
  qty_per_fg: number;
  qty_needed: number;
  stock_used: number;
  stock_provenance: string;
  iqc_expected: number;
  po_expected: number;
  po_capacity_nominal: number;
  unraised_expected: number;
  expected_cov: number;
  shortfall_to_stock: number;
  expected_gap: number;
  stage: string;
  owner_name: string;
  owner_role: string;
  primary_po_id: string | null;
  primary_po_line_id: string | null;
  primary_vendor_id: string | null;
  primary_vendor_name: string | null;
  primary_vendor_lane: string | null;
  po_age_days: number | null;
  promised_date: string | null;
  expected_eta: string | null;
  p_ready: number;
  is_bottleneck: boolean;
}

export interface PlanLine {
  plan_line_id: string;
  plan_version: string;
  plan_status: string;
  build_date: string;
  month: string;
  so_id: string;
  so_due_date: string;
  so_status: string;
  customer_id: string;
  customer_name: string;
  fg_code: string;
  fg_name: string;
  bom_status: string;
  unit_price: number | null;
  effective_unit_price: number;
  is_price_estimated: boolean;
  is_cancelled_so: boolean;
  is_orphan_fg: boolean;
  is_after_due_date: boolean;
  planned_qty: number;
  actual_built_qty: number;
  remaining_qty: number;
  confirmed_stock_qty: number;
  expected_supply_qty: number;
  expected_buildable_qty: number;
  at_risk_qty: number;
  planned_value: number;
  expected_value: number;
  value_at_risk: number;
  readiness_pct: number;
  primary_bottleneck_rm: string | null;
  primary_bottleneck_stage: string;
  rm_details: RMDetail[];
}

export interface MLFeatureDriver {
  feature: string;
  label: string;
  value_display: string;
  impact_pct: number;
}

export interface PODetailResponse {
  po_id: string;
  so_id: string;
  status: string;
  created_at: string;
  approved_at: string | null;
  age_days: number;
  currency: string;
  buyer_name: string;
  vendor: {
    vendor_id: string;
    name: string;
    country: string;
    lane: string;
    historical_median_cycle_days: number;
    historical_late_pct: number;
    historical_yield_pct: number;
    drift_status?: string;
    drift_delta_days?: number;
    drift_rej_delta_pp?: number;
  };
  lines: {
    po_line_id: string;
    rm_code: string;
    rm_name: string;
    qty_ordered: number;
    promised_date: string;
    promised_before_approved: boolean;
    qty_received_as_of: number;
    qty_passed_as_of: number;
    qty_rejected_as_of: number;
    open_qty: number;
    ml_arrival_prob_pct?: number;
    ml_target_date?: string;
    ml_drivers?: MLFeatureDriver[];
    receipts: {
      receipt_id: string;
      gate_date: string | null;
      grn_date: string;
      qty: number;
      qc_status: string;
      checked_at: string | null;
      qty_passed: number;
      qty_rejected: number;
    }[];
  }[];
}

export interface ChaseListResponse {
  as_of_date: string;
  month: string;
  total_actions: number;
  owners: string[];
  stages: string[];
  actions: ChaseAction[];
  bundles: ChaseBundle[];
}

export interface WhatIfOptionsResponse {
  open_po_lines: {
    po_id: string;
    po_line_id: string | null;
    so_id: string;
    rm_code: string;
    rm_name: string;
    vendor_name: string;
    stage: string;
    age_days: number | null;
  }[];
  draft_pos: {
    po_id: string;
    po_line_id: string | null;
    so_id: string;
    rm_code: string;
    rm_name: string;
    vendor_name: string;
    stage: string;
    age_days: number | null;
  }[];
  pending_boms: { fg_code: string; fg_name: string }[];
  defer_candidates: {
    plan_line_id: string;
    build_date: string;
    so_id: string;
    fg_code: string;
    planned_qty: number;
    at_risk_qty: number;
  }[];
}

export interface WhatIfRequest {
  as_of_date: string;
  month: string;
  horizon: string;
  include_cancelled: boolean;
  reconcile_missing_snapshots: boolean;
  use_ml: boolean;
  mark_po_arrived: string[];
  expedite_po_days: Record<string, number>;
  approve_po_ids: string[];
  approve_bom_fgs: string[];
  defer_plan_lines: Record<string, string>;
  extra_stock: { so_id: string; rm_code: string; qty: number }[];
}

export interface WhatIfSummaryBlock {
  planned_qty: number;
  expected_buildable_qty: number;
  at_risk_qty: number;
  readiness_units_pct: number;
  planned_value: number;
  expected_value: number;
  value_at_risk: number;
  readiness_value_pct: number;
}

export interface WhatIfResponse {
  as_of_date: string;
  month: string;
  baseline: WhatIfSummaryBlock;
  scenario: WhatIfSummaryBlock;
  delta_units: number;
  delta_readiness_units_pct: number;
  delta_value_inr: number;
  delta_readiness_value_pct: number;
  delta_var_inr: number;
  deferral_warnings: string[];
  newly_exposed_bottlenecks: {
    so_id: string;
    fg_code: string;
    previous_bottleneck: string;
    new_bottleneck: string;
    new_stage: string;
    remaining_at_risk_units: number;
  }[];
  daily_deltas: {
    build_date: string;
    baseline_planned: number;
    baseline_expected: number;
    scenario_planned: number;
    scenario_expected: number;
    delta_expected: number;
  }[];
  order_deltas: {
    so_id: string;
    customer_name: string;
    baseline_expected: number;
    scenario_expected: number;
    delta_units: number;
    delta_value_inr: number;
  }[];
}

export interface BacktestResponse {
  as_of_date: string;
  month: string;
  actual_cutoff_date: string;
  planned_qty: number;
  window_planned_qty: number;
  window_v2_pred_qty: number;
  window_v2_pct: number;
  window_actual_matched_pct: number;
  stock_only_qty: number;
  stock_only_pct: number;
  v1_naive_pred_qty: number;
  v1_naive_pct: number;
  v2_calibrated_pred_qty: number;
  v2_calibrated_pct: number;
  v3_ml_pred_qty: number;
  v3_ml_pct: number;
  v2_exact_day_pred_pct: number;
  actual_matched_qty: number;
  actual_matched_pct: number;
  actual_raw_month_total_qty: number;
  actual_raw_pct: number;
  actual_spillover_qty: number;
  actual_exact_day_qty: number;
  actual_exact_day_pct: number;
  ex_post_supply_ceiling_qty: number;
  ex_post_supply_ceiling_pct: number;
  v1_order_mae_units: number;
  v2_order_mae_units: number;
  v3_order_mae_units: number;
  v1_order_mae_pct: number;
  v2_order_mae_pct: number;
  v3_order_mae_pct: number;
  v1_order_rmse_units: number;
  v2_order_rmse_units: number;
  v3_order_rmse_units: number;
  po_metrics?: {
    eval_count: number;
    actual_rate_pct: number;
    v2_emp: { brier: number; logloss: number; auc: number; ece: number; mean_pred_pct: number; bias_pp: number };
    km_surv: { brier: number; logloss: number; auc: number; ece: number; mean_pred_pct: number; bias_pp: number };
    ml_v4: { brier: number; logloss: number; auc: number; ece: number; mean_pred_pct: number; bias_pp: number };
    reliability_v2: { bin_label: string; count: number; pred_mean_pct: number; actual_pct: number }[];
    reliability_v4: { bin_label: string; count: number; pred_mean_pct: number; actual_pct: number }[];
  };
  ml_metrics: {
    model_version?: string;
    training_samples?: number;
    positive_rate?: number;
    train_brier?: number;
    val_samples?: number;
    val_brier?: number;
    val_logloss?: number;
    val_auc?: number;
    val_ece?: number;
    ensemble_weights?: Record<string, number>;
    platt_calibrated?: boolean;
    best_lr_c?: number;
    feature_importances?: { feature: string; label: string; weight_pct: number }[];
  };
  spillover_items: {
    so_id: string;
    customer_name: string;
    fg_code: string;
    built_qty: number;
    reason: string;
  }[];
  comparisons: {
    so_id: string;
    customer_name: string;
    fg_code: string;
    fg_name: string;
    planned_qty: number;
    stock_only_qty: number;
    v1_naive_pred_qty: number;
    v2_calibrated_pred_qty: number;
    v3_ml_pred_qty: number;
    actual_built_qty: number;
    actual_spillover_qty: number;
    error_v2_units: number;
    error_v3_units: number;
    attribution: string;
  }[];
}

export interface DataQualityIssue {
  id: number;
  category: string;
  title: string;
  severity: string;
  table_name: string;
  affected_count: number;
  summary: string;
  handling_rule: string;
  examples: unknown;
}

export interface VCIItem {
  id: number;
  customer: string;
  so_id: string;
  so_due_date: string;
  so_value: number;
  fg_code: string;
  fg_name: string;
  build_date: string;
  month: string;
  planned_qty: number;
  value_at_risk: number | null;
  rm_code: string;
  rm_name: string;
  qty_needed: number;
  qty_usable: number;
  reconciled_usable_qty: number;
  stage: string;
  owner: string;
  days_in_stage: number;
  root_cause: string;
  severity: string;
  vendor: string | null;
  po_id: string | null;
  is_cancelled_so: boolean;
  is_missing_price: boolean;
  is_false_short_from_missing_snapshot: boolean;
  has_ledger_stock_discrepancy: boolean;
}

export interface VCIResponse {
  total_rows: number;
  total_unique_value_at_risk: number;
  hygiene_counts: {
    cancelled_so_rows: number;
    missing_price_rows: number;
    false_short_from_missing_snapshot: number;
    ledger_stock_discrepancy_rows: number;
  };
  stage_counts: { stage: string; count: number }[];
  owner_summary: { owner: string; problems_count: number; critical_count: number; value_at_risk: number }[];
  severity_counts: Record<string, number>;
  customer_summary: {
    customer: string;
    problems_count: number;
    critical_count: number;
    orders_count: number;
    value_at_risk: number;
  }[];
  vendor_call_list: {
    vendor: string;
    po_id: string;
    owner: string;
    stage: string;
    severity: string;
    days_in_stage: number;
    problems_count: number;
    orders_affected: string[];
    value_at_risk: number;
  }[];
  facets: {
    customers: string[];
    owners: string[];
    vendors: string[];
    months: string[];
  };
  items: VCIItem[];
}
