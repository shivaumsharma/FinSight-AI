// Mirrors app/api/serialization.py's context_to_api_dict() output and
// app/api/errors.py's error codes. Deliberately loose on deeply nested,
// display-only sections (news_sources, institutional_consensus, etc.) --
// this is a rendering client, not a second source of truth for the
// pipeline's data shape, so over-typing those risks silently breaking
// on a backend field addition/rename that doesn't actually matter here.

export interface RecommendationData {
  rating: "Buy" | "Hold" | "Sell" | "Insufficient Data";
  basis: string;
  dcf_score?: number | null;
  relative_score?: number | null;
  composite_score?: number | null;
  confidence_flag?: string | null;
}

export interface MarketEarningsSnapshot {
  current_price?: number | null;
  market_cap?: number | null;
  sentiment_label?: string;
  sentiment_confidence?: string | number;
  news_sentiment_label?: string;
  news_sentiment_confidence?: string | number;
  next_earnings_date?: string | null;
}

export interface ValuationAnalysis {
  "DCF Available"?: boolean;
  "DCF Unavailable Reason"?: string | null;
  "Enterprise Value"?: string | number;
  "Equity Value"?: string | number;
  "Intrinsic Value (per share)"?: string | number;
  "Current Price"?: string | number;
  "Upside (%)"?: string | number;
  WACC?: string;
  "Raw WACC"?: string | number;
  "WACC Floor Note"?: string | null;
  "Terminal Growth Rate"?: string | number;
  monte_carlo?: {
    n_samples: number;
    mean: number;
    median: number;
    prob_undervalued: number;
    ci_lower: number;
    ci_upper: number;
    p25: number;
    p75: number;
    std_dev: number;
  } | null;
  ml_classifier?: {
    verdict: string;
    probabilities: Record<string, number>;
    model_name: string;
  } | null;
  // From app/valuation/ddm_engine.py, display-only -- see
  // report_data_builder.py's _dividend_discount_model docstring for
  // why it isn't part of the recommendation composite yet.
  dividend_discount_model?: {
    intrinsic_value: number;
    upside_pct: number;
    signal: "cheap" | "expensive" | "in-line";
  } | null;
  // Category -> {label: value}, from app/analysis/alpha_factors.py.
  // Deliberately loose on the value type: most entries are number |
  // string | null, but "P/E vs Own History"/"P/B vs Own History" are
  // small nested objects, and a category may carry an underscore-
  // prefixed "_..._note"/"_..._definition" string key -- see
  // ReportView.tsx's formatFieldValue/KeyValueGrid for how each shape
  // renders.
  alpha_factors?: Record<string, Record<string, unknown>> | null;
  [key: string]: unknown;
}

export interface InstitutionalConsensus {
  recommendation_consensus?: {
    score: number;
    label: string;
    methodology: string;
    institutional_ratings: { firm: string; rating: string; raw_grade?: string; date?: string }[];
    finsight_rating: string;
    summary: string;
    agreeing_count?: number;
    disagreeing_count?: number;
    total_count?: number;
    // See app/reporting/consensus_score.py's LOW_SAMPLE_THRESHOLD -- a
    // score from very few covering institutions is statistically less
    // meaningful than the same score from broad coverage.
    low_sample_size?: boolean;
    sample_size_note?: string | null;
  } | null;
}

export interface NewsSources {
  total_retrieved?: number;
  total_selected?: number;
  all_articles?: {
    headline: string;
    source: string;
    date: string;
    url: string;
    used_in_analysis: boolean;
  }[];
}

export type NarrativeSection =
  | "Executive Summary"
  | "Business Analysis"
  | "Market and Earnings Analysis"
  | "Risk Analysis"
  | "Investment Thesis";

// From app/reporting/report_data_builder.py's derive_signal_quality() --
// display-only consolidation of signals already computed elsewhere in
// the report (never feeds back into `recommendation`). confidence/
// evidence_coverage are 0-100 or null when there's nothing to be
// confident about; model_agreement is "N/M" or "N/A" when no votes
// were available (e.g. Insufficient Data rating).
export interface SignalQuality {
  quality_label: "HIGH" | "MEDIUM" | "LOW";
  confidence: number | null;
  evidence_coverage: number | null;
  model_agreement: string;
  breakdown: {
    valuation: "Bullish" | "Bearish" | "Neutral";
    fundamentals: "Bullish" | "Bearish" | "Neutral";
    momentum: "Bullish" | "Bearish" | "Neutral";
    sentiment: "Bullish" | "Bearish" | "Neutral";
    institutional_consensus: "Bullish" | "Bearish" | "Neutral";
  };
}

// From scripts/canonical_accuracy.py -- FinSight's one canonical
// backtested accuracy number, the same on every report (not this
// ticker's outcome, the whole pipeline's historical track record).
// Read from a git-committed artifact, not the live call tracker DB
// (which resets on this project's ephemeral-filesystem deploy
// targets) -- see report_data_builder.py's _load_track_record().
export interface TrackRecord {
  metric: string;
  methodology: string;
  n: number;
  model_accuracy_pct: number;
  model_ci_95: [number, number];
  always_buy_baseline_pct: number;
  always_buy_ci_95: [number, number];
  beats_baseline: boolean;
  summary_line: string;
  generated_at: string;
  reproduce: string;
}

// From app/reporting/calibrated_confidence.py -- UNLIKE TrackRecord
// above, this IS specific to this report: how often a call THIS TYPE
// (Buy/Hold/Sell), in THIS sector, has actually been right
// historically. null whenever there isn't enough sector-specific (or
// even overall-by-rating) sample size to back a real number.
export interface CalibratedConfidence {
  accuracy_pct: number;
  n: number;
  // How often the same call given to every stock in this scope would have been right.
  base_rate_pct: number;
  edge_pts: number;
  scope: "sector" | "overall";
  sector: string | null;
  rating: "Buy" | "Hold" | "Sell";
}

// From app/analysis/data_quality.py -- display-only; never changes the rating.
export interface DataQuality {
  score: number;
  level: "HIGH" | "MEDIUM" | "LOW";
  no_view: boolean;
  issues: string[];
  fields_present: number;
  fields_total: number;
}

// From app/analysis/risk_range.py -- size of a plausible move, not direction.
export interface RiskRangeBand {
  low: number;
  high: number;
  low_pct: number;
  high_pct: number;
}
export interface RiskRange {
  annualised_volatility_pct: number;
  current_price: number;
  coverage: string;
  ranges: Record<string, RiskRangeBand>;
  note: string;
}

export interface ReportData {
  currency?: string;
  currency_symbol?: string;
  filing_evidence_note?: string | null;
  recommendation?: RecommendationData;
  confidence_scores?: {
    "Overall Score"?: number | string;
    "Grounding (%)"?: number | string;
    "Retrieval (%)"?: number | string;
    "Citation Coverage (%)"?: number | string;
    "Completeness (%)"?: number | string;
  };
  signal_quality?: SignalQuality;
  track_record?: TrackRecord | null;
  calibrated_confidence?: CalibratedConfidence | null;
  data_quality?: DataQuality | null;
  risk_range?: RiskRange | null;
  narrative?: Partial<Record<NarrativeSection, string>>;
  market_earnings_snapshot?: MarketEarningsSnapshot;
  valuation_analysis?: ValuationAnalysis;
  financial_statement_analysis?: Record<string, number | string>;
  ratio_analysis?: Record<string, number | string>;
  growth_analysis?: Record<string, number | string>;
  institutional_consensus?: InstitutionalConsensus;
  news_sources?: NewsSources;
  // Powers ReportView.tsx's ticker-header subtitle only ("{name} ·
  // {sector}") -- deliberately just the two fields actually read there,
  // not a full mirror of StockOverview, since this comes from the
  // report pipeline's own company lookup, not the /overview endpoint.
  company_overview?: { name?: string | null; sector?: string | null };
  [key: string]: unknown;
}

export interface ResearchResult {
  ticker: string;
  mode: string;
  peer_ticker?: string | null;
  report_data: ReportData;
  normalized_financials?: string | null;
  raw_wacc?: number | null;
  tool_trace?: string[];
  llm_usage?: Record<string, number> | null;
}

// POST /v1/research/{job_id}/what-if's response shape (the "What-If: Adjust
// DCF Assumptions" sliders panel, app/valuation/what_if_dcf.py). `available` is the
// discriminant: when false, DCF simply isn't computable for this
// company (an expected, common case, not a failure) and no other
// field is guaranteed present. All *_pct fields are percentage-POINT
// units (e.g. 6.4 meaning 6.4%), matching the slider convention
// app/valuation/what_if_dcf.py's own comments describe.
export interface WhatIfResult {
  intrinsic_value: number;
  upside_percent: number;
  dcf_score: number;
  relative_score: number | null;
  composite_score: number | null;
  rating: "Buy" | "Hold" | "Sell" | "Insufficient Data";
  wacc_used: number;
  wacc_floored: boolean;
}

export interface WhatIfResponse {
  available: boolean;
  bounds?: {
    growth_rate_pct: { min: number; max: number };
    wacc_pct: { min: number; max: number };
    terminal_growth_pct: { min: number; max: number };
  };
  defaults?: {
    growth_rate_pct: number;
    wacc_pct: number;
    terminal_growth_pct: number;
  };
  used?: {
    growth_rate_pct: number;
    wacc_pct: number;
    terminal_growth_pct: number;
  };
  result?: WhatIfResult;
  // The composite-score formula/thresholds themselves (see
  // app/reporting/report_data_builder.py's own BUY_THRESHOLD/
  // SELL_THRESHOLD/DCF_WEIGHT/RELATIVE_WEIGHT/SCORE_CAP constants) --
  // sourced from the backend rather than re-typed here, so the
  // composite-score breakdown UI can never silently drift from the
  // real scoring formula.
  scoring?: {
    buy_threshold: number;
    sell_threshold: number;
    dcf_weight: number;
    relative_weight: number;
    score_cap: number;
  };
}

// POST /v1/research/{job_id}/model-compare's response shape -- an
// on-demand second opinion from 3 independent models re-interpreting
// the SAME already-computed evidence (not a re-run of the pipeline).
// rating is "Insufficient Data" (RatingBadge already supports this)
// when a model's response couldn't be parsed or the model was
// unreachable, same degrade-gracefully convention as everywhere else.
export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  intent: string | null;
  ticker: string | null;
  created_at: number;
}

export interface PortfolioFit {
  sector: string | null;
  current_allocation_pct: number | null;
  summary: string;
}

export interface ModelOpinion {
  label: string;
  model: string;
  rating: "Buy" | "Hold" | "Sell" | "Insufficient Data";
  confidence: number | null;
  reasoning: string;
}

export interface ModelConsensus {
  rating: "Buy" | "Hold" | "Sell" | "Insufficient Data";
  agree_count: number;
  total: number;
}

// GET /v1/research/backtest-accuracy's response shape -- this app's
// own measured Buy/Hold/Sell accuracy against real historical
// outcomes (scripts/phase2_backtest.py's saved results), the same
// number for every report (not per-ticker -- see backtest_stats.py's
// own docstring for why). secondary is an older, out-of-sample cohort
// shown for honesty, not hidden just because it scored lower.
export interface BacktestAccuracySummary {
  accuracy_pct: number;
  correct: number;
  scored: number;
  window_label: string;
  secondary: {
    accuracy_pct: number;
    correct: number;
    scored: number;
    window_label: string;
  } | null;
}

// GET /v1/scoreboard's response shape -- the live "does the model beat
// doing nothing" scoreboard (see app/reasoning/call_tracker.py). Every
// percentage/sample_size is null, not 0, when a window has zero scored
// checkpoints yet -- that distinction is what lets the frontend show
// "not enough data" instead of a misleading 0%.
export interface ScoreboardPrecision {
  correct: number;
  total: number;
  precision_pct: number | null;
}

export interface ScoreboardWindow {
  model_accuracy_pct: number | null;
  sample_size: number;
  pending_count: number;
  always_buy_accuracy_pct: number | null;
  always_hold_accuracy_pct: number | null;
  breakdown: {
    buy: ScoreboardPrecision;
    sell: ScoreboardPrecision;
    hold: ScoreboardPrecision;
  };
}

export interface ScoreboardResponse {
  windows: {
    "7": ScoreboardWindow;
    "30": ScoreboardWindow;
    "90": ScoreboardWindow;
  };
  generated_at: number;
}

// GET /v1/accuracy-tearsheet's response shape (see
// app/reporting/accuracy_tearsheet.py). Distinct from Scoreboard above:
// Scoreboard is live production calls in recent (7/30/90-day) windows;
// this is the one canonical BACKTESTED number (scripts/canonical_accuracy.py,
// a broad 1,000+ ticker historical evaluation, not live production
// traffic) plus, when Snowflake is configured, live per-sector/Buy-vs-
// Sell/trend-over-time breakdowns of that same backtest population.
export interface AccuracyTearsheetSource {
  file: string;
  n_scored: number;
  as_of_range: [string, string] | null;
}

export interface AccuracyTearsheetCanonical {
  metric: string;
  methodology: string;
  n: number;
  model_accuracy_pct: number;
  model_ci_95: [number, number];
  always_buy_baseline_pct: number;
  always_buy_ci_95: [number, number];
  beats_baseline: boolean;
  sources: AccuracyTearsheetSource[];
  live_tracker_n: number;
  live_tracker_note: string;
  generated_at: string;
  reproduce: string;
  summary_line: string;
}

// Each row is a tuple whose shape depends on which named query
// produced it -- see snowflake_accuracy_store.py's VALIDATION_QUERIES
// (precision_by_sector: [universe, n_calls, n_correct, precision_pct];
// buy_vs_sell_precision: [call, n_calls, n_correct, precision_pct];
// accuracy_trend_by_run_date: [run_date, n_calls, accuracy_pct]) --
// left as unknown[][] rather than named per-query types since the
// frontend only ever indexes into these positionally by column.
export interface AccuracyTearsheetResponse {
  available: boolean;
  canonical: AccuracyTearsheetCanonical | null;
  live_breakdowns: Record<string, unknown[][]> | null;
}

// GET /v1/stocks/{ticker}/overview's response shape -- powers
// web/src/app/stock/[ticker]/page.tsx's header/price-statistics/
// fundamentals/company-info cards. Every numeric field here is null
// when yfinance's `.info` didn't have it for this ticker (a wiring gap
// fixed, not a guarantee every ticker populates every field) -- see
// app/data/stock_overview.py's own docstring for exactly which paid-
// vendor-only fields (shareholding pattern, promoter pledge, industry
// P/E, ...) are deliberately NOT here at all.
export interface StockOverview {
  ticker: string;
  is_crypto: boolean;
  price: number;
  change_pct: number | null;
  previous_close: number | null;
  currency: string;
  company_name: string | null;
  sector: string | null;
  industry: string | null;
  market_cap: number | null;
  business_summary: string | null;
  website: string | null;
  employees: number | null;
  country: string | null;
  exchange: string | null;
  next_earnings_date: string | null;
  price_statistics: {
    open: number | null;
    day_high: number | null;
    day_low: number | null;
    fifty_two_week_high: number | null;
    fifty_two_week_low: number | null;
    volume: number | null;
    average_volume: number | null;
  };
  fundamentals: {
    trailing_pe: number | null;
    forward_pe: number | null;
    price_to_book: number | null;
    dividend_yield: number | null;
    book_value: number | null;
    debt_to_equity: number | null;
    trailing_eps: number | null;
    peg_ratio: number | null;
  };
  analyst: {
    target_mean_price: number | null;
    target_high_price: number | null;
    target_low_price: number | null;
    number_of_analyst_opinions: number | null;
  };
}

// GET /v1/stocks/{ticker}/nse's response shape -- NSE's own data for a
// .NS ticker (see app/data/nse_mcp_client.py). A section NSE couldn't
// supply is null; available is false when all of them are.
export interface NseSnapshot {
  available: boolean;
  // Set only by the public demo, whose numbers for this card are made up (see demo/respond.ts).
  sample?: boolean;
  quote: {
    price: number;
    change: number | null;
    change_pct: number | null;
    change_30d_pct: number | null;
    volume: number | null;
    value_crore: number | null;
    series: string | null;
    as_of: string | null;
  } | null;
  volume: {
    days: number;
    average: number;
    last: number;
    last_vs_average_pct: number | null;
    spike_days: number | null;
    last_date: string | null;
  } | null;
  corporate_actions: { ex_date: string; type: string; purpose: string }[] | null;
}

export type JobStatus = "queued" | "running" | "done" | "error";

// GET /v1/research/{job_id}'s real per-step progress signal, present
// only while status === "running" AND only for the hand_rolled
// orchestrator (see app/api/jobs.py's get_job_progress/_job_progress
// and main.py's own comment on this field) -- null whenever there's no
// real signal yet (job still in early setup, or running under
// langgraph, which keeps ResearchProgress.tsx's old simulated timer
// instead). plan is the REAL, dynamic tool list the planner chose for
// THIS question (see ResearchAgent.run()'s "__plan__:" sentinel), not
// a fixed list -- current is null only in the brief window between the
// plan sentinel firing and the first tool actually starting.
export interface JobProgress {
  plan: string[];
  completed: string[];
  current: string | null;
}

export interface JobResponse {
  job_id: string;
  status: JobStatus;
  question: string;
  orchestrator: string;
  result?: ResearchResult;
  error_code?: string;
  error_message?: string;
  progress?: JobProgress | null;
}

export interface ApiErrorBody {
  code: string;
  message: string;
}

// GET /v1/research/recent's list-row shape -- deliberately NOT the
// full ResearchResult/JobResponse (fetching every past report's full
// nested result just to render a list row would be wasteful); mirrors
// db.list_recent_jobs()'s SELECT columns exactly.
export interface ReportSummary {
  job_id: string;
  ticker: string;
  company_name: string | null;
  rating: string;
  started_at: number;
}

// GET /v1/watchlist's item shape. price/change_pct are null when that
// ticker's live quote fetch failed (see main.py's per-ticker
// try/except -- one bad symbol must not fail the whole list). rating
// is null when the user has never researched this ticker.
export interface WatchlistItem {
  ticker: string;
  price: number | null;
  change_pct: number | null;
  currency: string;
  rating: string | null;
  added_at: number;
  next_earnings_date: string | null;
  next_ex_dividend_date: string | null;
  last_dividend_amount: number | null;
  last_split: { date: string; ratio: number } | null;
}

// GET /v1/market/indices' item shape -- a fixed, curated list (see
// main.py's INDEX_LIST), not user-editable. price/change_pct are null
// when that index's quote fetch failed (same per-item isolation as
// WatchlistItem).
// GET /v1/companies/suggest's item shape -- powers the Watchlist
// add-ticker input's autocomplete dropdown.
export interface CompanySuggestion {
  ticker: string;
  name: string;
}

export interface IndexQuote {
  name: string;
  ticker: string;
  region: "india" | "global";
  currency: string;
  price: number | null;
  change_pct: number | null;
}

// GET /v1/market/fx's response shape -- the USD/INR currency tracker.
// rate/change_pct are null when the live FX quote fetch failed.
export interface FxRate {
  pair: string;
  rate: number | null;
  change_pct: number | null;
}

// GET /v1/corporate-actions/feed's item shape -- one upcoming event
// (earnings or ex-dividend) for a ticker on the watchlist and/or
// portfolio. See app/api/main.py's get_corporate_actions_feed: "all"
// scope unions both ticker sources, "portfolio" is holdings only.
export interface CorporateActionEvent {
  ticker: string;
  name: string;
  type: "earnings" | "ex_dividend";
  date: string;
}

export interface CorporateActionsFeedData {
  events: CorporateActionEvent[];
  scope: "all" | "portfolio";
}

// GET /v1/portfolio's item shape. Self-reported quantity/avg_cost --
// never synced from a real brokerage. market_value/unrealized_pnl are
// null when the live quote fetch failed (same per-item isolation as
// WatchlistItem/IndexQuote); cost_basis is always knowable since it
// only depends on the user's own reported quantity/avg_cost.
export interface PortfolioHolding {
  ticker: string;
  quantity: number;
  avg_cost: number;
  buy_date: string | null;
  price: number | null;
  change_pct: number | null;
  // Native currency this holding actually trades in (from its live
  // quote) -- price/cost_basis/market_value/today_pnl below are ALL in
  // this currency, never converted. Only PortfolioSummary's totals are
  // USD-converted (see its own "currency"/"mixed_currency" fields).
  currency: string;
  cost_basis: number;
  market_value: number | null;
  unrealized_pnl: number | null;
  unrealized_pnl_pct: number | null;
  today_pnl: number | null;
  // Live verdict from this ticker's latest completed report -- the
  // SAME lookup WatchlistItem's rating uses, so a holding whose call
  // has since flipped (e.g. to Sell) shows it here too.
  rating: string | null;
  added_at: number;
}

// GET /v1/news/market's item shape -- general market headlines, not
// tied to any one company (see app/reporting/news_client.py's
// fetch_market_news, distinct from the per-ticker company-news path).
export interface NewsArticle {
  headline: string;
  source: string;
  date: string;
  url: string;
  summary: string;
  // Only present on GET /v1/news/my-stocks' articles -- which tracked
  // ticker this headline came from, so the "On My Stocks" tab can show it.
  ticker?: string;
  // Only present on GET /v1/stocks/{ticker}/news's articles -- keyword-
  // matched risk categories (see app/reporting/news_client.py), not an
  // LLM/ML sentiment score.
  categories?: string[];
}

// GET /v1/market/movers' item shape -- a row in the Top Movers
// "Tracked Universe" (curated backtest tickers + every user's
// watchlist tickers, unioned globally -- see
// app/reasoning/market_movers.py's module docstring). NOT full-market
// coverage; the frontend must always label this clearly.
export interface MoverItem {
  ticker: string;
  name: string;
  price: number;
  change_pct: number;
  currency: string;
}

export interface MarketMoversData {
  gainers: MoverItem[];
  losers: MoverItem[];
}

// GET /v1/market/screener's per-row shape (app/reasoning/screener.py) --
// same Tracked Universe as MoverItem above, just with the extra
// fundamentals fields a screen filters/sorts on. Any of these besides
// ticker/name/currency/price can be null: Yahoo's batch quote endpoint
// doesn't cover every field for every ticker (e.g. no dividend_yield for
// a non-payer), and that's a real "unknown", not a 0.
export interface ScreenerRow {
  ticker: string;
  name: string;
  currency: string;
  price: number;
  change_pct: number | null;
  /** In `currency`. */
  market_cap: number | null;
  /** What the screener filters and sorts on. Null when there is no exchange rate. */
  market_cap_usd: number | null;
  pe_ratio: number | null;
  forward_pe: number | null;
  pb_ratio: number | null;
  dividend_yield: number | null;
  volume: number | null;
  avg_volume_3m: number | null;
  fifty_two_week_high: number | null;
  fifty_two_week_low: number | null;
}

export interface ScreenerData {
  results: ScreenerRow[];
  total_matched: number;
  universe_size: number;
}

// Every field optional/undefined -- an unset filter is simply omitted
// from the querystring the Screener component builds, not sent as null.
export interface ScreenerFilters {
  market_cap_min?: number;
  market_cap_max?: number;
  pe_max?: number;
  pb_max?: number;
  dividend_yield_min?: number;
  change_pct_min?: number;
  change_pct_max?: number;
  volume_min?: number;
}

// GET /v1/market/sentiment's response shape -- FinSight's OWN research
// sentiment (Buy vs Sell share of every distinct ticker's latest
// completed rating across all users), not a market-wide indicator.
// buy_pct/sell_pct are null when nothing has been rated yet.
export interface MarketSentiment {
  buy_pct: number | null;
  sell_pct: number | null;
  buy_count: number;
  hold_count: number;
  sell_count: number;
  total_rated: number;
}

// GET /v1/portfolio/analysis's response shape -- a rollup of each
// holding's ALREADY-completed report rating (never triggers new
// research itself), both by simple count and by USD-equivalent
// market-value weight. value_weighted_pct is null until at least one
// holding both has a rating AND a valid market value to weight by.
export interface PortfolioAnalysis {
  holdings_total: number;
  holdings_researched: number;
  rating_counts: { Buy: number; Hold: number; Sell: number };
  value_weighted_pct: { Buy: number; Hold: number; Sell: number } | null;
  unresearched_tickers: string[];
}

// GET /v1/portfolio/risk-overlay's response (app/analysis/vol_overlay.py): a volatility-targeting risk view of the user's
// self-reported holdings. Drawdown protection, not a return forecast -- `evidence.takeaway` and `disclaimer` say so and the
// card must always show them. `available: false` carries a plain-language `reason` instead of numbers.
export interface PortfolioRiskOverlay {
  available: boolean;
  reason?: string;
  realised_volatility_pct?: number;
  target_volatility_pct?: number;
  suggested_exposure_pct?: number;
  suggested_cash_pct?: number;
  max_drawdown_in_window_pct?: number;
  window_days?: number;
  evidence?: { market: string; takeaway: string; max_drawdown_cut: Record<string, string>; sharpe: Record<string, string> };
  disclaimer?: string;
  excluded_tickers?: string[];
  holdings_used?: string[];
}

// POST /v1/orders' response shape -- a simulated market order's
// instant fill. NO real broker, NO real money -- see
// db.execute_order's own docstring for the full boundary explanation.
// new_holding_quantity is the resulting position size after this
// order applied (0 if a SELL fully closed it out).
export interface OrderResult {
  order_id: string;
  ticker: string;
  side: "BUY" | "SELL";
  quantity: number;
  execution_price: number;
  currency: string;
  executed_at: number;
  new_holding_quantity: number;
}

// GET /v1/orders' item shape -- one row of order history. rationale is
// null for an order placed with no proposal behind it (e.g. this same
// form, or a bare "buy 5 AAPL" chat command) -- never a fabricated
// reason, see app/api/db.py's execute_order docstring.
export interface Order {
  order_id: string;
  ticker: string;
  side: "BUY" | "SELL";
  quantity: number;
  execution_price: number;
  currency: string;
  executed_at: number;
  rationale: string | null;
}

export interface PortfolioSummary {
  total_market_value: number | null;
  total_cost_basis: number | null;
  total_unrealized_pnl: number | null;
  total_unrealized_pnl_pct: number | null;
  total_today_pnl: number | null;
  total_today_pnl_pct: number | null;
  // Summary totals are always in this currency (USD), converted via a
  // live FX rate when a holding's own native currency differs --
  // mixed_currency flags that at least one holding needed conversion,
  // so the UI can label the total "(USD equiv.)" rather than implying
  // every holding actually trades in dollars. excluded_from_summary
  // flags a holding whose currency had no known FX rate (left out of
  // the totals entirely, still shown correctly on its own row).
  currency: string;
  mixed_currency: boolean;
  excluded_from_summary: boolean;
}

// GET /v1/stocks/{ticker}/insider-trades (app/data/insider_trades.py). value
// and price are null when a filing gives its price only as a footnote.
export interface InsiderSideTotal {
  trades: number;
  value: number | null;
}

export type InsiderTrades =
  | { available: false }
  | {
      available: true;
      since: string;
      bought: InsiderSideTotal;
      sold: InsiderSideTotal;
      trades: {
        date: string;
        side: "buy" | "sell";
        insider: string;
        role: string | null;
        other_filers: number;
        shares: number;
        price: number | null;
        value: number | null;
        planned: boolean;
        filing_url: string;
      }[];
    };
