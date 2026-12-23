import type { WhatIfResponse } from "@/lib/types";
import base from "./data/whatIf.json";

// Same maths as app/valuation/what_if_dcf.py for the one saved report with a DCF.
// whatIf.test.ts checks it against numbers the Python code produced.
const YEARS = 10;
const MAX_GROWTH = 0.3;
const MIN_SPREAD = 0.03;

// _DCF_UPSIDE_PCT_PERCENTILES in app/reporting/report_data_builder.py
const UPSIDE_PERCENTILES = [
  -244.7, -111.4, -94.1, -83.4, -74.9, -66.6, -57.3, -46.8, -37.3, -25.5, -13.5, -0.1, 15.8, 31.9, 54.1, 80.7, 116.4,
  167.5, 241.9, 428.6, 1000.0,
];

function percentileScore(value: number): number {
  const p = UPSIDE_PERCENTILES;
  const last = p.length - 1;
  if (value <= p[0]) return -100;
  if (value >= p[last]) return 100;
  const i = p.findIndex((x) => x > value) - 1;
  const position = i + (value - p[i]) / (p[i + 1] - p[i]);
  return ((position * 100) / last - 50) * 2;
}

function yearGrowth(year: number, initial: number, terminal: number): number {
  const mid = (initial + terminal) / 2;
  const stage1 = base.holdYears;
  const stage3 = Math.floor((YEARS - stage1) / 2);
  const stage2 = YEARS - stage1 - stage3;
  if (year <= stage1) return initial;
  if (year <= stage1 + stage2) return initial + ((mid - initial) * (year - stage1)) / stage2;
  return mid + ((terminal - mid) * (year - stage1 - stage2)) / stage3;
}

export function demoWhatIf(jobId: string, body: Record<string, unknown>): WhatIfResponse {
  if (jobId !== base.jobId) return { available: false };

  const pick = (key: keyof typeof base.defaults) => {
    const value = body[key];
    if (typeof value !== "number" || !Number.isFinite(value)) return base.defaults[key];
    return Math.min(Math.max(value, base.bounds[key].min), base.bounds[key].max);
  };
  const used = {
    growth_rate_pct: pick("growth_rate_pct"),
    wacc_pct: pick("wacc_pct"),
    terminal_growth_pct: pick("terminal_growth_pct"),
  };

  const terminal = used.terminal_growth_pct / 100;
  const initial = Math.min(used.growth_rate_pct / 100, MAX_GROWTH);
  const floored = used.wacc_pct / 100 - terminal < MIN_SPREAD;
  const wacc = floored ? terminal + MIN_SPREAD : used.wacc_pct / 100;

  let cashFlow = base.baseFcff;
  let enterpriseValue = 0;
  for (let year = 1; year <= YEARS; year++) {
    cashFlow *= 1 + yearGrowth(year, initial, terminal);
    enterpriseValue += cashFlow / (1 + wacc) ** year;
  }
  enterpriseValue += (cashFlow * (1 + terminal)) / (wacc - terminal) / (1 + wacc) ** YEARS;

  const intrinsic = (enterpriseValue - base.netDebt) / base.shares;
  const upside = ((intrinsic - base.price) / base.price) * 100;
  const dcfScore = percentileScore(upside);
  const { scoring } = base;
  const composite = scoring.dcf_weight * dcfScore + scoring.relative_weight * base.relativeScore;

  return {
    available: true,
    bounds: base.bounds,
    defaults: base.defaults,
    used,
    result: {
      intrinsic_value: intrinsic,
      upside_percent: upside,
      dcf_score: dcfScore,
      relative_score: base.relativeScore,
      composite_score: composite,
      rating: composite >= scoring.buy_threshold ? "Buy" : composite <= scoring.sell_threshold ? "Sell" : "Hold",
      wacc_used: wacc,
      wacc_floored: floored,
    },
    scoring,
  };
}
