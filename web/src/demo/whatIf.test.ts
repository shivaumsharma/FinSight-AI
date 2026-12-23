import { expect, it } from "vitest";
import { demoWhatIf } from "./whatIf";
import base from "./data/whatIf.json";
import cases from "./data/whatIfCases.json";

it("matches the Python what-if results", () => {
  for (const [body, expected] of cases as [Record<string, number>, Record<string, number | string | boolean>][]) {
    const result = demoWhatIf(base.jobId, body).result!;
    for (const [key, value] of Object.entries(expected)) {
      const actual = result[key as keyof typeof result];
      if (typeof value === "number") expect(actual).toBeCloseTo(value, 6);
      else expect(actual).toBe(value);
    }
  }
});

it("clamps out-of-range and malformed input", () => {
  const wild = demoWhatIf(base.jobId, { growth_rate_pct: 1e9, wacc_pct: -5, terminal_growth_pct: "x" });
  expect(wild.used).toEqual({ growth_rate_pct: 30, wacc_pct: base.bounds.wacc_pct.min, terminal_growth_pct: 4 });
  expect(Number.isFinite(wild.result!.intrinsic_value)).toBe(true);
});

it("is unavailable for reports without a DCF", () => {
  expect(demoWhatIf("other", {})).toEqual({ available: false });
});
