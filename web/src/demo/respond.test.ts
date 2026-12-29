import { existsSync } from "node:fs";
import { afterEach, describe, expect, it, vi } from "vitest";
import { SAVED_REPORTS, findSavedReport } from "@/lib/demoMode";
import { demoResponse } from "./respond";

const API = "http://localhost:8000";
const get = async (path: string) => {
  const resp = await demoResponse(API + path);
  return { status: resp.status, body: await resp.json() };
};
const post = async (path: string, body?: unknown) => {
  const resp = await demoResponse(API + path, { method: "POST", body: body === undefined ? undefined : JSON.stringify(body) });
  return { status: resp.status, body: await resp.json() };
};

describe("saved reports", () => {
  it("each has its report, matching ticker and PDF", async () => {
    for (const r of SAVED_REPORTS) {
      const { status, body } = await get(`/v1/research/${r.jobId}`);
      expect(status).toBe(200);
      expect(body.result.ticker).toBe(r.ticker);
      expect(existsSync(`public/demo-reports/${r.jobId}.pdf`)).toBe(true);
    }
  });

  it.each([
    ["Should I buy AAPL?", "AAPL"],
    ["is apple a good stock", "AAPL"],
    ["Should I invest in RELIANCE.NS?", "RELIANCE.NS"],
    ["buy Bajaj Finance.", "BAJFINANCE.NS"],
  ])("%s opens %s", (question, ticker) => expect(findSavedReport(question)?.ticker).toBe(ticker));

  it.each(["", "Should I buy NVDA?", "pineapple futures"])("%j has no saved report", (q) =>
    expect(findSavedReport(q)).toBeUndefined()
  );

  it("refuses new research", async () => {
    expect((await post("/v1/research", { question: "NVDA" })).body.code).toBe("DEMO_MODE");
    expect((await post("/v1/research")).status).toBe(403);
  });
});

it("serves every stock page section it links to", async () => {
  for (const t of ["AAPL", "MSFT", "NVDA", "TSLA", "RELIANCE.NS", "BAJFINANCE.NS"]) {
    for (const s of ["overview", "financials?period=yearly", "insights", "events", "similar", "portfolio-fit"]) {
      expect((await get(`/v1/stocks/${t}/${s}`)).status, `${t} ${s}`).toBe(200);
    }
    for (const r of ["1mo", "3mo", "6mo", "1y", "2y", "5y"]) {
      expect((await get(`/v1/stocks/${t}/technicals?range=${r}`)).body.price_history.length).toBeGreaterThan(10);
    }
  }
});

it("shows the NSE card with sample numbers only", async () => {
  for (const t of ["RELIANCE.NS", "BAJFINANCE.NS"]) {
    expect((await get(`/v1/stocks/${t}/nse`)).body).toMatchObject({ available: true, sample: true });
  }
});

it("shows the same daily change for a stock everywhere, worked out from its previous close", async () => {
  type Row = { ticker: string; change_pct: number; today_pnl?: number; quantity?: number; price: number };
  const watchlist: Row[] = (await get("/v1/watchlist")).body.items;
  const holdings: Row[] = (await get("/v1/portfolio")).body.holdings;
  const screener: Row[] = (await get("/v1/market/screener?limit=500")).body.results;
  for (const t of ["AAPL", "MSFT", "NVDA", "TSLA", "RELIANCE.NS", "BAJFINANCE.NS"]) {
    const { price, previous_close, change_pct } = (await get(`/v1/stocks/${t}/overview`)).body;
    expect(change_pct, t).toBeCloseTo((price / previous_close - 1) * 100, 3);
    for (const row of [...watchlist, ...holdings].filter((r) => r.ticker === t)) expect(row.change_pct, t).toBe(change_pct);
    // The screener was saved moments apart from the rest.
    const listed = screener.find((r) => r.ticker === t)!;
    expect(Math.abs(listed.change_pct - change_pct), t).toBeLessThan(0.1);
    const held = holdings.find((r) => r.ticker === t);
    if (held) expect(held.today_pnl, t).toBeCloseTo(held.quantity! * (price - previous_close), 2);
  }
});

it("has the previous day on every chart, matching the stock page's previous close", async () => {
  for (const t of ["AAPL", "MSFT", "NVDA", "TSLA", "RELIANCE.NS", "BAJFINANCE.NS"]) {
    const { previous_close } = (await get(`/v1/stocks/${t}/overview`)).body;
    for (const r of ["1mo", "3mo", "6mo", "1y", "2y", "5y"]) {
      const day = (await get(`/v1/stocks/${t}/technicals?range=${r}`)).body.price_history.at(-2);
      expect(day.date, `${t} ${r}`).toBe("2026-12-22");
      expect(day.close, `${t} ${r}`).toBeCloseTo(previous_close, 1);
    }
  }
});

it("filters, sorts and limits the screener", async () => {
  const { body } = await get("/v1/market/screener?pe_max=20&sort_by=pe_ratio&sort_desc=false&limit=5");
  const pes = body.results.map((r: { pe_ratio: number }) => r.pe_ratio);
  expect(pes).toHaveLength(5);
  expect(Math.max(...pes)).toBeLessThanOrEqual(20);
  expect([...pes].sort((a, b) => a - b)).toEqual(pes);
});

it("compares the screener's market caps in dollars", async () => {
  const { body } = await get("/v1/market/screener?limit=500");
  const order = body.results.map((r: { ticker: string }) => r.ticker);
  expect(order[0]).toBe("AAPL");
  expect(order.indexOf("RELIANCE.NS")).toBeLessThan(order.indexOf("BAJFINANCE.NS"));
  const big = (await get("/v1/market/screener?market_cap_min=1000000000000")).body.results;
  expect(big.map((r: { currency: string }) => r.currency)).not.toContain("INR");
});

it("refuses writes and unknown data without throwing", async () => {
  expect((await post("/v1/orders", { ticker: "AAPL" })).status).toBe(403);
  expect((await demoResponse(`${API}/v1/watchlist/AAPL`, { method: "DELETE" })).status).toBe(403);
  expect((await get("/v1/stocks/ZZZZ/overview")).status).toBe(404);
  expect((await get("/v1/nope")).status).toBe(404);
  const bad = await demoResponse(`${API}/v1/research`, { method: "POST", body: "{" });
  expect(bad.status).toBe(403);
});

describe("proxyFetch", () => {
  afterEach(() => {
    vi.unstubAllEnvs();
    vi.unstubAllGlobals();
    vi.resetModules();
  });

  it.each([
    ["1", 0],
    ["", 1],
  ])("with the switch set to %j calls the backend %i times", async (flag, calls) => {
    vi.stubEnv("NEXT_PUBLIC_FINSIGHT_DEMO", flag);
    const fetchMock = vi.fn(async () => new Response("{}"));
    vi.stubGlobal("fetch", fetchMock);
    vi.resetModules();
    const { proxyFetch } = await import("@/lib/proxyFetch");
    expect((await proxyFetch(`${API}/v1/auth/me`)).status).toBe(200);
    expect(fetchMock).toHaveBeenCalledTimes(calls);
  });
});
