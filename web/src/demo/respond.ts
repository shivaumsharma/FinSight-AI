import { SAVED_REPORTS, findSavedReport } from "@/lib/demoMode";
import type { CompanySuggestion, NseSnapshot, ScreenerRow } from "@/lib/types";
import { demoWhatIf } from "./whatIf";
import snapshotJson from "./data/snapshot.json";

// Answers every backend request from saved responses. Server-side only; reached through proxyFetch.
const snapshot = snapshotJson as unknown as Record<string, unknown>;
const names = SAVED_REPORTS.map((r) => r.name).join(", ");

const DEMO_USER = {
  user_id: "demo",
  email: null,
  created_at: null,
  jobs_used_today: 0,
  daily_limit: 0,
  reset_at: null,
  total_reports: SAVED_REPORTS.length,
  session_expires_at: null,
  risk_tolerance: "Moderate",
  waitlist_features: [],
  display_name: "guest",
  onboarding_completed: true,
  investment_goal: null,
  investment_horizon: null,
  interested_in_crypto: false,
  interested_in_real_estate: false,
};

// NSE's terms don't allow republishing its data, so the demo shows its card with made-up round numbers, labelled as such.
const NSE_SAMPLE: NseSnapshot = {
  available: true,
  sample: true,
  quote: {
    price: 1000, change: 10, change_pct: 1, change_30d_pct: 5, volume: 10_000_000, value_crore: 1000, series: "EQ", as_of: null,
  },
  volume: { days: 30, average: 8_000_000, last: 10_000_000, last_vs_average_pct: 25, spike_days: 2, last_date: null },
  corporate_actions: [{ ex_date: "2026-01-01", type: "DIVIDEND", purpose: "Example dividend - Rs 10 Per Share" }],
};

function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
}

function off(message: string, status = 403): Response {
  return json({ code: "DEMO_MODE", message }, status);
}

function parseBody(init?: RequestInit): Record<string, unknown> {
  try {
    const body = JSON.parse(String(init?.body ?? "{}"));
    return body && typeof body === "object" ? body : {};
  } catch {
    return {};
  }
}

const SCREENER_FILTERS: [string, keyof ScreenerRow, "min" | "max"][] = [
  ["market_cap_min", "market_cap_usd", "min"],
  ["market_cap_max", "market_cap_usd", "max"],
  ["pe_max", "pe_ratio", "max"],
  ["pb_max", "pb_ratio", "max"],
  ["dividend_yield_min", "dividend_yield", "min"],
  ["change_pct_min", "change_pct", "min"],
  ["change_pct_max", "change_pct", "max"],
  ["volume_min", "volume", "min"],
];

function screener(params: URLSearchParams): Response {
  const saved = snapshot["/v1/market/screener"] as { results: ScreenerRow[]; universe_size: number };
  const { rate: rupeesPerDollar } = snapshot["/v1/market/fx"] as { rate: number };
  const universe = saved.results.map((row) => ({
    ...row,
    market_cap_usd: row.market_cap === null ? null : row.currency === "INR" ? row.market_cap / rupeesPerDollar : row.market_cap,
  }));
  let rows = universe.filter((row) =>
    SCREENER_FILTERS.every(([param, field, kind]) => {
      const raw = params.get(param);
      const limit = Number(raw);
      if (!raw || Number.isNaN(limit)) return true;
      const value = row[field];
      if (typeof value !== "number") return false;
      return kind === "min" ? value >= limit : value <= limit;
    })
  );
  const requested = params.get("sort_by") || "market_cap";
  const sortBy = (requested === "market_cap" ? "market_cap_usd" : requested) as keyof ScreenerRow;
  const direction = params.get("sort_desc") === "false" ? 1 : -1;
  rows = rows.sort((a, b) => {
    const [x, y] = [a[sortBy], b[sortBy]];
    if (x == null || y == null) return x == null ? (y == null ? 0 : 1) : -1;
    return (x < y ? -1 : x > y ? 1 : 0) * direction;
  });
  return json({
    results: rows.slice(0, Number(params.get("limit")) || 50),
    total_matched: rows.length,
    universe_size: saved.universe_size,
  });
}

function suggest(query: string): Response {
  const q = query.trim().toLowerCase();
  const { results } = snapshot["/v1/market/screener"] as { results: ScreenerRow[] };
  const suggestions: CompanySuggestion[] = q
    ? results
        .filter((r) => r.ticker.toLowerCase().startsWith(q) || r.name.toLowerCase().includes(q))
        .slice(0, 8)
        .map(({ ticker, name }) => ({ ticker, name }))
    : [];
  return json({ suggestions });
}

export async function demoResponse(input: string, init?: RequestInit): Promise<Response> {
  const url = new URL(input);
  const path = decodeURIComponent(url.pathname);
  const params = url.searchParams;
  const method = (init?.method ?? "GET").toUpperCase();

  if (method === "POST") {
    if (path === "/v1/research") {
      const saved = findSavedReport(String(parseBody(init).question ?? ""));
      if (saved) return json({ job_id: saved.jobId, saved: true });
      return off(`New research is off in this demo. Saved reports: ${names}.`);
    }
    const whatIf = path.match(/^\/v1\/research\/([^/]+)\/what-if$/);
    if (whatIf) return json(demoWhatIf(whatIf[1], parseBody(init)));
    const share = path.match(/^\/v1\/research\/([^/]+)\/pdf\/share$/);
    if (share && SAVED_REPORTS.some((r) => r.jobId === share[1])) {
      return json({ url: `/v1/research/${share[1]}/pdf`, expires_at: null });
    }
    if (path === "/v1/orders") return off("Paper trading is off in this demo.");
    if (path === "/v1/chat") return off("Chat is off in this demo.");
  }
  if (method !== "GET") return off("Changes are off in this demo.");

  if (path === "/v1/auth/me") return json(DEMO_USER);
  if (path === "/v1/chat/history") return json({ messages: [] });
  if (path.startsWith("/v1/news/")) return json({ articles: [] });
  if (path === "/v1/companies/suggest") return suggest(params.get("q") ?? "");
  if (path === "/v1/market/screener") return screener(params);
  if (path === "/v1/market/movers") {
    const limit = Number(params.get("limit")) || 5;
    const movers = snapshot[path] as { gainers: unknown[]; losers: unknown[] };
    return json({ gainers: movers.gainers.slice(0, limit), losers: movers.losers.slice(0, limit) });
  }

  if (/^\/v1\/stocks\/[^/]+\.NS\/nse$/.test(path)) return json(NSE_SAMPLE);

  if (path.endsWith("/technicals")) {
    const charts = (await import("./data/charts.json")).default as Record<string, unknown>;
    const chart = charts[`${path}?range=${params.get("range") || "1y"}`];
    return chart ? json(chart) : off("This chart isn't saved in the demo.", 404);
  }

  params.delete("limit");
  const query = params.toString();
  const body = snapshot[query ? `${path}?${query}` : path];
  if (body !== undefined) return json(body);
  if (path.endsWith("/overview")) {
    return off("This stock isn't saved in the demo. Try AAPL, MSFT, NVDA, TSLA, RELIANCE.NS or BAJFINANCE.NS.", 404);
  }
  return off("This isn't saved in the demo.", 404);
}
