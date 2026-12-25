import { expect, test, type Page } from "@playwright/test";

// The NSE card appears on Indian stock pages only, and never gets in the way when NSE has nothing to give.

const json = (body: unknown, status = 200) => ({ status, contentType: "application/json", body: JSON.stringify(body) });

const SNAPSHOT = {
  available: true,
  quote: {
    price: 1206.1, change: 19.6, change_pct: 1.65, change_30d_pct: -8.77, volume: 3469895,
    value_crore: 415.85997596, series: "EQ", as_of: "2026-10-06T10:37:26+05:30",
  },
  volume: { days: 30, average: 12186886, last: 14254907, last_vs_average_pct: 16.97, spike_days: 1, last_date: "2026-10-05" },
  corporate_actions: [
    { ex_date: "2026-01-16", type: "DIVIDEND", purpose: "Interim Dividend Rs 11 Per Share/ Special Dividend Rs 46 Per Share" },
    { ex_date: "2024-10-28", type: "BONUS", purpose: "Bonus 1:1" },
  ],
};

async function openStock(page: Page, ticker: string, nse: ReturnType<typeof json>) {
  const nseRequests: string[] = [];
  await page.addInitScript(() => window.localStorage.setItem("finsight:onboarding-seen-v1", "1"));
  await page.route("**/api/**", (route) => route.fulfill(json({ message: "not mocked" }, 404)));
  await page.route("**/api/auth/me", (route) =>
    route.fulfill(json({ user_id: "u1", email: "trader@example.com", onboarding_completed: true, risk_tolerance: "Moderate" })),
  );
  const none = (...keys: string[]) => Object.fromEntries(keys.map((k) => [k, null]));
  await page.route("**/api/stock/*/overview", (route) =>
    route.fulfill(
      json({
        ticker, is_crypto: false, price: 1205, change_pct: 1.57, previous_close: 1186.4,
        currency: ticker.endsWith(".NS") ? "INR" : "USD", company_name: "Test Company Limited",
        ...none("sector", "industry", "market_cap", "business_summary", "website", "employees", "country", "exchange", "next_earnings_date"),
        price_statistics: none("open", "day_high", "day_low", "fifty_two_week_high", "fifty_two_week_low", "volume", "average_volume"),
        fundamentals: none("trailing_pe", "forward_pe", "price_to_book", "dividend_yield", "book_value", "debt_to_equity", "trailing_eps", "peg_ratio"),
        analyst: none("target_mean_price", "target_high_price", "target_low_price", "number_of_analyst_opinions"),
      }),
    ),
  );
  await page.route("**/api/stock/*/nse", (route) => {
    nseRequests.push(route.request().url());
    return route.fulfill(nse);
  });
  await page.goto(`/stock/${ticker}`);
  await expect(page.getByText("PRICE STATISTICS")).toBeVisible();
  return nseRequests;
}

test("an NSE stock shows the exchange's own data without scrolling sideways", async ({ page }, testInfo) => {
  await openStock(page, "RELIANCE.NS", json(SNAPSHOT));
  const card = page.getByRole("region", { name: "NSE market data" });
  await expect(card.getByText("₹1,206.10")).toBeVisible();
  await expect(card.getByText(/10:37\sam IST/i)).toBeVisible();
  await expect(card.getByText("Bonus 1:1")).toBeVisible();
  await expect(card.getByText(/Source: NSE India/)).toBeVisible();
  const { scroll, client } = await page.evaluate(() => ({
    scroll: document.documentElement.scrollWidth,
    client: document.documentElement.clientWidth,
  }));
  expect(scroll).toBeLessThanOrEqual(client + 1);
  await card.screenshot({ path: testInfo.outputPath("nse-card.png") });
});

test("the page is fine without the card when NSE is down", async ({ page }) => {
  await openStock(page, "RELIANCE.NS", json({ available: false, quote: null, volume: null, corporate_actions: null }));
  await expect(page.getByRole("status", { name: "Loading NSE market data" })).toHaveCount(0);
  await expect(page.getByRole("region", { name: "NSE market data" })).toHaveCount(0);
});

test("a US stock never asks NSE", async ({ page }) => {
  const nseRequests = await openStock(page, "AAPL", json(SNAPSHOT));
  await page.waitForLoadState("networkidle");
  expect(nseRequests).toEqual([]);
  await expect(page.getByRole("region", { name: "NSE market data" })).toHaveCount(0);
});

test("a ticker containing & reaches the backend encoded once", async ({ page }) => {
  const nseRequests = await openStock(page, "M&M.NS", json(SNAPSHOT));
  await expect(page.getByRole("region", { name: "NSE market data" })).toBeVisible();
  expect(new URL(nseRequests[0]).pathname).toBe("/api/stock/M%26M.NS/nse");
});
