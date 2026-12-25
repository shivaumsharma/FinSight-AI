import { expect, test, type Page } from "@playwright/test";

// The insider trades card appears on US stock pages only, and never gets in the way when the SEC has nothing to give.

const json = (body: unknown, status = 200) => ({ status, contentType: "application/json", body: JSON.stringify(body) });

const trade = (over: object) => ({
  date: "2026-12-22", side: "sell", insider: "NAKAMURA-VANDERBILT ALEXANDRINA CHRISTOPHERSON", other_filers: 2,
  role: "Executive Vice President, General Counsel and Corporate Secretary", shares: 1234567, price: 345.04,
  value: 425974997.68, planned: true, filing_url: "https://www.sec.gov/Archives/form4.xml", ...over,
});
const TRADES = {
  available: true, since: "2026-09-26",
  bought: { trades: 1, value: 50000 }, sold: { trades: 6, value: 2555849986 },
  trades: [...Array.from({ length: 6 }, () => trade({})), trade({ side: "buy", insider: "DOE JANE Q", role: "Director", planned: false })],
};

async function openStock(page: Page, ticker: string, insider: ReturnType<typeof json>) {
  const requests: string[] = [];
  await page.addInitScript(() => window.localStorage.setItem("finsight:onboarding-seen-v1", "1"));
  await page.route("**/api/**", (route) => route.fulfill(json({ message: "not mocked" }, 404)));
  await page.route("**/api/auth/me", (route) =>
    route.fulfill(json({ user_id: "u1", email: "trader@example.com", onboarding_completed: true, risk_tolerance: "Moderate" })),
  );
  const none = (...keys: string[]) => Object.fromEntries(keys.map((k) => [k, null]));
  await page.route("**/api/stock/*/overview", (route) =>
    route.fulfill(
      json({
        ticker, is_crypto: false, price: 345.67, change_pct: 0.95, previous_close: 342.43, currency: "USD",
        company_name: "Test Company Inc",
        ...none("sector", "industry", "market_cap", "business_summary", "website", "employees", "country", "exchange", "next_earnings_date"),
        price_statistics: none("open", "day_high", "day_low", "fifty_two_week_high", "fifty_two_week_low", "volume", "average_volume"),
        fundamentals: none("trailing_pe", "forward_pe", "price_to_book", "dividend_yield", "book_value", "debt_to_equity", "trailing_eps", "peg_ratio"),
        analyst: none("target_mean_price", "target_high_price", "target_low_price", "number_of_analyst_opinions"),
      }),
    ),
  );
  await page.route("**/api/stock/*/insider-trades", (route) => {
    requests.push(route.request().url());
    return route.fulfill(insider);
  });
  await page.goto(`/stock/${ticker}`);
  await expect(page.getByText("PRICE STATISTICS")).toBeVisible();
  return requests;
}

test("a US stock lists insider trades without scrolling sideways", async ({ page }, testInfo) => {
  await openStock(page, "AAPL", json(TRADES));
  const card = page.getByRole("region", { name: "Insider trades" });
  await expect(card.getByText("$2.56B (6 trades)")).toBeVisible();
  await expect(card.getByRole("link")).toHaveCount(5);
  await card.getByRole("button", { name: "SHOW ALL 7" }).click();
  await expect(card.getByRole("link", { name: "DOE JANE Q" })).toBeVisible();
  const { scroll, client } = await page.evaluate(() => ({
    scroll: document.documentElement.scrollWidth,
    client: document.documentElement.clientWidth,
  }));
  expect(scroll).toBeLessThanOrEqual(client + 1);
  await card.screenshot({ path: testInfo.outputPath("insider-trades.png") });
});

test("the page is fine without the card when the SEC is down", async ({ page }) => {
  await openStock(page, "AAPL", json({ available: false }));
  await expect(page.getByRole("status", { name: "Loading insider trades" })).toHaveCount(0);
  await expect(page.getByRole("region", { name: "Insider trades" })).toHaveCount(0);
});

test("an Indian stock never asks the SEC", async ({ page }) => {
  const requests = await openStock(page, "RELIANCE.NS", json(TRADES));
  await page.waitForLoadState("networkidle");
  expect(requests).toEqual([]);
});
