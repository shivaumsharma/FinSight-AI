import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import InsiderTradesCard from "./InsiderTradesCard";
import type { InsiderTrades } from "@/lib/types";

type Available = Extract<InsiderTrades, { available: true }>;
const TRADE: Available["trades"][number] = {
  date: "2026-12-22", side: "sell", insider: "DOE JANE Q", role: "General Counsel", other_filers: 0,
  shares: 2480, price: 345.04, value: 855699.2, planned: true, filing_url: "https://www.sec.gov/Archives/a/form4.xml",
};
const DATA: Available = {
  available: true, since: "2026-09-26",
  bought: { trades: 0, value: 0 }, sold: { trades: 1, value: 855699.2 }, trades: [TRADE],
};

function reply(status: number, body: unknown) {
  const fn = vi.fn(() => Promise.resolve({ ok: status < 300, status, json: async () => body } as Response));
  vi.stubGlobal("fetch", fn);
  return fn;
}

afterEach(() => vi.unstubAllGlobals());

it("shows who traded, how much, when, and links to the filing", async () => {
  const fetchMock = reply(200, DATA);
  render(<InsiderTradesCard ticker="AAPL" />);
  expect(await screen.findByRole("link", { name: "DOE JANE Q" })).toHaveAttribute("href", TRADE.filing_url);
  expect(fetchMock).toHaveBeenCalledWith("/api/stock/AAPL/insider-trades");
  expect(screen.getByText("General Counsel · pre-planned (10b5-1)")).toBeInTheDocument();
  expect(screen.getByText("SELL")).toBeInTheDocument();
  expect(screen.getByText("2,480 sh @ $345.04")).toBeInTheDocument();
  expect(screen.getByText("Dec 22, 2026")).toBeInTheDocument();
  expect(screen.getByText("$855.7K (1 trade)")).toBeInTheDocument();
  expect(screen.getByText(/SEC Form 4 filings since Sep 26, 2026/)).toBeInTheDocument();
});

it("doesn't invent a price the filing didn't give", async () => {
  reply(200, { ...DATA, sold: { trades: 1, value: null }, trades: [{ ...TRADE, price: null, value: null }] });
  render(<InsiderTradesCard ticker="AAPL" />);
  expect(await screen.findByText("2,480 sh")).toBeInTheDocument();
  expect(screen.getByText("N/A (1 trade)")).toBeInTheDocument();
});

it("keeps a long list short until asked", async () => {
  reply(200, { ...DATA, trades: Array.from({ length: 8 }, () => TRADE) });
  render(<InsiderTradesCard ticker="AAPL" />);
  expect(await screen.findAllByRole("link")).toHaveLength(5);
  fireEvent.click(screen.getByRole("button", { name: "SHOW ALL 8" }));
  expect(screen.getAllByRole("link")).toHaveLength(8);
});

it("says so when nobody traded", async () => {
  reply(200, { ...DATA, sold: { trades: 0, value: 0 }, trades: [] });
  render(<InsiderTradesCard ticker="AAPL" />);
  expect(await screen.findByText(/No insider bought or sold shares/)).toBeInTheDocument();
});

it.each([
  ["the SEC has nothing", 200, { available: false }],
  ["the request fails", 503, {}],
])("renders nothing when %s", async (_name, status, body) => {
  reply(status, body);
  const { container } = render(<InsiderTradesCard ticker="AAPL" />);
  await waitFor(() => expect(container).toBeEmptyDOMElement());
});
