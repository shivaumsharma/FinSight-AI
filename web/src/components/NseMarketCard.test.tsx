import { render, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import NseMarketCard from "./NseMarketCard";
import type { NseSnapshot } from "@/lib/types";

const SNAPSHOT: NseSnapshot = {
  available: true,
  quote: {
    price: 1206.1, change: 19.6, change_pct: 1.65, change_30d_pct: -8.77, volume: 3469895,
    value_crore: 415.85997596, series: "EQ", as_of: "2026-10-06T10:37:26+05:30",
  },
  volume: { days: 30, average: 12186886, last: 14254907, last_vs_average_pct: 16.97, spike_days: 1, last_date: "2026-10-05" },
  corporate_actions: [{ ex_date: "2024-10-28", type: "BONUS", purpose: "Bonus 1:1" }],
};

function reply(status: number, body: unknown) {
  const fn = vi.fn((url: string) => Promise.resolve({ ok: status < 300, status, url, json: async () => body } as Response));
  vi.stubGlobal("fetch", fn);
  return fn;
}

afterEach(() => vi.unstubAllGlobals());

it("shows NSE's quote in exchange time, volume, corporate actions and the source", async () => {
  const fetchMock = reply(200, SNAPSHOT);
  render(<NseMarketCard ticker="M&M.NS" />);
  expect(await screen.findByText("₹1,206.10")).toBeInTheDocument();
  expect(fetchMock).toHaveBeenCalledWith("/api/stock/M%26M.NS/nse");
  expect(screen.getByText("+1.65%")).toBeInTheDocument();
  expect(screen.getByText(/as of 6 Oct, 10:37\sam IST/i)).toBeInTheDocument();
  expect(screen.getByText("₹415.86 Cr")).toBeInTheDocument();
  expect(screen.getByText("+16.97%")).toBeInTheDocument();
  expect(screen.getByText("Bonus 1:1")).toBeInTheDocument();
  expect(screen.getByText("28 Oct 2024")).toBeInTheDocument();
  expect(screen.getByText(/Source: NSE India/)).toBeInTheDocument();
});

it("keeps the sections NSE did return when another is missing", async () => {
  reply(200, { ...SNAPSHOT, quote: null, corporate_actions: null });
  render(<NseMarketCard ticker="RELIANCE.NS" />);
  expect(await screen.findByText("30-Day Avg Volume")).toBeInTheDocument();
  expect(screen.queryByText("Traded Value")).not.toBeInTheDocument();
  expect(screen.queryByText(/Corporate Actions/)).not.toBeInTheDocument();
});

it.each([
  ["NSE has nothing", 200, { available: false, quote: null, volume: null, corporate_actions: null }],
  ["the request fails", 503, {}],
])("renders nothing when %s", async (_name, status, body) => {
  reply(status, body);
  const { container } = render(<NseMarketCard ticker="RELIANCE.NS" />);
  await waitFor(() => expect(container).toBeEmptyDOMElement());
});

it("labels made-up demo numbers and doesn't credit them to NSE", async () => {
  reply(200, { ...SNAPSHOT, sample: true });
  render(<NseMarketCard ticker="RELIANCE.NS" />);
  expect(await screen.findByText("SAMPLE DATA")).toBeInTheDocument();
  expect(screen.getByText(/They are not NSE data/)).toBeInTheDocument();
  expect(screen.queryByText(/Source: NSE India/)).not.toBeInTheDocument();
});
