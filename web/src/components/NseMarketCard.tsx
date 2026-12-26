"use client";

import { useEffect, useState } from "react";
import { currencySymbol } from "@/lib/currency";
import { NA, formatNumber, formatPercent, formatPrice } from "@/lib/numberFormat";
import { fmtCompactNumber } from "@/lib/stockFormat";
import type { NseSnapshot } from "@/lib/types";
import StatGrid from "./StatGrid";

// The exchange's clock, not the viewer's: "as of 10:37 am" only means something in IST.
const AS_OF = new Intl.DateTimeFormat("en-IN", {
  day: "numeric", month: "short", hour: "numeric", minute: "2-digit", timeZone: "Asia/Kolkata",
});
// Plain calendar dates. UTC, so a viewer west of it doesn't see the day before.
const DAY = new Intl.DateTimeFormat("en-IN", { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" });

// NSE's own numbers for an NSE-listed stock, from its official MCP servers
// (app/data/nse_mcp_client.py). Separate from the Yahoo-sourced cards above
// it, and labelled with its source, because the two can differ by a few
// minutes. Extra detail rather than core data, so if NSE is unreachable the
// card is simply absent.
export default function NseMarketCard({ ticker }: { ticker: string }) {
  const [data, setData] = useState<NseSnapshot | null>(null);
  const [error, setError] = useState(false);

  useEffect(() => {
    let current = true;
    fetch(`/api/stock/${encodeURIComponent(ticker)}/nse`)
      .then((r) => (r.ok ? r.json() : Promise.reject()))
      .then((d) => current && setData(d))
      .catch(() => current && setError(true));
    return () => {
      current = false;
    };
  }, [ticker]);

  if (error || (data && !data.available)) return null;
  if (!data) {
    return (
      <div className="mt-4" role="status" aria-busy="true" aria-label="Loading NSE market data">
        <div className="h-[140px] animate-pulse rounded-lg border border-border bg-card/60" />
      </div>
    );
  }

  const { quote, volume, corporate_actions: actions } = data;
  const symbol = currencySymbol("INR");

  return (
    <section className="mt-4" aria-label="NSE market data">
      <p className="mb-2 font-mono text-[10px] tracking-wide text-dim">
        NSE MARKET DATA
        {data.sample && <span className="ml-2 font-bold text-warn">SAMPLE DATA</span>}
      </p>
      <div className="flex flex-col gap-4 rounded-lg border border-border bg-card px-3.5 py-3">
        {quote && (
          <div className="flex flex-wrap items-baseline gap-x-2.5 gap-y-1 font-mono">
            <span className="text-lg font-bold text-text">{formatPrice(quote.price, symbol)}</span>
            {quote.change_pct !== null && (
              <span className={`text-xs font-bold ${quote.change_pct >= 0 ? "text-accent" : "text-danger"}`}>
                {formatPercent(quote.change_pct, { signed: true })}
              </span>
            )}
            {quote.as_of && <span className="text-[10px] text-dim">as of {AS_OF.format(new Date(quote.as_of))} IST</span>}
          </div>
        )}

        {(quote || volume) && (
          <StatGrid
            columns={3}
            items={[
              ...(quote
                ? [
                    { label: "Day Volume", value: fmtCompactNumber(quote.volume) },
                    {
                      label: "Traded Value",
                      value: quote.value_crore === null ? NA : `${symbol}${formatNumber(quote.value_crore)} Cr`,
                    },
                    { label: "30-Day Change", value: formatPercent(quote.change_30d_pct, { signed: true }) },
                  ]
                : []),
              ...(volume
                ? [
                    { label: `${volume.days}-Day Avg Volume`, value: fmtCompactNumber(volume.average) },
                    { label: "Last Session vs Avg", value: formatPercent(volume.last_vs_average_pct, { signed: true }) },
                    { label: "Volume Spike Days", value: formatNumber(volume.spike_days, 0) },
                  ]
                : []),
            ]}
          />
        )}

        {actions && actions.length > 0 && (
          <div>
            <p className="font-mono text-[10px] uppercase tracking-wide text-dim">Corporate Actions (Ex-Date)</p>
            <ul className="mt-1.5 flex flex-col gap-1.5">
              {actions.map((a, i) => (
                <li key={`${a.ex_date}-${i}`} className="flex items-baseline justify-between gap-3 font-mono text-xs">
                  <span className="min-w-0 break-words text-text">{a.purpose}</span>
                  <span className="shrink-0 text-[10px] text-muted">{DAY.format(new Date(a.ex_date))}</span>
                </li>
              ))}
            </ul>
          </div>
        )}

        <p className="text-[10px] text-dim">
          {data.sample
            ? "Made-up numbers that show how this card looks. They are not NSE data and say nothing about this stock."
            : "Source: NSE India. Quotes run 1-3 minutes behind the exchange. For information and education only, not investment advice."}
        </p>
      </div>
    </section>
  );
}
