"use client";

import { useEffect, useState } from "react";
import { formatCompactMoney, formatNumber, formatPrice } from "@/lib/numberFormat";
import type { InsiderSideTotal, InsiderTrades } from "@/lib/types";
import StatGrid from "./StatGrid";

const COLLAPSED_ROWS = 5;
// Plain calendar dates. UTC, so a viewer west of it doesn't see the day before.
const DAY = new Intl.DateTimeFormat("en-US", { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" });

const total = ({ trades, value }: InsiderSideTotal) =>
  `${formatCompactMoney(value)} (${trades} ${trades === 1 ? "trade" : "trades"})`;

// What a US company's own executives and directors bought and sold, from the
// Form 4s they file with the SEC (app/data/insider_trades.py). Extra detail
// rather than core data, so if the SEC is unreachable the card is simply absent.
export default function InsiderTradesCard({ ticker }: { ticker: string }) {
  const [data, setData] = useState<InsiderTrades | null>(null);
  const [error, setError] = useState(false);
  const [expanded, setExpanded] = useState(false);

  useEffect(() => {
    let current = true;
    fetch(`/api/stock/${encodeURIComponent(ticker)}/insider-trades`)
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
      <div className="mt-4" role="status" aria-busy="true" aria-label="Loading insider trades">
        <div className="h-[140px] animate-pulse rounded-lg border border-border bg-card/60" />
      </div>
    );
  }

  const { trades, bought, sold } = data;
  const since = DAY.format(new Date(data.since));
  const shown = expanded ? trades : trades.slice(0, COLLAPSED_ROWS);

  return (
    <section className="mt-4" aria-label="Insider trades">
      <p className="mb-2 font-mono text-[10px] tracking-wide text-dim">INSIDER TRADES</p>
      <div className="flex flex-col gap-4 rounded-lg border border-border bg-card px-3.5 py-3">
        {trades.length === 0 ? (
          <p className="text-xs text-muted">No insider bought or sold shares on the open market in filings since {since}.</p>
        ) : (
          <>
            <StatGrid
              items={[
                { label: "Bought", value: total(bought) },
                { label: "Sold", value: total(sold) },
              ]}
            />
            <ul className="flex flex-col gap-3">
              {shown.map((t, i) => (
                <li key={`${t.filing_url}-${i}`} className="flex items-baseline justify-between gap-3 font-mono">
                  <div className="min-w-0">
                    <a
                      href={t.filing_url}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="break-words text-xs font-bold text-text underline decoration-dotted underline-offset-2 hover:text-accent"
                    >
                      {t.insider}
                    </a>
                    <div className="break-words text-[10px] text-muted">
                      {[t.role, t.other_filers > 0 && `+${t.other_filers} joint`, t.planned && "pre-planned (10b5-1)"]
                        .filter(Boolean)
                        .join(" · ")}
                    </div>
                  </div>
                  <div className="shrink-0 text-right">
                    <div className="text-xs">
                      <span className={`font-bold ${t.side === "buy" ? "text-accent" : "text-danger"}`}>
                        {t.side === "buy" ? "BUY" : "SELL"}
                      </span>{" "}
                      <span className="text-text">{formatCompactMoney(t.value)}</span>
                    </div>
                    <div className="text-[10px] text-muted">
                      {formatNumber(t.shares, 0)} sh{t.price !== null && ` @ ${formatPrice(t.price)}`}
                    </div>
                    <div className="text-[10px] text-dim">{DAY.format(new Date(t.date))}</div>
                  </div>
                </li>
              ))}
            </ul>
            {trades.length > COLLAPSED_ROWS && (
              <button
                type="button"
                aria-expanded={expanded}
                onClick={() => setExpanded(!expanded)}
                className="self-start py-1 font-mono text-[10px] font-bold text-muted hover:text-accent"
              >
                {expanded ? "SHOW FEWER" : `SHOW ALL ${trades.length}`}
              </button>
            )}
          </>
        )}

        <p className="text-[10px] text-dim">
          Source: SEC Form 4 filings since {since}. Open-market trades only; grants, option exercises and tax
          withholding are left out. Insiders sell for many reasons, so a sale alone is not a warning sign.
        </p>
      </div>
    </section>
  );
}
