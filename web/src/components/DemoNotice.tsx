import Link from "next/link";
import BottomNav from "./BottomNav";
import { DEMO_SAVED_ON, REPO_URL, SAVED_REPORTS } from "@/lib/demoMode";

export function DemoBanner() {
  return (
    <div role="note" className="border-b border-warn/50 bg-card px-5 py-2 text-center font-mono text-[11px] text-warn">
      <strong>DEMO.</strong> Saved data, not live prices. Market data is from {DEMO_SAVED_ON}, and the portfolio is a
      sample.{" "}
      <a href={REPO_URL} target="_blank" rel="noopener noreferrer" className="underline hover:text-text">
        View the code
      </a>
    </div>
  );
}

export function SavedReportPicker({ onOpen }: { onOpen: (jobId: string) => void }) {
  return (
    <div className="mt-5">
      <p className="font-mono text-[10px] tracking-wide text-dim">OPEN A SAVED REPORT</p>
      <div className="mt-2 flex flex-col gap-2">
        {SAVED_REPORTS.map((r) => (
          <button
            key={r.jobId}
            type="button"
            onClick={() => onOpen(r.jobId)}
            className="flex items-center justify-between gap-3 rounded-lg border border-border bg-card px-3.5 py-3 text-left hover:border-accent"
          >
            <span className="min-w-0">
              <span className="block font-mono text-xs font-bold text-text">{r.name}</span>
              <span className="font-mono text-[10px] text-muted">{r.ticker}</span>
            </span>
            <span className="shrink-0 font-mono text-[10px] text-muted">{r.date}</span>
          </button>
        ))}
      </div>
    </div>
  );
}

export function SavedReportDate({ jobId }: { jobId: string }) {
  const report = SAVED_REPORTS.find((r) => r.jobId === jobId);
  if (!report) return null;
  return (
    <p className="mt-6 rounded-lg border border-border bg-card px-4 py-3 text-xs text-muted">
      Saved report from {report.date}. Its prices and figures are from that day.
    </p>
  );
}

export function DemoOffPage({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div className="min-h-screen bg-bg pb-safe-20">
      <div className="mx-auto max-w-2xl px-5 py-8">
        <h1 className="font-mono text-lg font-bold text-text">{title}</h1>
        <div className="mt-4 rounded-lg border border-border bg-card px-4 py-4 text-sm text-muted">{children}</div>
        <Link href="/" className="mt-4 inline-block font-mono text-xs font-bold text-accent hover:underline">
          &larr; BACK TO HOME
        </Link>
      </div>
      <BottomNav />
    </div>
  );
}
