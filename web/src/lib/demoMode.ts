// Set NEXT_PUBLIC_FINSIGHT_DEMO=1 at build time to serve saved data instead of calling the backend.
export const DEMO_MODE = process.env.NEXT_PUBLIC_FINSIGHT_DEMO === "1";

export const DEMO_SAVED_ON = "23 December 2026";
export const REPO_URL = "https://github.com/shivaumsharma/FinSight-AI";

export interface SavedReport {
  jobId: string;
  ticker: string;
  name: string;
  date: string;
  aliases: string[];
}

export const SAVED_REPORTS: SavedReport[] = [
  {
    jobId: "0f38c6d1-2fd5-4245-9db9-af29c236fb3a",
    ticker: "AAPL",
    name: "Apple",
    date: "8 August 2026",
    aliases: ["aapl", "apple"],
  },
  {
    jobId: "b4b62c06-a523-497d-ac7d-abc28c3e62c8",
    ticker: "RELIANCE.NS",
    name: "Reliance Industries",
    date: "8 August 2026",
    aliases: ["reliance.ns", "reliance", "reliance industries"],
  },
  {
    jobId: "30ff0ef1-3902-4234-b8dd-7e59ff4141f0",
    ticker: "BAJFINANCE.NS",
    name: "Bajaj Finance",
    date: "2 August 2026",
    aliases: ["bajfinance.ns", "bajfinance", "bajaj finance"],
  },
];

export function findSavedReport(question: string): SavedReport | undefined {
  const text = ` ${question.toLowerCase().replace(/[^a-z0-9.]+/g, " ").replace(/\.(?= |$)/g, "")} `;
  return SAVED_REPORTS.find((r) => r.aliases.some((a) => text.includes(` ${a} `)));
}
