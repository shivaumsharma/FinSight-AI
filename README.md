# FinSight AI

An AI agent for equity research. Ask about a listed company and it plans which tools it needs, reads the company's real filings, runs a valuation and writes a sourced research report.

**[Open the demo](https://web-ten-blond-39.vercel.app)** (saved reports and a snapshot of market data, no login needed)

![The research agent screen](screenshots/research-agent.jpeg)

## What it does

- **Plans its own research:** an LLM planner picks the tools a question needs, such as market data, SEC and NSE filings, news sentiment or a DCF valuation, and skips the ones it doesn't.
- **Reads the real filings:** it pulls the relevant passages from live SEC EDGAR filings (US) and NSE announcements (India), so reports cite sources instead of relying on the model's memory.
- **Values the company:** a DCF model I wrote from scratch, with a Monte Carlo simulation to show how uncertain the value is.
- **Checks its own reports:** every report is scored for grounding and citations before it is shown.
- **Paper trading and voice:** a watchlist, a practice portfolio with no real money, and voice input.

## Key results

- Every report shows how its calls did against what the stock actually did over the next 12 months, next to an "always buy" baseline: 38.6% against 58.4% so far, across 1,907 calls.
- The backtest covers about 1,000 tickers and is built so it only uses data that was available on each date.
- Moving the local model to llama.cpp cut report writing from about 257 seconds to about 65 seconds on the same machine.
- I tested adding keyword search (BM25) to the filing search. It scored lower on my labeled questions, so the app still uses embeddings only.
- Over 1,000 automated tests run on every push.

## Cost and speed per report

| Average per report | |
|---|---|
| Time | 56 seconds |
| Tokens | 4,148 in, 676 out |
| Cost on the local model | $0 |
| Cost at Groq prices | about $0.002 (estimate) |

Measured over 6 reports on US companies with a local 7B model on my laptop, using saved filings. The Groq cost applies its price for gpt-oss-120b to the same token counts. Writing the report takes 32 of the 56 seconds. Every run is traced, and `python scripts/trace_summary.py` prints these averages.

## Training experiment

I also trained a small language model (Qwen2.5 1.5B) with reinforcement learning to answer Buy, Hold or Sell. It ran on two free Kaggle GPUs with DeepSpeed and vLLM, and is not used in the reports.

- Trying 32 answers per question instead of 2 raised the share of questions the model could learn from, from 28% to 90%.
- Two GPUs trained 1.54 times as fast as one.
- On 911 test companies, accuracy rose from 22.8% to 32.6%. Always answering Buy scores 60.4%.
- The gain came from saying Hold less often, not from picking better stocks. It is also no better than my earlier 7B model (32.5% against 43.6% on the same 117 examples).

The full numbers are in [section 11 of the evaluation](EVALUATION.md#11-verdict-model-fine-tune-grpo-and-sft).

## How it works

| Part | Built with |
|---|---|
| Research agent and API | Python, FastAPI, an LLM planner (hosted or local) |
| Filing search | ChromaDB with bge embeddings, optional BM25, SEC EDGAR, NSE India |
| Valuation and scoring | A from-scratch DCF, FinBERT sentiment, scikit-learn and XGBoost |
| Web app | Next.js, TypeScript |
| Tracing | OpenTelemetry, with time, tokens and cost for every step |
| Hosting | AWS, Terraform, a Helm chart for Kubernetes, Vercel for the demo |

## Run it locally

```bash
git clone https://github.com/shivaumsharma/FinSight-AI.git
cd FinSight-AI
pip install -r requirements.txt
cp .env.example .env   # add your API keys, see the file for details
python -m uvicorn app.api.main:app --port 8010 --env-file .env
```

In a second terminal:

```bash
cd web && npm install && npm run dev
```

Run the tests with `pytest app/tests/`. To run it on Kubernetes, see the [Helm steps](docs/DETAILS.md#deployment).

## More detail

- [Full project write-up](docs/DETAILS.md): every feature, the architecture, deployment and screenshots.
- [Five real bugs written up as support tickets](docs/support/TICKETS.md), with a [triage and escalation SOP](docs/support/SOP.md).
- [User acceptance test for the Screener](docs/uat/SCREENER.md): 10 cases and a sign-off sheet, not yet run.
- [How it was evaluated](EVALUATION.md): the accuracy method, the backtests and what didn't work.

Built by Shivaum Shekhar Sharma. Assisted by Claude.
