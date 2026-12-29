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
- Over 1,000 automated tests run on every push.

## How it works

| Part | Built with |
|---|---|
| Research agent and API | Python, FastAPI, an LLM planner (hosted or local) |
| Filing search | ChromaDB, SEC EDGAR, NSE India |
| Valuation and scoring | A from-scratch DCF, FinBERT sentiment, scikit-learn and XGBoost |
| Web app | Next.js, TypeScript |
| Hosting | AWS, Terraform, Vercel for the demo |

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

Run the tests with `pytest app/tests/`.

## More detail

- [Full project write-up](docs/DETAILS.md): every feature, the architecture, deployment and screenshots.
- [Five real bugs written up as support tickets](docs/support/TICKETS.md), with a [triage and escalation SOP](docs/support/SOP.md).
- [User acceptance test for the Screener](docs/uat/SCREENER.md): 10 cases and a sign-off sheet, not yet run.
- [How it was evaluated](EVALUATION.md): the accuracy method, the backtests and what didn't work.

Built by Shivaum Shekhar Sharma. Assisted by Claude.
