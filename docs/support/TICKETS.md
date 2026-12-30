# Five real bugs, written up as support tickets

Written on 27 Dec 2026 from the commit history. The app had no ticket system, so the ticket numbers, wording and severity are
new; the bugs, causes and fixes are from the linked commits. Who was affected, and for how long, was not recorded.
"Checked again" is what happened when the fix's tests were run against the code just before the fix.

Severity is defined in [SOP.md](SOP.md).

| Ticket | Problem | Severity | Fix |
|---|---|---|---|
| FS-1 | Chat offers to buy the wrong stock | 1 | [`91aafec`](https://github.com/shivaumsharma/FinSight-AI/commit/91aafecfa7bee409663c76106bb6ba775ed889c5) |
| FS-2 | Production down after a deploy | 1 | [`89f8b78`](https://github.com/shivaumsharma/FinSight-AI/commit/89f8b782beab3fe21c35c5c1c7df3670b403f125) |
| FS-3 | Daily briefing fails right after a trade | 2 | [`d4c7938`](https://github.com/shivaumsharma/FinSight-AI/commit/d4c7938069574d96c269130f6c0b8511ee462fe8) |
| FS-4 | Failed reports score 100% complete | 2 | [`bd5852a`](https://github.com/shivaumsharma/FinSight-AI/commit/bd5852ac6e29803e190f4f0d844eb5f5c2e58af2) |
| FS-5 | Automated tests hang for 20 minutes | 3 | [`ec0f0d5`](https://github.com/shivaumsharma/FinSight-AI/commit/ec0f0d5f6c11ff81aac06f4106e42d7a8ef82a69) |

## FS-1: Chat offers to buy the wrong stock
- **Report:** After talking about AAPL, "buy 10 ZZZZ" gets the reply "Confirm: BUY 10 AAPL".
- **Impact:** A user who replies "yes" gets a stock they did not ask for. Alerts and watchlist changes had the same fault, and
  an alert set to trade on its own could have acted later with nobody watching. All trades in the app are simulated.
- **Root cause:** When a message names no known stock, chat reuses the last one discussed. That is right for "is it a good
  buy?" and wrong for an action. The code could not tell "named nothing" from "named something unknown".
- **Fix:** Actions now stop with "couldn't tell which stock" when the message names something that cannot be found. "Buy 10"
  after "how many AAPL shares?" still works.
- **Prevention:** Tests for orders, alerts and the watchlist. Rule: a guess may answer a question, never carry out an action.
- **Checked again:** the old code answers "BUY 10 AAPL" to "buy 10 ZZZZ" and sets the alert on AAPL. Current code passes.

## FS-2: Production down after a deploy
- **Report:** The 8 Oct 2026 deploy went red. Every start failed with "attempt to write a readonly database".
- **Impact:** The API could not start, so everything that needs it was down. The length of the outage was not recorded.
- **Root cause:** An earlier security change made the container run as a normal user. The server's data folder belongs to root,
  so the app could no longer write its database. The image worked alone; it failed only with the real folder attached.
- **Fix:** The container runs as root again. This is a rollback that gives up the security gain.
- **Prevention:** Before trying again, change the folder's owner first and test the image with a root-owned folder attached.
  **Still open.** The Dockerfile records it.
- **Checked again:** opening a root-owned SQLite file as a normal user gives the same error. The full image was not rebuilt.

## FS-3: Daily briefing fails right after a trade
- **Report:** Buy a stock, then ask for the daily briefing: error 500.
- **Impact:** No briefing for anyone whose total profit was exactly zero, which is normal just after a first purchase.
- **Root cause:** Python treats 0.0 as false. `if total_unrealized_pnl` read "zero profit" as "no value", left the percentage
  empty, and the briefing crashed when formatting it.
- **Fix:** Check `is not None`, in the calculation and again in the briefing.
- **Prevention:** A test for a holding at exactly zero. In review, question any bare `if number`.
- **Checked again:** the old code fails with `TypeError: unsupported format string passed to NoneType`. Current code passes.

## FS-4: Failed reports score 100% complete
- **Report:** A report whose every section says "Not available for this report" still shows a completeness of 100.
- **Impact:** Completeness is 20% of the overall score, which feeds the confidence shown to users, so failed reports looked
  more reliable than they were. Nothing crashed, so nothing raised an alarm.
- **Root cause:** The check looked for section headings, and the headings are always printed. It could never fail.
- **Fix:** Check the text of each section, and count the "not available" text as missing.
- **Prevention:** Tests with some and all sections failed. Rule: every quality check needs a test in which it fails.
- **Checked again:** 5 tests fail on the old code. All 18 in the file pass with the fix.

## FS-5: Automated tests hang for 20 minutes
- **Report:** The backend test job stopped at the price-stream tests twice, for 20 minutes each time.
- **Impact:** No test results, so no change could be checked. Live users could also have had connections that would not close.
- **Root cause:** On Python 3.11, `asyncio.wait_for` can lose a "stop" signal that arrives just as its timer ends, so the
  background task never stops. It did not happen on the newer Python used for development.
- **Fix:** Wait with `asyncio.wait`, which does not lose the signal.
- **Prevention:** Any test over two minutes now fails with a traceback. Reproduce faults on the version production uses.
- **Checked again** on Python 3.11.18: 4 of 6 runs hung (stopped after 40 seconds) before the fix, 0 of 6 after.
