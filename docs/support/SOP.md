# SOP: triage and escalation

**Owner:** the maintainer. **Use it for:** any report that FinSight is broken or wrong. **Review:** after every severity 1.

There is one maintainer and no on-call team, so the times are targets, not promises to users.

## 1. Log it (5 minutes)
Open a ticket with: what the user did, what they expected, what happened, when (with time zone), stock ticker, browser or phone.
Never ask for a password. Leave portfolio details and chat text out unless the problem cannot be explained without them.

## 2. Set the severity

| | Means | Example | First response | Next update |
|---|---|---|---|---|
| **1** | Down, data exposed or lost, or the app acts wrongly for the user | FS-1, FS-2 | 1 hour | every 2 hours |
| **2** | A main feature fails, or shows a wrong number, for some users | FS-3, FS-4 | 1 working day | daily |
| **3** | There is a workaround, or only developers are affected | FS-5 | 3 working days | weekly |

A wrong number is never severity 3: people may act on it. If unsure, choose the higher level and lower it later.

## 3. First checks (15 minutes)
1. **Is it up?** Open `/health` on the API and load the website.
2. **Is it us?** Yahoo Finance, SEC, NSE, Finnhub, Sarvam and the model host can each fail. One empty section on a page that
   otherwise works usually means a supplier. A supplier fault on its own should not cause a 500; if it does, that is our bug.
3. **What changed?** `git log --oneline -10` on `main`, and the time of the last deploy.
4. **Can you repeat it?** Same steps, same ticker, same Python version as production (3.11).
5. **Who else?** One user, one ticker, or everyone?

## 4. Act
- **Severity 1:** stop the harm before finding the cause. Roll back to the last good version, or turn the feature off
  (`NSE_MCP_ENABLED=false` for the NSE card).
- **Others:** write a test that fails because of the bug, then fix it.

## 5. Escalate

| When | To |
|---|---|
| Severity 1 not contained in 1 hour | The hosting provider's support, with times and error text |
| A supplier is down for over 1 hour | The supplier's status page or support. Tell users which section is affected |
| Personal data may be exposed | **Straight away:** the maintainer, who decides on legal duties. GDPR Article 33 can require telling the authority within 72 hours. Save the logs and change exposed keys |
| The fix needs a product decision | The maintainer, with two options and a recommendation |

Hand over: ticket, severity, what was tried, what was ruled out, the next step.

## 6. Close
Close when the fix is live, the original steps work, the full test suite passes and the reporter has been told. Then record
impact, root cause, fix, prevention and commit, as in [TICKETS.md](TICKETS.md). For severity 1, do it within 2 working days.
