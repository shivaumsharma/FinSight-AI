# UAT: Stock Screener

**Goal:** can people who did not build it find stocks with the Screener and trust what it shows?
**Where:** <https://web-ten-blond-39.vercel.app> → Home → "SCREENER →" beside Top Movers. No login. Prices are saved, not live.
**Testers:** 3 to 5 people, working alone. About 15 minutes each. Clear all filters between cases unless told otherwise.
**Rule:** write what you saw, even if it seems like your mistake. If you are confused, that is a result.

| # | Do this | You should see |
|---|---|---|
| 1 | Open the Screener from Home, without help | A list of companies and "99 OF 99 TRACKED" |
| 2 | Set P/E MAX to 15 | 29 companies. Every P/E shown is 15 or less |
| 3 | Keep P/E MAX 15 and set DIV YIELD MIN % to 3 | 8 companies. Each one meets both limits |
| 4 | Clear both boxes | "99 OF 99 TRACKED" again |
| 5 | Set P/E MAX to 1 | "0 OF 99 TRACKED" and a clear message that nothing matches |
| 6 | Set DAY CHANGE MAX % to -2 | Only companies that fell 2% or more: MSTR and UPST |
| 7 | Sort by Dividend Yield, then press the arrow button | KHC first, then the lowest yields first |
| 8 | Sort by Market Cap, largest first | Companies in order of true size, whatever their currency |
| 9 | Set P/E MAX to 15, open any company, then go back with the page's BACK link | The same price on both pages, then your filtered list again |
| 10 | On your own phone, open the Screener, hide the filters and scroll the list | Everything readable, no sideways scrolling, buttons easy to press |

## Results
Fill in P (pass), F (fail) or B (could not test). Blank means not run.

| # | Tester 1 | Tester 2 | Tester 3 | Tester 4 | Tester 5 | What happened (for any F or B) |
|---|---|---|---|---|---|---|
| 1 | | | | | | |
| 2 | | | | | | |
| 3 | | | | | | |
| 4 | | | | | | |
| 5 | | | | | | |
| 6 | | | | | | |
| 7 | | | | | | |
| 8 | | | | | | |
| 9 | | | | | | |
| 10 | | | | | | |

**Ask everyone afterwards:** What was the hardest part? Was any number unclear? Would you trust this list?

## Sign-off
Accept if cases 1 to 7 pass for every tester and no open failure shows a wrong number.

| | |
|---|---|
| Version tested (commit) | |
| Dates | |
| Testers (initials are enough) | |
| Passed / failed / not run | |
| Open problems, with ticket numbers | |
| Decision: accept / accept with conditions / reject | |
| Signed by, role, date | |
