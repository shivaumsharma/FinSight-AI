"""
company_resolver.py

Detects and resolves company mentions in free text against SEC's real,
comprehensive company/ticker list (~10,000 US-listed companies) --
not a small hardcoded handful. Deterministic (regex extraction + fuzzy
string matching), not LLM-based: entity resolution against a known,
enumerable universe is a lookup problem, and an LLM is an unreliable
way to spell a ticker (same philosophy as sec_edgar_client.py).

How it works
------------
1. Raw ticker tokens ("AAPL", "NFLX") are validated against the real
   ticker universe, not a 5-item list.
2. A small alias table covers companies whose common name doesn't
   resemble their SEC registrant name closely enough for fuzzy
   matching to find on its own (Google -> Alphabet Inc./GOOGL).
3. Capitalized word-runs in the question ("Apple", "NVIDIA's",
   "Bank of America") are extracted as company-name candidates and
   fuzzy-matched against all ~10,000 SEC company titles. A high
   similarity threshold does the work that a hand-built stopword list
   would otherwise need to do -- instruction verbs like "Should" or
   "Analyze" don't closely resemble any real company name.
"""

import json
import re
import time
from typing import List, Optional

import requests
from rapidfuzz import fuzz, process
from rapidfuzz.utils import default_process

from app.core.paths import DATA_DIR
from app.core.retry import retry_on_transient_error
from app.data.crypto_resolver import resolve_crypto_mentions
from app.data.sec_edgar_client import HEADERS

CACHE_DIR = DATA_DIR / "filings_cache"
COMPANY_INDEX_CACHE = CACHE_DIR / "company_index.json"
COMPANY_INDEX_TTL_SECONDS = 7 * 24 * 3600

# NSE's own free, public, no-auth equity list -- same shape of problem
# as SEC's company_tickers.json (symbol + company name), just covering
# India's primary exchange instead of the US. BSE isn't covered: NSE is
# the more liquid listing for virtually every major Indian name, and a
# second exchange index isn't worth the added ambiguity for v1.
NSE_INDEX_CACHE = CACHE_DIR / "nse_company_index.json"
NSE_INDEX_TTL_SECONDS = 7 * 24 * 3600
NSE_INDEX_RETRY_SECONDS = 10 * 60  # after a failed fetch
NSE_EQUITY_LIST_URL = "https://archives.nseindia.com/content/equities/EQUITY_L.csv"

# Companies whose common/colloquial name doesn't closely resemble
# their official SEC registrant name -- fuzzy matching alone would
# miss these.
ALIASES = {
    "google": "GOOGL",
    "alphabet": "GOOGL",
    "facebook": "META",
    "meta": "META",
}

FUZZY_MATCH_THRESHOLD = 85  # rapidfuzz WRatio score, 0-100

# Candidate phrases shorter than this never get fuzzy-matched: short
# strings (e.g. the pronoun "I") can score deceptively high against
# an unrelated long company name under partial-ratio-style scoring,
# since a 1-2 character string trivially "fits inside" almost anything.
MIN_PHRASE_LENGTH = 3

# Sentence-initial instruction verbs, pronouns, and generic words that
# should never be treated as company-name candidates even when
# capitalized (e.g. the "Should"/"I" in "Should I buy Apple?"). A
# defense-in-depth check alongside the fuzzy-match threshold and
# MIN_PHRASE_LENGTH, which already filter most of these out on their
# own.
_STOPWORDS = {
    "i", "should", "analyze", "compare", "generate", "calculate", "teach",
    "what", "how", "why", "please", "give", "tell", "explain", "report",
    "investment", "thesis", "latest", "earnings",
    # Confirmed live via voice chat: ordinary conversational
    # sentence-openers ("Can you...", "Okay, so...") are just as
    # capitalized as a real proper noun at the start of a sentence, and
    # some of them (e.g. "Can") fuzzy-match a real, obscure ticker
    # (CANG -- Cango Inc.) above FUZZY_MATCH_THRESHOLD. These are never
    # company names on their own; a genuine mid-sentence mention (e.g.
    # "does Cango look good") still resolves normally since only the
    # bare filler word itself is excluded, not the whole candidate run.
    "can", "could", "would", "will", "okay", "ok", "well", "so", "yes",
    "no", "thanks", "thank", "sure", "alright", "actually", "also",
    "now", "hey", "hi", "hello", "let", "lets", "just", "and",
}

_JOINERS = {"of", "and", "the", "&"}

# The LLM-proposal fallback (_llm_propose_company_name) is prone to
# treating a generic finance topic as if it were a company name (e.g.
# proposing "Stock Market" for "what is the stock market", or
# "Finance" for "what is finance") instead of saying NONE as
# instructed -- and terms like these can genuinely fuzzy-match some
# obscure real company's title above the normal threshold ("Stock
# Market" -> London Stock Exchange Group, etc.). Given the project
# must never answer generic finance questions, a false rejection
# (missing a real lowercase-typed company) is far cheaper than a
# false acceptance (running a full analysis on the wrong topic) --
# so proposals matching this denylist are rejected before fuzzy
# matching even runs.
_GENERIC_TOPIC_DENYLIST = {
    "stock market", "stock", "stocks", "market", "markets", "finance",
    "financing", "investing", "investment", "investments", "economy",
    "economics", "trading", "money", "budget", "budgeting", "wall street",
    "retirement", "tax", "taxes", "insurance", "savings", "banking",
    "cryptocurrency", "crypto", "portfolio", "valuation", "dcf",
}

_TICKER_TOKEN = re.compile(r"\b[A-Z]{2,5}\b")
# Explicit NSE-suffixed ticker written straight into free text (e.g.
# "Should I invest in BAJFINANCE.NS?") -- NOT covered by _TICKER_TOKEN
# above (that pattern caps at 5 letters and real NSE symbols routinely
# run longer, e.g. "BAJFINANCE", "HDFCBANK") or by the fuzzy company-
# name path below (a bare ticker isn't a "candidate phrase" the way a
# capitalized company name is). Case-insensitive since a user typing a
# ticker directly doesn't reliably match yfinance's own all-caps
# convention; matched tokens are upper()'d before the exact-set lookup
# in resolve_companies() below, which IS uppercase (see
# _fetch_nse_index's `f"{symbol}.NS"`).
_NSE_TICKER_TOKEN = re.compile(r"\b[A-Za-z][A-Za-z0-9&-]{0,19}\.NS\b", re.IGNORECASE)
_WORD_TOKEN = re.compile(r"[A-Za-z][A-Za-z&'’]*")

_index = None


def _fetch_company_index() -> dict:
    def _do():
        resp = requests.get(
            "https://www.sec.gov/files/company_tickers.json",
            headers=HEADERS,
            timeout=15,
        )
        resp.raise_for_status()
        return resp

    raw = retry_on_transient_error(_do).json()

    tickers = set()
    title_to_ticker = {}

    for entry in raw.values():
        ticker = entry["ticker"].upper()
        title = entry["title"]
        tickers.add(ticker)
        # SEC lists a company's common stock first, then its various
        # preferred-share series under the SAME title afterward (e.g.
        # 17 different tickers all titled "BANK OF AMERICA CORP /DE/").
        # Keeping only the first ticker seen per title keeps the
        # common-stock ticker (BAC) instead of a later entry
        # clobbering it with an obscure preferred series (BML-PJ).
        if title not in title_to_ticker:
            title_to_ticker[title] = ticker

    return {
        "tickers": sorted(tickers),
        "title_to_ticker": title_to_ticker,
    }


def _load_index() -> dict:
    global _index
    if _index is not None:
        return _index

    CACHE_DIR.mkdir(exist_ok=True)

    if COMPANY_INDEX_CACHE.exists():
        age = time.time() - COMPANY_INDEX_CACHE.stat().st_mtime
        if age < COMPANY_INDEX_TTL_SECONDS:
            with open(COMPANY_INDEX_CACHE, "r", encoding="utf-8") as f:
                _index = json.load(f)
                _index["tickers"] = set(_index["tickers"])
                return _index

    try:
        data = _fetch_company_index()
    except (requests.RequestException, ValueError, KeyError):
        # SEC's company index is the primary US ticker universe (unlike
        # NSE's own index below, which is best-effort/secondary) -- a
        # transient fetch failure here should still serve a stale
        # on-disk cache (even past its TTL) rather than silently
        # resolving zero US companies for this run. Only re-raises if
        # there's truly no cache at all AND the network call failed.
        if COMPANY_INDEX_CACHE.exists():
            with open(COMPANY_INDEX_CACHE, "r", encoding="utf-8") as f:
                _index = json.load(f)
                _index["tickers"] = set(_index["tickers"])
                return _index
        raise

    with open(COMPANY_INDEX_CACHE, "w", encoding="utf-8") as f:
        json.dump(data, f)

    data["tickers"] = set(data["tickers"])
    _index = data
    return _index


def _fetch_nse_index() -> dict:
    resp = requests.get(NSE_EQUITY_LIST_URL, headers=HEADERS, timeout=15)
    resp.raise_for_status()

    tickers = set()
    title_to_ticker = {}

    lines = resp.text.splitlines()
    header = [c.strip().upper() for c in lines[0].split(",")]
    symbol_idx = header.index("SYMBOL")
    name_idx = header.index("NAME OF COMPANY")

    for line in lines[1:]:
        if not line.strip():
            continue
        cols = line.split(",")
        if len(cols) <= max(symbol_idx, name_idx):
            continue
        symbol = cols[symbol_idx].strip()
        name = cols[name_idx].strip()
        if not symbol or not name:
            continue
        # .NS suffix so the resolved ticker flows straight into
        # yfinance correctly downstream (same convention yfinance
        # itself uses for NSE-listed symbols).
        ticker = f"{symbol}.NS"
        tickers.add(ticker)
        if name not in title_to_ticker:
            title_to_ticker[name] = ticker

    return {
        "tickers": sorted(tickers),
        "title_to_ticker": title_to_ticker,
    }


_nse_index = None
_nse_retry_at = 0.0


def _read_nse_cache() -> Optional[dict]:
    try:
        with open(NSE_INDEX_CACHE, "r", encoding="utf-8") as f:
            data = json.load(f)
        # An empty list is a failed fetch that an older version saved, not an exchange with no companies.
        return {**data, "tickers": set(data["tickers"])} if data["tickers"] else None
    except (OSError, ValueError, KeyError):
        return None


def _load_nse_index() -> dict:
    global _nse_index, _nse_retry_at
    if _nse_index is not None:
        return _nse_index

    CACHE_DIR.mkdir(exist_ok=True)

    cached = _read_nse_cache()
    if cached and time.time() - NSE_INDEX_CACHE.stat().st_mtime < NSE_INDEX_TTL_SECONDS:
        _nse_index = cached
        return _nse_index

    # NSE's archive endpoint is less consistently available than SEC's -- a
    # fetch failure should degrade to the last good list, or to "no Indian
    # companies resolved" until the next try, and never break US resolution.
    # It is never saved: that would hide every Indian company for a week.
    fallback = cached or {"tickers": set(), "title_to_ticker": {}}
    if time.time() < _nse_retry_at:
        return fallback
    try:
        data = _fetch_nse_index()
        if not data["tickers"]:
            raise ValueError("empty NSE equity list")
    except (requests.RequestException, ValueError, KeyError, IndexError):
        _nse_retry_at = time.time() + NSE_INDEX_RETRY_SECONDS
        return fallback

    with open(NSE_INDEX_CACHE, "w", encoding="utf-8") as f:
        json.dump(data, f)

    data["tickers"] = set(data["tickers"])
    _nse_index = data
    return _nse_index


def _extract_candidate_phrases(question: str) -> List[str]:
    """
    Pulls out maximal runs of capitalized words (allowing lowercase
    joiners like "of"/"and"/"the"/"&" mid-run, for names like "Bank
    of America") as company-name candidates.
    """
    tokens = _WORD_TOKEN.findall(question)

    phrases = []
    current = []

    def flush():
        while current and current[-1].lower() in _JOINERS:
            current.pop()
        if current:
            phrases.append(" ".join(current))
        current.clear()

    for tok in tokens:
        # Strip a trailing possessive/contraction suffix ("NVIDIA's" ->
        # "NVIDIA", "I'm" -> "I") -- .strip() only removes leading/
        # trailing characters and can't do this, since the apostrophe
        # sits mid-token, not at the edge. Originally only stripped
        # "'s" specifically -- confirmed live that left "I'm" (from
        # ordinary sentence-initial "I'm ...") intact as its own
        # candidate, which then fuzzy-matched an unrelated real company
        # ("Vivani Medical, Inc." / VANI) above FUZZY_MATCH_THRESHOLD,
        # since "I" alone is in _STOPWORDS but "I'm" as one token wasn't.
        # An explicit list of short contraction suffixes, not a bare
        # "apostrophe + anything to the end" pattern -- the greedy
        # version's first attempt also silently mangled genuine
        # apostrophized names like "O'Reilly" down to just "O" (its
        # apostrophe is followed by real name letters all the way to
        # the token's end too, so a length-blind pattern can't tell
        # the two apart; a real contraction suffix is always one of
        # this short, closed set).
        cleaned = re.sub(r"['’](?:s|m|re|ve|ll|d|t)$", "", tok, flags=re.IGNORECASE)
        if not cleaned:
            continue
        lower = cleaned.lower()
        is_cap = cleaned[:1].isupper()

        if is_cap and lower not in _STOPWORDS:
            current.append(cleaned)
        elif lower in _JOINERS and current:
            current.append(cleaned)
        else:
            flush()

    flush()

    return phrases


def _llm_propose_company_name(question: str) -> Optional[str]:
    """
    Fallback for queries with no capitalization to key off at all
    (e.g. "is apple a good stock to buy"). Pure string-similarity
    fallback was tried first and rejected: a single common word like
    "amazon" or "google" can't be reliably told apart from ordinary
    finance vocabulary like "invest" or "earnings" by character
    overlap alone (both score similarly), since real company names
    are often themselves common words.

    This asks the configured LLM instead -- but only to name a company, if
    it thinks the question is about one. It never gets to hand back a
    ticker directly; whatever it proposes still has to pass the exact
    same deterministic fuzzy-match validation against SEC's real
    company list as everything else in this module. Worst case it
    proposes nothing, or something that fails validation and
    correctly resolves to no company -- it can't inject a wrong
    ticker into the result on its own.
    """
    # Few-shot, matching the pattern already used successfully for the
    # tool planner (see app/planner/llm_planner.py) -- a bare zero-shot
    # version of this prompt was unstable: the model would answer
    # "NONE" and then immediately contradict itself with the right
    # company name on the next line.
    prompt = """Identify the publicly traded company mentioned in a question, if any.

Question: "is apple a good stock to buy right now"
Answer: Apple

Question: "how do i start investing"
Answer: NONE

Question: "should i invest in tesla"
Answer: Tesla

Question: "what is the stock market"
Answer: NONE

Question: "{question}"
Answer:""".format(question=question)

    try:
        # Imported inside the try, not at module/function top -- an
        # environment without the model stack installed at all (e.g. a
        # lightweight service that only needs deterministic ticker
        # resolution, not full report generation) should degrade the
        # same way a real model failure does here: "worst case it
        # proposes nothing" (see this function's own docstring), not an
        # unhandled ImportError.
        from app.core.llm_provider import get_llm_provider
        # 80, not 8: LLM_MODEL defaults to a gpt-oss reasoning model, whose
        # hidden chain-of-thought (see HostedProvider.generate()'s
        # reasoning_effort handling) still costs real tokens out of this
        # same budget even at "low" effort -- measured live up to 47
        # reasoning tokens for a real question here ("should i buy bajaj
        # auto"), which 8 (or even 40) was too tight for and returned
        # empty content every time.
        raw = get_llm_provider().generate(prompt, max_new_tokens=80)
    except Exception:
        return None

    lines = raw.strip().splitlines()
    if not lines:
        return None
    first_line = lines[0].strip().strip('."\' ')
    # Strip a leading filler word ("Yes Apple" -> "Apple") -- these
    # dilute the fuzzy-match score enough to sometimes tip a tie
    # between the real company and an unrelated same-named one.
    first_line = re.sub(r"^(yes|no|well)[,\s]+", "", first_line, flags=re.IGNORECASE)
    if not first_line or first_line.upper() == "NONE":
        return None
    if first_line.lower() in _GENERIC_TOPIC_DENYLIST:
        return None

    # The model doesn't reliably follow "just a name, or NONE" --
    # CPU inference for this small model isn't even fully
    # deterministic run to run, and it sometimes wraps the real
    # answer in extra chatter ("Yes, Apple has been performing well
    # recently") instead of answering cleanly. Rather than requiring
    # the whole line to be a clean short name, reuse the same
    # capitalized-word-run extractor used on the original question to
    # pull any name-shaped candidate out of whatever it said, and
    # apply the same denylist to each candidate found.
    if len(first_line.split()) <= 4:
        candidates = [first_line]
    else:
        candidates = _extract_candidate_phrases(first_line)

    for candidate in candidates:
        if candidate.lower() not in _GENERIC_TOPIC_DENYLIST and len(candidate.split()) <= 4:
            return candidate

    return None


def _best_title_match(phrase: str, all_titles: List[str]):
    """
    Fuzzy-matches `phrase` against `all_titles`, breaking ties
    properly instead of taking whichever candidate process.extractOne
    happens to return first.

    WRatio has a scoring ceiling (~90.0) that many unrelated titles
    can hit simultaneously for a single common word -- "Apple" scores
    exactly 90.0 against "Apple Inc.", "Apple Hospitality REIT, Inc.",
    "Apple iSports Group, Inc.", and three unrelated pineapple-related
    companies alike, since a short query trivially "fits inside" any
    of them under partial-ratio-style scoring. Taking the first
    match among ties is arbitrary and can silently return the wrong
    company for exactly the well-known, single-word names most
    likely to be asked about. Among candidates tied at the top score,
    this prefers (1) titles that start with the phrase exactly, then
    (2) the shortest title -- both proxies for "the flagship company",
    since obscure/derivative entities tend to have longer, more
    qualified names.
    """
    matches = process.extract(
        phrase, all_titles, scorer=fuzz.WRatio, processor=default_process, limit=25
    )
    if not matches:
        return None

    top_score = matches[0][1]
    tied = [m for m in matches if m[1] >= top_score - 0.01]

    lowered_phrase = phrase.lower()

    def sort_key(m):
        title = m[0]
        starts_with_phrase = not title.lower().startswith(lowered_phrase)  # False sorts first
        return (starts_with_phrase, len(title))

    tied.sort(key=sort_key)
    return tied[0]


def _token_overlap_ratio(phrase: str, title: str) -> float:
    """
    Fraction of `phrase`'s distinct words (excluding joiners) that
    also appear as whole words in `title`. WRatio alone can't tell
    "most of the query's words are in this title" apart from "one
    word happens to overlap and the rest of the score comes from
    generic character-level similarity" -- the failure mode that let
    "Bajaj Finance" match "Roma Green Finance Limited" purely on the
    shared word "Finance" before an NSE index existed to supply the
    real match. Used as a second, independent check alongside the
    WRatio threshold, not a replacement for it.
    """
    phrase_words = {
        w.lower() for w in _WORD_TOKEN.findall(phrase) if w.lower() not in _JOINERS
    }
    if not phrase_words:
        return 1.0
    title_words = {w.lower() for w in _WORD_TOKEN.findall(title)}
    overlap = sum(1 for w in phrase_words if w in title_words)
    return overlap / len(phrase_words)


def resolve_companies(question: str) -> List[str]:
    """
    Extracts an ordered, de-duplicated list of tickers for companies
    mentioned in `question`. Returns an empty list if none are found
    -- callers should treat that as "no company to research", not
    fall back to a default (there is no default anymore).
    """

    index = _load_index()
    nse_index = _load_nse_index()
    found = []

    for token in _TICKER_TOKEN.findall(question):
        if token in index["tickers"] and token not in found:
            found.append(token)
        # Confirmed live via voice chat: a bare NSE symbol typed/spoken
        # without its ".NS" suffix ("watch TCS for me") previously
        # resolved to nothing at all -- _NSE_TICKER_TOKEN below only
        # matches an EXPLICIT ".NS" suffix, and _is_bare_short_acronym
        # further down deliberately excludes short all-caps tokens like
        # "TCS" from the fuzzy company-name path too (to avoid "DCF"/
        # "ROI" false-matching some obscure company). Nobody actually
        # says or types the suffix out loud, so a bare token also gets
        # one direct exact-match attempt against the NSE index here,
        # symmetric with the SEC check just above.
        nse_token = f"{token}.NS"
        if nse_token in nse_index["tickers"] and nse_token not in found:
            found.append(nse_token)

    for token in _NSE_TICKER_TOKEN.findall(question):
        upper_token = token.upper()
        if upper_token in nse_index["tickers"] and upper_token not in found:
            found.append(upper_token)

    # Crypto is a third, independent lookup (see crypto_resolver.py) --
    # deliberately not merged into `index`/`nse_index` above, since
    # crypto tickers have no financial-statement/DCF-eligible company
    # behind them and downstream code (ValuationTool, etc.) needs to
    # tell them apart from an equity ticker, not just resolve a symbol.
    for ticker in resolve_crypto_mentions(question):
        if ticker not in found:
            found.append(ticker)

    lowered = question.lower()
    for alias, ticker in ALIASES.items():
        if alias in lowered and ticker not in found:
            found.append(ticker)

    # SEC and NSE titles are matched as one combined universe so a
    # genuine Indian company (e.g. "Bajaj Finance") scores against its
    # real NSE listing rather than only ever being compared to
    # unrelated US companies. Title collisions across the two lists
    # are not a real-world concern (company registrant names don't
    # coincide), so a plain merge (NSE wins on the practically-never
    # collision) is fine.
    title_to_ticker = {**index["title_to_ticker"], **nse_index["title_to_ticker"]}
    all_titles = list(title_to_ticker.keys())

    # "and" is ambiguous: it's a legitimate internal word in some
    # company names, but in "Compare Amazon and Google" it's actually
    # separating two different companies, not joining one name. Since
    # the latter is far more common in practice, split any extracted
    # phrase on " and " into independent candidates rather than fuzzy-
    # matching the merged phrase as one (multi-word names like "Bank
    # of America" are unaffected -- they don't contain "and").
    candidate_phrases = []
    for phrase in _extract_candidate_phrases(question):
        if " and " in f" {phrase} ":
            candidate_phrases.extend(part.strip() for part in re.split(r"\s+and\s+", phrase))
        else:
            candidate_phrases.append(phrase)

    # Short (<=5 char) all-uppercase tokens are already checked exactly
    # against the real ticker universe above -- also fuzzy-matching
    # them as company names risks a generic acronym ("DCF", "ROI")
    # coincidentally scoring high against some obscure, unrelated
    # company name.
    def _is_bare_short_acronym(phrase):
        return len(phrase) <= 5 and phrase.isupper() and " " not in phrase

    for phrase in candidate_phrases:
        if phrase.lower() in ALIASES or len(phrase) < MIN_PHRASE_LENGTH:
            continue
        if _is_bare_short_acronym(phrase):
            continue

        match = _best_title_match(phrase, all_titles)
        if match and match[1] >= FUZZY_MATCH_THRESHOLD:
            ticker = title_to_ticker[match[0]]
            if ticker not in found:
                found.append(ticker)

    if not found:
        proposed_name = _llm_propose_company_name(question)
        if proposed_name:
            match = _best_title_match(proposed_name, all_titles)
            # Stricter than the capitalized-phrase path above: this
            # candidate came from the LLM, not directly from the
            # question, so a bad proposal has already passed through
            # one extra, less reliable step. Requiring most of the
            # candidate's own words to actually appear in the matched
            # title closes the coincidental-single-word-overlap gap
            # that WRatio's scoring ceiling leaves open (see
            # _best_title_match's docstring) for any name -- Indian
            # or otherwise -- not covered by a known index.
            if (
                match
                and match[1] >= FUZZY_MATCH_THRESHOLD
                and _token_overlap_ratio(proposed_name, match[0]) > 0.5
            ):
                ticker = title_to_ticker[match[0]]
                found.append(ticker)

    return found


# Short all-caps words that legitimately appear in a trading command's
# OWN vocabulary (typed/spoken in caps, or normalized upstream) but are
# never themselves an attempted ticker -- excluded so
# has_unresolved_ticker_attempt() below can tell "BUY 10" (no ticker
# named at all -- a genuine continuation, e.g. answering "how many
# shares of AAPL would you like to buy?") apart from "BUY 10 ZZZZ" (an
# explicit, failed attempt to name a specific ticker). Grows the same
# way _STOPWORDS above does: as a real false positive is confirmed.
_TRADING_COMMAND_WORDS = {
    "BUY", "SELL", "HOLD", "IF", "AT", "TO", "OF", "THE", "FOR", "AND",
    "IS", "IT", "ALL", "ABOVE", "BELOW", "AUTO", "TODAY", "NOW", "STOCK",
    "ME", "MY",
}


def has_unresolved_ticker_attempt(question: str) -> bool:
    """True if `question` contains a bare 2-5 letter all-caps token
    that looks like an attempted ticker symbol (matches _TICKER_TOKEN,
    the same pattern resolve_companies() itself checks) but isn't a
    real one in either the US or NSE universe -- e.g. "ZZZZ" in "buy
    10 ZZZZ".

    Exists for callers that need to tell that case -- a real, failed
    attempt to name a specific ticker, which must never silently fall
    back to a DIFFERENT ticker carried over from earlier conversation
    -- apart from a message that names no ticker at all, like "buy 10"
    answering "how many shares of AAPL would you like to buy?", where
    that same carryover is exactly correct. A bare
    `not resolve_companies(question)` truthiness check can't
    distinguish these: both return `[]` alike. Confirmed live: "buy 10
    ZZZZ" silently proposed a completely different, unrelated ticker
    instead of failing clearly (see _handle_place_order's own
    docstring)."""
    index = _load_index()
    nse_index = _load_nse_index()
    for token in _TICKER_TOKEN.findall(question):
        if token in _TRADING_COMMAND_WORDS:
            continue
        if token in index["tickers"]:
            continue
        if f"{token}.NS" in nse_index["tickers"]:
            continue
        return True
    return False


def suggest_companies(prefix: str, limit: int = 8) -> List[dict]:
    """
    Autocomplete suggestions for a partial ticker or company name --
    a list of {"ticker", "name"} dicts. NOT the same code path as
    resolve_companies() above (that's free-text NLP extraction from a
    full sentence); this is a much simpler direct prefix/substring
    search over the same two index sources, built for the Watchlist's
    add-ticker input so a user can pick from real matches instead of
    guessing an exact symbol.

    Three passes in priority order, each de-duplicated by ticker:
    ticker-symbol prefix (the user typed something that looks like a
    real symbol), then company-name prefix, then company-name
    substring (broadest net, catches e.g. "motors" mid-name).
    """
    prefix = prefix.strip()
    if not prefix:
        return []

    index = _load_index()
    nse_index = _load_nse_index()
    title_to_ticker = {**index["title_to_ticker"], **nse_index["title_to_ticker"]}
    ticker_to_title = {t: title for title, t in title_to_ticker.items()}

    lowered = prefix.lower()
    upper = prefix.upper()
    all_tickers = index["tickers"] | nse_index["tickers"]

    results: List[dict] = []
    seen = set()

    def add(ticker: str, name: str) -> bool:
        if ticker in seen:
            return False
        seen.add(ticker)
        results.append({"ticker": ticker, "name": name})
        return len(results) >= limit

    for ticker in sorted(t for t in all_tickers if t.startswith(upper)):
        if add(ticker, ticker_to_title.get(ticker, ticker)):
            return results

    for title in sorted(t for t in title_to_ticker if t.lower().startswith(lowered)):
        if add(title_to_ticker[title], title):
            return results

    for title in sorted(t for t in title_to_ticker if lowered in t.lower()):
        if add(title_to_ticker[title], title):
            return results

    return results


def get_company_name(ticker: str) -> Optional[str]:
    """Reverse lookup for Market Movers' per-ticker company name -- reuses
    the SAME already-cached SEC/NSE title_to_ticker indices suggest_companies()
    builds above, just inverted. Deliberately NOT MarketDataLoader.get_company_info()
    (that's the heavy, never-cached, two-yfinance-round-trip path meant for a
    single report, not a ~80-ticker scan). None if the ticker isn't in either
    index (e.g. a watchlist ticker outside the SEC/NSE universe) -- callers
    fall back to showing the bare ticker."""
    index = _load_index()
    nse_index = _load_nse_index()
    title_to_ticker = {**index["title_to_ticker"], **nse_index["title_to_ticker"]}
    ticker_to_title = {t: title for title, t in title_to_ticker.items()}
    return ticker_to_title.get(ticker.upper())


def is_comparison_question(question: str) -> bool:
    """Heuristic for 'compare X and Y' style questions."""
    keywords = ["compare", " vs ", " vs.", "versus", "better buy", "which is a better"]
    lowered = f" {question.lower()} "
    return any(keyword in lowered for keyword in keywords)
