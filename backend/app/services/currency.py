"""Currency codes and symbols shared by the engine's number readers (23 Nov 2026, N62 phase 5).

Before, table metadata knew four codes (USD, EUR, GBP, INR), record amounts ten before a number but four after it, and
table-cell cleaning four — so "AUD 1,200" was an amount but "1,200 AUD" was not, and an SGD table had no currency.
One list now. The symbol "¥" is left out of the code map on purpose: it is used for both JPY and CNY.
"""
from __future__ import annotations

CODES: tuple[str, ...] = (
    "USD", "EUR", "GBP", "INR", "AUD", "CAD", "SGD", "JPY", "CNY", "HKD",
    "AED", "CHF", "NZD", "SEK", "NOK", "DKK", "ZAR", "BRL", "MXN",
)

SYMBOL_TO_CODE: dict[str, str] = {"$": "USD", "€": "EUR", "£": "GBP", "₹": "INR"}

# Regex alternation of the codes, longest first (all are three letters today, kept for safety).
CODES_ALT = "|".join(sorted(CODES, key=len, reverse=True))

# Scale words written after a number ("12.5 crore", "3 lakh", "2.1 bn").
SCALE_WORDS_ALT = r"[kKmMbB]n?|bps|pp|x|cr|crores?|lakhs?|lacs?"
