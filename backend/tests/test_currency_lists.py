"""N62 phase 5 (23 Nov 2026): one currency list for amounts, table metadata and table-cell cleaning."""
from app.services import record_extraction_service as rx
from app.services import table_enrichment as te
from app.services.document_parser import _NUMERIC_CELL


def test_amount_reads_code_before_and_after_the_number():
    assert rx._AMOUNT_RE.search("paid AUD 1,200.50 on time")
    assert rx._AMOUNT_RE.search("paid 1,200.50 AUD on time")
    assert rx._AMOUNT_RE.search("fee of 950 SGD")
    assert rx._AMOUNT_RE.search("USD 1,250.00")


def test_table_currency_and_indian_scale_words():
    assert te._derive_currency("Revenue SGD 2,400 1,900") == "SGD"
    assert te._derive_currency("Revenue $ 2,400") == "USD"
    assert "in crores" in (te._derive_units("figures in crores") or [])


def test_numeric_cell_with_new_codes_and_scale_words():
    for cell in ("AUD 1,200", "12.5 cr", "3 lakh", "-2.8%", "(1,200)", "2.1 bn"):
        assert _NUMERIC_CELL.match(cell), cell
    for cell in ("Total", "North region", "CADENCE 12"):
        assert not _NUMERIC_CELL.match(cell), cell
