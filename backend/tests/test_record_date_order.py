"""N62 phase 4 (23 Nov 2026): record dates are never guessed — the day / month order comes from the document's own
unambiguous dates (or RECORD_DATE_ORDER); an ambiguous date stays as written. Run: python -m pytest tests/test_record_date_order.py -q"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.services import record_extraction_service as r  # noqa: E402


def test_unambiguous_dates_parse_either_way():
    assert r.parse_date("25/06/2025") == "2025-06-25"          # day first (25 > 12)
    assert r.parse_date("06/25/2025") == "2025-06-25"          # month first (25 > 12)
    assert r.parse_date("2025-06-20") == "2025-06-20"
    assert r.parse_date("20 June 2025") == "2025-06-20"


def test_ambiguous_date_is_not_guessed_without_an_order():
    assert r.parse_date("03/04/2026") is None
    nv = r.normalise_value("03/04/2026")
    assert nv == {"value": "03/04/2026", "date_unclear": True}
    assert r.parse_date("03/03/2026") == "2026-03-03"          # same either way


def test_document_order_decides_ambiguous_dates(monkeypatch):
    monkeypatch.delenv("RECORD_DATE_ORDER", raising=False)
    assert r.infer_date_order("shipped 06/25/2025, booked 07/30/2025") == "MDY"
    assert r.infer_date_order("shipped 25/06/2025, booked 30/07/2025") == "DMY"
    assert r.infer_date_order("on 03/04/2026 and 05/06/2026") is None
    assert r.infer_date_order("25/06/2025 and 06/25/2025") is None   # contradictory → no guess
    assert r.parse_date("03/04/2026", "MDY") == "2026-03-04"
    assert r.parse_date("03/04/2026", "DMY") == "2026-04-03"


def test_organisation_setting_wins(monkeypatch):
    monkeypatch.setenv("RECORD_DATE_ORDER", "MDY")
    assert r.infer_date_order("25/06/2025") == "MDY"
