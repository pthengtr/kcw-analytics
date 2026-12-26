import pandas as pd

from src.kcw.supabase_utils import enrich_sales_with_last_purchase_cost


def _cost(purchase_rows):
    purchases = pd.DataFrame(
        purchase_rows,
        columns=["BCODE", "BILLNO", "BILLDATE", "ACCTNO", "QTY", "MTP", "AMOUNT", "TAXIC", "CANCELED"],
    )
    sales = pd.DataFrame({"BCODE": ["A"], "BILLDATE": ["2025-12-08"], "QTY": [2]})
    return enrich_sales_with_last_purchase_cost(sales, purchases)["LAST_PURCHASE_COST"].iloc[0]


def test_free_line_does_not_hide_the_paid_cost():
    paid = ["A", "PI1", "2025-11-27", "7PB", 10, 1, 28000.0, "N", "N"]
    free = ["A", "PI1", "2025-11-27", "7PB", 1, 1, 0.0, "N", "N"]
    assert abs(_cost([paid, free]) - 28000 / 11) < 1e-9
    assert abs(_cost([free, paid]) - 28000 / 11) < 1e-9


def test_vat_inclusive_and_pack_units_are_shared_per_piece():
    rows = [
        ["A", "PI1", "2025-11-27", "7PB", 1, 10, 29960.0, "Y", None],
        ["A", "PI1", "2025-11-27", "7PB", 1, 1, 0.0, "Y", None],
    ]
    assert abs(_cost(rows) - 28000 / 11) < 1e-9


def test_other_bills_keep_their_cost():
    paid = ["A", "PI1", "2025-11-27", "7PB", 10, 1, 28000.0, "N", "N"]
    canceled_free = ["A", "PI1", "2025-11-26", "7PB", 1, 1, 0.0, "N", "Y"]
    other_bill_free = ["A", "PI0", "2025-11-20", "7PB", 1, 1, 0.0, "N", "N"]
    no_billno = [None, None, "2025-11-20", None, 1, None, 0.0, "N", "N"]
    assert _cost([other_bill_free, canceled_free, no_billno, paid]) == 2800.0
