from datetime import date

from src.kcw.vat_inventory import (
    KIND_PI,
    KIND_RV,
    KIND_SA,
    KIND_SALE,
    KIND_TAR,
    KIND_TF,
    Flow,
    Receipt,
    SiteBook,
    build_hq_and_syp,
    build_vat_product,
    document_kind,
    peel_opening,
    sale_unit_price,
    vat_pile_opening,
)


def _receipt(billdate, units, is_vat, billno="PI", line_id=1, cost=10.0):
    return Receipt(
        line_id=line_id,
        billno=billno,
        billdate=billdate,
        units=units,
        unit_cost=cost,
        is_vat=is_vat,
    )


def _flow(kind, units, billno, day=15, cost=None, sale_price=None):
    return Flow(
        billdate=date(2026, 3, day),
        billno=billno,
        units=units,
        kind=kind,
        unit_cost=cost,
        sale_price=sale_price,
    )


def test_document_kind_keeps_tar_out_of_sidet_sales():
    assert document_kind("TR6901-001") == KIND_SALE
    assert document_kind("3TAD6903-002") == KIND_SALE
    assert document_kind("CNTAD6902-001") == KIND_SALE
    assert document_kind("CN6901-004") == KIND_SALE
    assert document_kind("SA2608-00001") == KIND_SA
    assert document_kind("3SA6901-001") == KIND_SA
    assert document_kind("TAR6903-001") is None
    assert document_kind("CNTAR6902-001") is None
    assert document_kind("8K69-0001") is None
    assert document_kind("TF6901-001") is None


def test_opening_peel_skips_non_vat_layers():
    layers, left = peel_opening(
        10,
        [
            _receipt(date(2025, 12, 1), 6, False, "N1", 1),
            _receipt(date(2025, 11, 1), 8, True, "V1", 2, cost=4),
        ],
    )
    assert left == 0
    assert len(layers) == 1
    assert layers[0].billno == "V1"
    assert layers[0].qty == 4
    assert layers[0].unit_cost == 4


def test_vat_purchase_and_vat_sale():
    product = build_vat_product(
        bcode="A",
        descr="bolt",
        actual_qty=4,
        pre_receipts=[],
        ytd_purchase_units=10,
        ytd_issue_units=6,
        purchases=[_flow(KIND_PI, 10, "PI1", cost=5)],
        sales=[_flow(KIND_SALE, 6, "TR1")],
        rvs=[],
        tars=[],
        adjustments=[],
    )
    assert product is not None
    assert product.open_qty == 0
    assert product.qty == 4
    assert product.layers[0].billno == "PI1"
    assert product.layers[0].qty == 4
    assert product.value == 20


def test_non_vat_purchase_and_sale_stay_out():
    product = build_vat_product(
        bcode="B",
        descr="nut",
        actual_qty=3,
        pre_receipts=[_receipt(date(2025, 6, 1), 3, False)],
        ytd_purchase_units=0,
        ytd_issue_units=0,
        purchases=[],
        sales=[],
        rvs=[],
        tars=[],
        adjustments=[],
    )
    assert product is None


def test_vat_purchase_and_tar_sale():
    product = build_vat_product(
        bcode="C",
        descr="vat buy",
        actual_qty=0,
        pre_receipts=[],
        ytd_purchase_units=5,
        ytd_issue_units=5,
        purchases=[_flow(KIND_PI, 5, "PI9", cost=8)],
        sales=[],
        rvs=[],
        tars=[_flow(KIND_TAR, 5, "TAR6903-001")],
        adjustments=[],
    )
    assert product is not None
    assert product.qty == 0
    assert product.layers == []


def test_rv_replaces_non_vat_purchase_for_a_vat_sale():
    product = build_vat_product(
        bcode="D",
        descr="rv",
        actual_qty=0,
        pre_receipts=[_receipt(date(2025, 1, 1), 9, False, "NPI")],
        ytd_purchase_units=0,
        ytd_issue_units=4,
        purchases=[],
        sales=[_flow(KIND_SALE, 4, "TR9")],
        rvs=[_flow(KIND_RV, 4, "RV6903-001", cost=3)],
        tars=[],
        adjustments=[],
    )
    assert product is not None
    assert product.open_qty == 0
    assert product.qty == 0


def test_stock_adjustment_changes_vat_qty():
    product = build_vat_product(
        bcode="E",
        descr="counted",
        actual_qty=7,
        pre_receipts=[],
        ytd_purchase_units=10,
        ytd_issue_units=3,
        purchases=[_flow(KIND_PI, 10, "PI2", cost=2)],
        sales=[],
        rvs=[],
        tars=[],
        adjustments=[_flow(KIND_SA, 3, "SA2608-00001")],
    )
    assert product is not None
    assert product.qty == 7
    assert product.sa_qty == 3
    assert product.movements[-1].kind == KIND_SA
    assert product.movements[-1].qty == -3
    assert abs(product.movements[-1].balance - 7) < 1e-9


def test_stock_adjustment_without_vat_flow_stays_out():
    assert (
        build_vat_product(
            bcode="Z",
            descr="bad count",
            actual_qty=100,
            pre_receipts=[],
            ytd_purchase_units=0,
            ytd_issue_units=-100,
            purchases=[],
            sales=[],
            rvs=[],
            tars=[],
            adjustments=[_flow(KIND_SA, -100, "SA2610-00265")],
        )
        is None
    )
    assert (
        build_vat_product(
            bcode="7001",
            descr="labor",
            actual_qty=1,
            pre_receipts=[],
            ytd_purchase_units=1,
            ytd_issue_units=0,
            purchases=[_flow(KIND_PI, 1, "PI", cost=1)],
            sales=[],
            rvs=[],
            tars=[],
            adjustments=[],
        )
        is None
    )


def test_sale_unit_price_is_net_per_smallest_unit():
    assert abs(sale_unit_price(amount=214, units=2, taxic="Y") - 100) < 1e-6
    assert abs(sale_unit_price(amount=0, units=2, taxic="Y", price=214, mtp=2) - 100) < 1e-6
    assert sale_unit_price(amount=0, units=1, taxic="N", price=0) is None


def test_sale_cost_traces_to_the_older_purchase_bill():
    product = build_vat_product(
        bcode="F",
        descr="fifo",
        actual_qty=14,
        pre_receipts=[],
        ytd_purchase_units=20,
        ytd_issue_units=6,
        purchases=[
            _flow(KIND_PI, 10, "PI-OLD", day=1, cost=4),
            _flow(KIND_PI, 10, "PI-NEW", day=10, cost=9),
        ],
        sales=[_flow(KIND_SALE, 6, "TR1", day=15, sale_price=20)],
        rvs=[],
        tars=[],
        adjustments=[],
    )
    assert product is not None
    assert product.qty == 14
    assert product.layers[0].billno == "PI-OLD"
    assert product.layers[0].qty == 4
    assert product.layers[1].billno == "PI-NEW"
    sale = next(row for row in product.movements if row.kind == KIND_SALE)
    assert sale.unit_cost == 4
    assert sale.cost_billno == "PI-OLD"
    assert sale.sale_price == 20


def test_sale_cost_lists_every_purchase_bill_it_consumes():
    product = build_vat_product(
        bcode="G",
        descr="split",
        actual_qty=3,
        pre_receipts=[],
        ytd_purchase_units=10,
        ytd_issue_units=7,
        purchases=[
            _flow(KIND_PI, 5, "PI-A", day=1, cost=4),
            _flow(KIND_PI, 5, "PI-B", day=5, cost=6),
        ],
        sales=[_flow(KIND_SALE, 7, "TR2", day=10)],
        rvs=[],
        tars=[],
        adjustments=[],
    )
    assert product is not None
    sale = next(row for row in product.movements if row.kind == KIND_SALE)
    assert abs(sale.unit_cost - ((5 * 4 + 2 * 6) / 7)) < 1e-9
    assert sale.cost_billno == "PI-A, PI-B"


def test_movement_keeps_the_transaction_sale_price():
    product = build_vat_product(
        bcode="F",
        descr="priced",
        actual_qty=1,
        pre_receipts=[],
        ytd_purchase_units=2,
        ytd_issue_units=1,
        purchases=[_flow(KIND_PI, 2, "PI3", cost=6)],
        sales=[_flow(KIND_SALE, 1, "TR3", sale_price=15)],
        rvs=[],
        tars=[],
        adjustments=[],
    )
    assert product is not None
    sale = next(row for row in product.movements if row.kind == KIND_SALE)
    assert sale.sale_price == 15
    assert sale.unit_cost == 6
    assert sale.cost_billno == "PI3"
    purchase = next(row for row in product.movements if row.kind == KIND_PI)
    assert purchase.unit_cost == 6
    assert purchase.sale_price is None


def test_transfer_leaves_hq_and_arrives_at_syp_with_the_same_fifo_cost():
    products = build_hq_and_syp(
        bcode="T",
        descr="moved",
        hq=SiteBook(
            actual=6,
            ytd_pi=10,
            ytd_si=4,
            purchases=[_flow(KIND_PI, 10, "PI-HQ", cost=5)],
            transfer_out=[_flow(KIND_TF, 4, "TFV6901-001")],
        ),
        syp=SiteBook(actual=4, ytd_pi=4),
    )
    by_site = {row.site: row for row in products}
    hq = by_site["hq"]
    syp = by_site["syp"]
    assert hq.qty == 6
    assert hq.tf_qty == -4
    assert syp.qty == 4
    assert syp.tf_qty == 4
    assert syp.purchase_qty == 0
    hq_tf = next(row for row in hq.movements if row.kind == KIND_TF)
    syp_tf = next(row for row in syp.movements if row.kind == KIND_TF)
    assert hq_tf.qty == -4
    assert syp_tf.qty == 4
    assert hq_tf.billno == "TFV6901-001"
    assert syp_tf.billno == "TFV6901-001"
    assert hq_tf.unit_cost == 5
    assert syp_tf.unit_cost == 5
    assert hq_tf.cost_billno == "PI-HQ"
    assert syp_tf.cost_billno == "PI-HQ"
    assert abs(hq.qty + syp.qty - 10) < 1e-9


def test_transfer_moves_only_the_vat_qty_fifo_can_cost():
    product = build_vat_product(
        bcode="T2",
        descr="partial",
        actual_qty=0,
        pre_receipts=[],
        ytd_purchase_units=5,
        ytd_issue_units=8,
        purchases=[_flow(KIND_PI, 5, "PI", cost=3)],
        sales=[],
        rvs=[],
        tars=[],
        adjustments=[],
        transfers_out=[_flow(KIND_TF, 8, "TFV6902-001")],
        site="hq",
    )
    assert product is not None
    assert product.qty == 0
    assert product.tf_qty == -5
    transfer = next(row for row in product.movements if row.kind == KIND_TF)
    assert transfer.qty == -5
    assert transfer.unit_cost == 3


def test_opening_peel_uses_the_book_year():
    layers, left = peel_opening(
        4,
        [_receipt(date(2026, 6, 1), 4, True, "V26", 1, cost=5)],
        year_start=date(2027, 1, 1),
    )
    assert left == 0
    assert layers[0].billno == "V26"
    assert layers[0].qty == 4
    later, _rest = peel_opening(
        4,
        [_receipt(date(2026, 6, 1), 4, True, "V26", 1, cost=5)],
        year_start=date(2026, 1, 1),
    )
    assert later == []


def test_closed_year_stays_frozen_and_the_next_year_is_created():
    from src.kcw.vat_inventory_job import should_rebuild_year

    assert should_rebuild_year(2026, 2026, False) is True
    assert should_rebuild_year(2026, 2027, True) is False
    assert should_rebuild_year(2027, 2027, False) is True
    assert should_rebuild_year(2028, 2027, False) is False


def test_opening_walks_todays_vat_on_hand_back_through_the_vat_pile():
    assert vat_pile_opening(vat_on_hand=60, vat_receipts=0, vat_issues=0) == 60
    assert vat_pile_opening(vat_on_hand=10, vat_receipts=20, vat_issues=70) == 60
    products = build_hq_and_syp(
        bcode="N",
        descr="mixed",
        hq=SiteBook(
            actual=130,
            ytd_pi=30,
            pre_supplier=[
                _receipt(date(2025, 1, 1), 60, True, "V", 1, cost=4),
                _receipt(date(2025, 6, 1), 40, False, "N", 2, cost=1),
            ],
            supplier_ytd=[_receipt(date(2026, 2, 1), 30, False, "N2", 3, cost=2)],
        ),
        syp=SiteBook(),
    )
    by_site = {row.site: row for row in products}
    assert by_site["hq"].open_qty == 60
    assert by_site["hq"].purchase_qty == 0
    assert by_site["hq"].qty == 60
    assert "syp" not in by_site


def test_transfer_of_older_non_vat_stays_out_of_the_vat_book():
    products = build_hq_and_syp(
        bcode="M",
        descr="old non vat",
        hq=SiteBook(
            actual=10,
            ytd_si=10,
            pre_supplier=[
                _receipt(date(2025, 1, 1), 10, False, "N", 1, cost=1),
                _receipt(date(2025, 6, 1), 10, True, "V", 2, cost=7),
            ],
            transfer_out=[_flow(KIND_TF, 10, "TFV6901-009")],
        ),
        syp=SiteBook(actual=10, ytd_pi=10),
    )
    by_site = {row.site: row for row in products}
    hq = by_site["hq"]
    assert hq.open_qty == 10
    assert hq.tf_qty == 0
    assert hq.qty == 10
    assert hq.layers[0].billno == "V"
    assert "syp" not in by_site


def test_transfer_keeps_units_taken_from_a_vat_supplier_bill():
    products = build_hq_and_syp(
        bcode="M2",
        descr="old vat",
        hq=SiteBook(
            actual=10,
            ytd_si=10,
            pre_supplier=[
                _receipt(date(2025, 1, 1), 10, True, "V", 1, cost=4),
                _receipt(date(2025, 6, 1), 10, False, "N", 2, cost=1),
            ],
            transfer_out=[_flow(KIND_TF, 10, "TFV6903-001")],
        ),
        syp=SiteBook(actual=10, ytd_pi=10),
    )
    by_site = {row.site: row for row in products}
    hq = by_site["hq"]
    syp = by_site["syp"]
    assert hq.open_qty == 10
    assert hq.tf_qty == -10
    assert hq.qty == 0
    assert syp.open_qty == 0
    assert syp.tf_qty == 10
    assert syp.qty == 10
    transfer = next(row for row in syp.movements if row.kind == KIND_TF)
    assert transfer.unit_cost == 4
    assert transfer.cost_billno == "V"
    assert transfer.qty == 10


def test_syp_opening_takes_the_oldest_vat_layers():
    products = build_hq_and_syp(
        bcode="O",
        descr="open",
        hq=SiteBook(
            actual=4,
            pre_supplier=[
                _receipt(date(2025, 1, 1), 6, True, "OLD", 1, cost=4),
                _receipt(date(2025, 6, 1), 4, True, "NEW", 2, cost=9),
            ],
        ),
        syp=SiteBook(
            actual=6,
            pre_transfer=[_receipt(date(2025, 12, 1), 6, False, "TFV6812-001", 3)],
        ),
    )
    by_site = {row.site: row for row in products}
    assert by_site["syp"].open_qty == 6
    assert by_site["syp"].layers[0].billno == "OLD"
    assert by_site["syp"].layers[0].unit_cost == 4
    assert by_site["hq"].open_qty == 4
    assert by_site["hq"].layers[0].billno == "NEW"
    assert by_site["hq"].layers[0].unit_cost == 9


def test_credit_note_shows_the_sale_it_reverses():
    product = build_vat_product(
        bcode="A",
        descr="oil",
        actual_qty=4,
        pre_receipts=[],
        ytd_purchase_units=0,
        ytd_issue_units=0,
        purchases=[_flow(KIND_PI, 5, "PI1", day=2, cost=8)],
        sales=[],
        rvs=[],
        tars=[
            _flow(KIND_TAR, 1, "TAR1", day=10),
            Flow(
                billdate=date(2026, 3, 12),
                billno="CNTAR1",
                units=-1,
                kind=KIND_TAR,
                ref_billno="TAR1",
            ),
            _flow(KIND_TAR, 1, "TAR2", day=20),
        ],
        adjustments=[],
        opening_layers=[],
    )
    assert product is not None
    assert product.qty == 4
    by_bill = {row.billno: row for row in product.movements}
    assert by_bill["TAR1"].unit_cost == 8
    assert by_bill["TAR1"].cost_billno == "PI1"
    note = by_bill["CNTAR1"]
    assert note.qty == 1
    assert note.ref_billno == "TAR1"
    assert note.unit_cost == 8
    assert note.cost_billno == "PI1"
    assert by_bill["TAR2"].unit_cost is None
    assert by_bill["TAR2"].ref_billno == "CNTAR1"


def test_free_pieces_share_the_bill_cost_in_vat_stock():
    from collections import defaultdict

    import pandas as pd

    from src.kcw.vat_inventory_job import _add_pidet, _Book

    frame = pd.DataFrame(
        {
            "line_id": [1, 2, 3],
            "bcode": ["A", "A", "B"],
            "billno": ["PI1", "PI1", None],
            "billdate": pd.to_datetime(["2026-02-01", "2026-02-01", "2026-02-01"]),
            "units": [10.0, 1.0, 1.0],
            "amount": [28000.0, 0.0, float("nan")],
            "taxic": ["N", "N", None],
            "isvat": ["Y", "Y", "Y"],
            "supplier": ["7PB", "7PB", None],
        }
    )
    books = defaultdict(_Book)
    _add_pidet(books, frame, "hq", year_start=date(2026, 1, 1), year_end=date(2027, 1, 1))
    flows = books["A"].hq.purchases
    assert [flow.units for flow in flows] == [10.0, 1.0]
    assert all(abs(flow.unit_cost - 28000 / 11) < 1e-9 for flow in flows)
    assert books["B"].hq.purchases[0].unit_cost == 0.0
