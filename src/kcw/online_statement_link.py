"""Link marketplace settlement payouts to PARTS9 TAD bills.

Reads KCW-Data/kcw_analytics/01_raw/statement/online/{Lazada,Shopee,Tiktok}.
Each payout is money that actually left the marketplace wallet for the bank.
Shopee My Income workbooks (Summary / Income / Adjustment) carry the order
fee columns the wallet export left out. Their released total still omits the
30-baht pickup fee, so that fee is filled from the matching bank credit.
Orders and fee lines inside that payout are matched to raw HQ SIMAS by the PO
column: exact order id, or the order id with a short head/tail trimmed
(Lazada drops the first 2 digits, TikTok the first 3, Shopee is exact).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from zoneinfo import ZoneInfo

BKK = ZoneInfo("Asia/Bangkok")
Q = Decimal("0.01")
PLATFORM_DIRS = {
    "Lazada": "lazada",
    "Shopee": "shopee",
    "Tiktok": "tiktok",
}
MATCH_TRIMS = (1, 2, 3)
MIN_PO_LEN = 10


def _q(value: Decimal) -> Decimal:
    return value.quantize(Q, rounding=ROUND_HALF_UP)


def as_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if value.is_integer():
            return str(int(value))
        return str(value).strip()
    return str(value).strip()


def as_decimal(value: object) -> Decimal:
    if value is None or value == "":
        return Decimal("0")
    if isinstance(value, Decimal):
        return _q(value)
    text = as_text(value).replace(",", "")
    # TikTok writes "/" in empty amount and reason cells.
    if text in {"", "-", "/"}:
        return Decimal("0")
    return _q(Decimal(text))


def as_aware(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=BKK)
    return value.astimezone(BKK)


def _coerce_datetime(value: object) -> datetime | None:
    if isinstance(value, datetime):
        return as_aware(value)
    if isinstance(value, date):
        return as_aware(datetime(value.year, value.month, value.day))
    return _parse_date(as_text(value), ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d", "%Y/%m/%d"))


def _parse_date(text: str, formats: tuple[str, ...]) -> datetime | None:
    raw = (text or "").strip()
    if not raw:
        return None
    for fmt in formats:
        try:
            return as_aware(datetime.strptime(raw, fmt))
        except ValueError:
            continue
    return None


@dataclass
class FeeLine:
    name: str
    amount: Decimal


@dataclass
class StatementLine:
    kind: str  # order | adjustment
    order_id: str
    fee_name: str
    detail: str
    gross: Decimal
    expense: Decimal
    net: Decimal
    fees: list[FeeLine] = field(default_factory=list)
    txn_at: datetime | None = None


@dataclass
class Payout:
    platform: str
    shop: str
    payout_at: datetime | None
    amount: Decimal
    reference: str
    status: str  # transferred | pending
    source_file: str
    note: str
    lines: list[StatementLine] = field(default_factory=list)

    @property
    def payout_key(self) -> str:
        when = self.payout_at.isoformat() if self.payout_at else ""
        # Wallet remainder is one row per shop. A dated statement stays unique.
        if self.status == "pending" and self.reference == "ยังไม่ถอนเข้าบัญชี":
            return f"pending|{self.platform}|{self.shop}"
        return f"{self.platform}|{self.shop}|{when}|{self.reference}|{self.amount}"


@dataclass
class BillLink:
    platform: str
    order_id: str
    payout_key: str
    billno: str
    po: str
    match_method: str
    bill_date: str
    aftertax: Decimal | None
    acctname: str
    canceled: bool


def statement_root() -> Path:
    from src.kcw.paths import raw_dir

    return raw_dir() / "statement" / "online"


def simas_csv_path() -> Path:
    from src.kcw.paths import raw_dir

    return raw_dir() / "raw_hq_simas_sales_bills.csv"


def _iter_workbooks(root: Path):
    from openpyxl import load_workbook

    for folder_name, platform in PLATFORM_DIRS.items():
        platform_dir = root / folder_name
        if not platform_dir.is_dir():
            continue
        for shop_dir in sorted(p for p in platform_dir.iterdir() if p.is_dir()):
            for path in sorted(shop_dir.glob("*.xlsx")):
                if path.name.startswith("~$"):
                    continue
                wb = load_workbook(path, read_only=True, data_only=True)
                try:
                    yield platform, shop_dir.name, path, wb
                finally:
                    wb.close()


def _sheet_rows(wb, preferred: tuple[str, ...]) -> list[tuple]:
    name = next((n for n in preferred if n in wb.sheetnames), None)
    if name is None:
        for sheet_name in wb.sheetnames:
            if any(token in sheet_name for token in preferred):
                name = sheet_name
                break
    if name is None:
        return []
    return [tuple(row) for row in wb[name].iter_rows(values_only=True)]


def parse_lazada_rows(
    rows: list[tuple],
    *,
    shop: str,
    source_file: str,
) -> list[Payout]:
    if not rows:
        return []
    header = [as_text(c) for c in rows[0]]
    idx = {name: i for i, name in enumerate(header)}
    needed = ("Amount", "Statement", "Paid Status", "Order No.", "Fee Name", "Transaction Type")
    if any(name not in idx for name in needed):
        return []

    grouped: dict[str, list[tuple]] = {}
    for row in rows[1:]:
        if not row or all(cell is None or as_text(cell) == "" for cell in row):
            continue
        statement = as_text(row[idx["Statement"]]) or "(no statement)"
        grouped.setdefault(statement, []).append(row)

    payouts: list[Payout] = []
    for statement, group in grouped.items():
        by_order: dict[str, list[tuple]] = {}
        for row in group:
            by_order.setdefault(as_text(row[idx["Order No."]]), []).append(row)
        lines: list[StatementLine] = []
        paid_flags = set()
        for order_id, order_rows in by_order.items():
            fees: list[FeeLine] = []
            gross = Decimal("0")
            expense = Decimal("0")
            detail = ""
            for row in order_rows:
                amount = as_decimal(row[idx["Amount"]])
                fee_name = as_text(row[idx["Fee Name"]]) or as_text(row[idx["Transaction Type"]])
                if not detail:
                    detail = as_text(row[idx["Transaction Type"]])
                paid_flags.add(as_text(row[idx["Paid Status"]]).lower())
                if amount >= 0:
                    gross += amount
                else:
                    expense += amount
                fees.append(FeeLine(name=fee_name, amount=amount))
            kind = "order" if order_id else "adjustment"
            lines.append(
                StatementLine(
                    kind=kind,
                    order_id=order_id,
                    fee_name="",
                    detail=detail,
                    gross=_q(gross),
                    expense=_q(expense),
                    net=_q(gross + expense),
                    fees=fees,
                )
            )
        net = _q(sum((line.net for line in lines), Decimal("0")))
        start = statement.split("-")[0].strip()
        payout_at = _parse_date(start, ("%d %b %Y", "%d %B %Y"))
        transferred = paid_flags <= {"paid", ""}
        payouts.append(
            Payout(
                platform="lazada",
                shop=shop,
                payout_at=payout_at,
                amount=net,
                reference=statement,
                status="transferred" if transferred else "pending",
                source_file=source_file,
                note="ยอดสุทธิของ Statement ที่ Lazada จ่ายแล้ว",
                lines=lines,
            )
        )
    return payouts


def parse_shopee_rows(
    rows: list[tuple],
    *,
    shop: str,
    source_file: str,
) -> list[Payout]:
    header_at = None
    for i, row in enumerate(rows):
        if row and as_text(row[0]) == "วันที่" and len(row) > 3 and as_text(row[1]) == "ประเภทการทำธุรกรรม":
            header_at = i
            break
    if header_at is None:
        return []

    parsed: list[tuple[datetime, str, str, str, Decimal, str]] = []
    for row in rows[header_at + 1 :]:
        if not row or as_text(row[0]) == "":
            continue
        txn_at = _parse_date(as_text(row[0]), ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d"))
        if txn_at is None:
            continue
        txn_type = as_text(row[1])
        detail = as_text(row[2]) if len(row) > 2 else ""
        order_id = as_text(row[3]) if len(row) > 3 else ""
        if order_id == "-":
            order_id = ""
        amount = as_decimal(row[5]) if len(row) > 5 else Decimal("0")
        status = as_text(row[6]) if len(row) > 6 else ""
        parsed.append((txn_at, txn_type, detail, order_id, amount, status))
    parsed.sort(key=lambda item: item[0])

    payouts: list[Payout] = []
    bucket: list[tuple] = []

    def close_pending(items: list[tuple]) -> None:
        if not items:
            return
        lines = [_shopee_line(*item) for item in items]
        net = _q(sum((line.net for line in lines), Decimal("0")))
        payouts.append(
            Payout(
                platform="shopee",
                shop=shop,
                payout_at=items[-1][0],
                amount=net,
                reference="ยังไม่ถอนเข้าบัญชี",
                status="pending",
                source_file=source_file,
                note="รายการในวอลเล็ตหลังการถอนครั้งล่าสุด ยังไม่เข้าบัญชี",
                lines=lines,
            )
        )

    for item in parsed:
        txn_at, txn_type, detail, _order_id, amount, status = item
        if txn_type == "การถอนเงิน" and status == "ทำรายการสำเร็จ":
            lines = [_shopee_line(*b) for b in bucket]
            payouts.append(
                Payout(
                    platform="shopee",
                    shop=shop,
                    payout_at=txn_at,
                    amount=_q(abs(amount)),
                    reference=detail or "การถอนเงิน",
                    status="transferred",
                    source_file=source_file,
                    note="ผลรวมรายรับและค่าปรับในวอลเล็ตก่อนการถอนเข้าบัญชี",
                    lines=lines,
                )
            )
            bucket = []
            continue
        if txn_type == "การถอนเงิน":
            continue
        bucket.append(item)
    close_pending(bucket)
    return payouts


def _shopee_line(
    txn_at: datetime,
    txn_type: str,
    detail: str,
    order_id: str,
    amount: Decimal,
    _status: str,
) -> StatementLine:
    if order_id and txn_type == "รายรับจากคำสั่งซื้อ":
        return StatementLine(
            kind="order",
            order_id=order_id,
            fee_name=txn_type,
            detail=detail,
            gross=amount,
            expense=Decimal("0"),
            net=amount,
            txn_at=txn_at,
        )
    return StatementLine(
        kind="adjustment",
        order_id=order_id,
        fee_name=txn_type or detail or "รายการปรับปรุง",
        detail=detail,
        gross=amount if amount > 0 else Decimal("0"),
        expense=amount if amount < 0 else Decimal("0"),
        net=amount,
        fees=[FeeLine(name=txn_type or detail or "รายการปรับปรุง", amount=amount)],
        txn_at=txn_at,
    )


# Shopee My Income: money columns that add up to จำนวนเงินทั้งหมดที่โอนแล้ว.
_SHOPEE_MONEY_START = "สินค้าราคาปกติ"
_SHOPEE_MONEY_END = "โบนัสส่วนลดเครื่องเก่าแลกใหม่จากผู้ขาย"
_SHOPEE_NET_PREFIX = "จำนวนเงินทั้งหมดที่โอนแล้ว"
_SHOPEE_INCOME_NOTE = "รายงานรายรับ Shopee พร้อมรายละเอียดค่าใช้จ่าย"
# Wallet pickup fee is 30 baht per pickup and is absent from the income workbook.
_SHOPEE_PICKUP_FEE = Decimal("30")
_SHOPEE_MAX_PICKUP_FEE = Decimal("360")
_SHOPEE_PICKUP_NAME = "Charging Pick up fee"


def _header_map(header: list[str]) -> dict[str, int]:
    found: dict[str, int] = {}
    for index, name in enumerate(header):
        if name and name not in found:
            found[name] = index
    return found


def _row_header(row: tuple) -> list[str]:
    return [as_text(cell) for cell in row]


def _find_header(rows: list[tuple], required: tuple[str, ...]) -> tuple[int, list[str]] | None:
    for index, row in enumerate(rows):
        if not row:
            continue
        header = _row_header(row)
        if all(any(cell == name or cell.startswith(name) for cell in header) for name in required):
            return index, header
    return None


def _column(header: list[str], name: str) -> int | None:
    for index, cell in enumerate(header):
        if cell == name or cell.startswith(name):
            return index
    return None


def _cell(row: tuple, index: int | None) -> object:
    if index is None or index >= len(row):
        return None
    return row[index]


def _summary_period(rows: list[tuple]) -> tuple[datetime | None, datetime | None]:
    start = end = None
    for row in rows:
        if not row:
            continue
        label = as_text(row[0])
        if label == "จาก":
            start = _coerce_datetime(row[1] if len(row) > 1 else None)
        elif label == "ถึง":
            end = _coerce_datetime(row[1] if len(row) > 1 else None)
    return start, end


def _preamble_period(rows: list[tuple], header_at: int) -> tuple[datetime | None, datetime | None]:
    for index, row in enumerate(rows[:header_at]):
        labels = _row_header(row)
        if "จาก" not in labels or "ถึง" not in labels or index + 1 >= header_at:
            continue
        values = rows[index + 1]
        return (
            _coerce_datetime(_cell(values, labels.index("จาก"))),
            _coerce_datetime(_cell(values, labels.index("ถึง"))),
        )
    return None, None


def _shopee_money_line(
    row: tuple,
    header: list[str],
    *,
    kind: str,
    order_id: str,
    fee_name: str,
    detail: str,
    txn_at: datetime | None,
    net_value: object | None = None,
) -> StatementLine | None:
    start = _column(header, _SHOPEE_MONEY_START)
    end = _column(header, _SHOPEE_MONEY_END)
    if start is None or end is None or end < start:
        return None
    fees: list[FeeLine] = []
    gross = Decimal("0")
    expense = Decimal("0")
    for index in range(start, end + 1):
        if index >= len(header) or not header[index]:
            continue
        amount = as_decimal(_cell(row, index))
        if amount == 0:
            continue
        fees.append(FeeLine(name=header[index], amount=amount))
        if amount > 0:
            gross += amount
        else:
            expense += amount
    net_col = _column(header, _SHOPEE_NET_PREFIX)
    net = as_decimal(net_value) if net_value is not None else as_decimal(_cell(row, net_col))
    if net == 0 and not fees:
        return None
    return StatementLine(
        kind=kind,
        order_id=order_id,
        fee_name=fee_name,
        detail=detail,
        gross=_q(gross),
        expense=_q(expense),
        net=_q(net),
        fees=fees,
        txn_at=txn_at,
    )


def parse_shopee_income_rows(
    income_rows: list[tuple],
    adjustment_rows: list[tuple] | None = None,
    summary_rows: list[tuple] | None = None,
    *,
    shop: str,
    source_file: str,
) -> list[Payout]:
    """Parse a Shopee My Income workbook into one settlement payout.

    Income rows keep each fee column. Adjustment rows are wallet corrections
    in the same period. The pickup fee is not in this file.
    """
    found = _find_header(income_rows, ("ลำดับที่", "หมายเลขคำสั่งซื้อ", _SHOPEE_NET_PREFIX))
    if found is None:
        return []
    header_at, header = found
    if _column(header, _SHOPEE_MONEY_START) is None or _column(header, _SHOPEE_MONEY_END) is None:
        return []

    order_at = _column(header, "หมายเลขคำสั่งซื้อ")
    when_at = _column(header, "วันที่โอนชำระเงินสำเร็จ")
    pay_at = _column(header, "ช่องทางการชำระเงินของผู้ซื้อ")
    lines: list[StatementLine] = []
    for row in income_rows[header_at + 1 :]:
        if not row or not as_text(row[0]).isdigit():
            continue
        order_id = as_text(_cell(row, order_at))
        if order_id in {"", "-"}:
            order_id = ""
        line = _shopee_money_line(
            row,
            header,
            kind="order" if order_id else "adjustment",
            order_id=order_id,
            fee_name="รายรับจากคำสั่งซื้อ" if order_id else "รายการปรับปรุง",
            detail=as_text(_cell(row, pay_at)),
            txn_at=_coerce_datetime(_cell(row, when_at)),
        )
        if line is not None:
            lines.append(line)

    adjustment_header = _find_header(
        adjustment_rows or [],
        ("ลำดับที่", "ยอดที่ปรับปรุง", "รหัสคำสั่งซื้อที่เกี่ยวข้อง"),
    )
    if adjustment_header is not None:
        adj_at, adj_header = adjustment_header
        amount_at = _column(adj_header, "ยอดที่ปรับปรุง")
        order_at = _column(adj_header, "รหัสคำสั่งซื้อที่เกี่ยวข้อง")
        type_at = _column(adj_header, "ประเภทการปรับปรุง")
        reason_at = _column(adj_header, "เหตุผลในการปรับปรุงยอดเงิน")
        when_at = _column(adj_header, "วันที่โอนยอดเงินที่ปรับปรุง")
        for row in (adjustment_rows or [])[adj_at + 1 :]:
            if not row or not as_text(row[0]).isdigit():
                continue
            amount = as_decimal(_cell(row, amount_at))
            if amount == 0:
                continue
            fee_name = as_text(_cell(row, type_at)) or "รายการปรับปรุง"
            order_id = as_text(_cell(row, order_at))
            if order_id in {"", "-"}:
                order_id = ""
            lines.append(
                StatementLine(
                    kind="adjustment",
                    order_id=order_id,
                    fee_name=fee_name,
                    detail=as_text(_cell(row, reason_at)),
                    gross=amount if amount > 0 else Decimal("0"),
                    expense=amount if amount < 0 else Decimal("0"),
                    net=amount,
                    fees=[FeeLine(name=fee_name, amount=amount)],
                    txn_at=_coerce_datetime(_cell(row, when_at)),
                )
            )
    if not lines:
        return []

    start, end = _summary_period(summary_rows or [])
    if start is None or end is None:
        preamble_start, preamble_end = _preamble_period(income_rows, header_at)
        start = start or preamble_start
        end = end or preamble_end
    payout_at = end or start or max((line.txn_at for line in lines if line.txn_at), default=None)
    start_text = start.date().isoformat() if start else ""
    end_text = end.date().isoformat() if end else ""
    reference = f"{start_text} – {end_text}".strip(" –") or "รายงานรายรับ"
    amount = _q(sum((line.net for line in lines), Decimal("0")))
    return [
        Payout(
            platform="shopee",
            shop=shop,
            payout_at=payout_at,
            amount=amount,
            reference=reference,
            status="transferred",
            source_file=source_file,
            note=_SHOPEE_INCOME_NOTE,
            lines=lines,
        )
    ]


def parse_shopee_workbook(wb, *, shop: str, source_file: str) -> list[Payout]:
    income = parse_shopee_income_rows(
        _sheet_rows(wb, ("Income",)),
        _sheet_rows(wb, ("Adjustment",)),
        _sheet_rows(wb, ("Summary",)),
        shop=shop,
        source_file=source_file,
    )
    if income:
        return income
    return parse_shopee_rows(
        _sheet_rows(wb, ("Transaction Report",)),
        shop=shop,
        source_file=source_file,
    )


def reconcile_shopee_pickup_fees(payouts: list[Payout], credits: list[BankCredit]) -> None:
    """Fill the pickup fee the income report omits, when one bank credit fits.

    The credit is the released total minus 30 baht per pickup, paid within
    10 days of the period end. An exact payout amount keeps the credit for the
    normal matcher. Ambiguous gaps are left unchanged.
    """
    reserved = {
        _q(payout.amount)
        for payout in payouts
        if payout.platform == "shopee" and payout.status == "transferred"
    }
    shopee_credits = [
        credit
        for credit in credits
        if bank_platform(credit.description) == "shopee" and _q(credit.amount) not in reserved
    ]
    candidates = [
        payout
        for payout in payouts
        if payout.platform == "shopee"
        and payout.status == "transferred"
        and payout.note.startswith("รายงานรายรับ")
    ]
    pairs: list[tuple[Decimal, int, Payout, BankCredit]] = []
    for payout in candidates:
        day = _payout_day(payout)
        if day is None:
            continue
        for credit in shopee_credits:
            diff = _q(payout.amount - credit.amount)
            if diff <= 0 or diff > _SHOPEE_MAX_PICKUP_FEE or diff % _SHOPEE_PICKUP_FEE != 0:
                continue
            lag = (credit.txn_date - day).days
            if lag < 0 or lag > _MAX_BANK_LAG_DAYS:
                continue
            pairs.append((diff, lag, payout, credit))

    by_payout: dict[int, list[tuple[Decimal, int, Payout, BankCredit]]] = {}
    by_credit: dict[str, list[tuple[Decimal, int, Payout, BankCredit]]] = {}
    for item in pairs:
        by_payout.setdefault(id(item[2]), []).append(item)
        by_credit.setdefault(item[3].statement_line_id, []).append(item)

    def unique_best(
        groups: dict,
    ) -> dict:
        chosen = {}
        for key, items in groups.items():
            items.sort(key=lambda pair: (pair[0], pair[1], pair[3].statement_line_id))
            best = items[0]
            if sum(1 for pair in items if pair[0] == best[0]) != 1:
                continue
            chosen[key] = best
        return chosen

    payout_best = unique_best(by_payout)
    credit_best = unique_best(by_credit)
    for payout_id, best in payout_best.items():
        diff, _lag, payout, credit = best
        other = credit_best.get(credit.statement_line_id)
        if other is None or other[2] is not payout or id(other[2]) != payout_id:
            continue
        payout.lines.append(
            StatementLine(
                kind="adjustment",
                order_id="",
                fee_name=_SHOPEE_PICKUP_NAME,
                detail="ค่าบริการรับพัสดุที่รายงานรายรับไม่ได้แสดง",
                gross=Decimal("0"),
                expense=-diff,
                net=-diff,
                fees=[FeeLine(name=_SHOPEE_PICKUP_NAME, amount=-diff)],
                txn_at=payout.payout_at,
            )
        )
        payout.amount = _q(credit.amount)


def parse_tiktok_rows(
    order_rows: list[tuple],
    withdraw_rows: list[tuple],
    *,
    shop: str,
    source_file: str,
) -> tuple[list[StatementLine], list[Payout]]:
    orders = _tiktok_orders(order_rows)
    withdrawals = _tiktok_withdrawals(withdraw_rows, shop=shop, source_file=source_file)
    return orders, withdrawals


def _tiktok_fee_end(idx: dict[str, int], header_len: int) -> int:
    """Stop fee columns before the adjustment amount and the text that follows it.

    Older ICE exports named the adjustment จำนวนการปรับยอด. The Dec 2026
    export renamed that amount to การปรับยอด and added เหตุผลในการปรับ,
    which holds "/" or a Thai reason. Reading through the end of the header
    then raises decimal.ConversionSyntax.
    """
    for name in (
        "จำนวนการปรับยอด",
        "การปรับยอด",
        "เหตุผลในการปรับ",
        "หมายเลขคำสั่งซื้อที่เกี่ยวข้อง",
    ):
        if name in idx:
            return idx[name]
    return header_len


def _tiktok_orders(rows: list[tuple]) -> list[StatementLine]:
    if not rows:
        return []
    header = [as_text(c) for c in rows[0]]
    idx = {name: i for i, name in enumerate(header) if name}
    id_col = idx.get("หมายเลขคำสั่งซื้อ/การปรับ")
    if id_col is None:
        return []
    type_col = idx.get("ประเภทธุรกรรม")
    when_col = idx.get("เวลาที่ชำระคำสั่งซื้อ")
    net_col = idx.get("ยอดการชำระเงินทั้งหมด")
    gross_col = idx.get("รายได้ทั้งหมด")
    fee_total_col = idx.get("ค่าธรรมเนียมทั้งหมด")
    fee_start = fee_total_col + 1 if fee_total_col is not None else None
    fee_end = _tiktok_fee_end(idx, len(header))

    lines: list[StatementLine] = []
    for row in rows[1:]:
        if not row or id_col >= len(row):
            continue
        order_id = as_text(row[id_col])
        if not order_id:
            continue
        net = as_decimal(row[net_col]) if net_col is not None and net_col < len(row) else Decimal("0")
        gross = as_decimal(row[gross_col]) if gross_col is not None and gross_col < len(row) else net
        expense = (
            as_decimal(row[fee_total_col])
            if fee_total_col is not None and fee_total_col < len(row)
            else _q(net - gross)
        )
        fees: list[FeeLine] = []
        if fee_start is not None:
            for col in range(fee_start, min(fee_end, len(header), len(row))):
                amount = as_decimal(row[col])
                if amount == 0:
                    continue
                fees.append(FeeLine(name=header[col], amount=amount))
        txn_type = as_text(row[type_col]) if type_col is not None and type_col < len(row) else ""
        txn_at = None
        if when_col is not None and when_col < len(row):
            txn_at = _parse_date(as_text(row[when_col]), ("%Y/%m/%d", "%Y-%m-%d"))
        lines.append(
            StatementLine(
                kind="order" if txn_type in {"", "คำสั่งซื้อ"} else "adjustment",
                order_id=order_id,
                fee_name=txn_type,
                detail=txn_type,
                gross=gross,
                expense=expense,
                net=net,
                fees=fees,
                txn_at=txn_at,
            )
        )
    return lines


_TIKTOK_WITHDRAWAL_TYPES = {"withdrawal", "จำนวนเงินที่ชำระ"}
_TIKTOK_TRANSFERRED_STATUSES = {"transferred", "โอนสำเร็จแล้ว", "ชำระเงินแล้ว"}


def _tiktok_is_withdrawal(value: object) -> bool:
    return as_text(value).lower() in _TIKTOK_WITHDRAWAL_TYPES


def _tiktok_is_transferred(value: object) -> bool:
    return as_text(value).lower() in _TIKTOK_TRANSFERRED_STATUSES


def _tiktok_withdrawals(
    rows: list[tuple],
    *,
    shop: str,
    source_file: str,
) -> list[Payout]:
    if not rows:
        return []
    header = [as_text(c) for c in rows[0]]
    idx = {name: i for i, name in enumerate(header) if name}
    type_col = idx.get("ประเภทธุรกรรม", 0)
    ref_col = idx.get("ID อ้างอิง", 1)
    amount_col = idx.get("จำนวน", 3)
    status_col = idx.get("สถานะ", 4)
    when_col = idx.get("เวลาที่สำเร็จ", 5)
    bank_col = idx.get("บัญชีธนาคาร", 6)
    payouts: list[Payout] = []
    for row in rows[1:]:
        if not row or type_col >= len(row):
            continue
        if not _tiktok_is_withdrawal(row[type_col] if type_col < len(row) else ""):
            continue
        status = as_text(row[status_col]) if status_col < len(row) else ""
        if not _tiktok_is_transferred(status):
            continue
        when_text = as_text(row[when_col]) if when_col < len(row) else ""
        payout_at = _parse_date(when_text, ("%Y/%m/%d", "%Y-%m-%d"))
        amount = as_decimal(row[amount_col]) if amount_col < len(row) else Decimal("0")
        reference = as_text(row[ref_col]) if ref_col < len(row) else ""
        bank = as_text(row[bank_col]) if bank_col < len(row) else ""
        payouts.append(
            Payout(
                platform="tiktok",
                shop=shop,
                payout_at=payout_at,
                amount=_q(abs(amount)),
                reference=reference or "Withdrawal",
                status="transferred",
                source_file=source_file,
                note=(
                    f"ถอนเข้าบัญชี {bank}".strip()
                    + " — ออเดอร์ที่วันเงินเข้าก่อนวันถอน"
                ),
                lines=[],
            )
        )
    return payouts


def assign_tiktok(
    orders: list[StatementLine],
    withdrawals: list[Payout],
    *,
    shop: str,
    source_file: str,
) -> list[Payout]:
    """Sweep each order into the next withdrawal after its settlement day.

    A withdrawal on day D pays earnings settled on or after the previous
    withdrawal day and strictly before D. Earnings that land on D itself
    wait for the following withdrawal. The 30 Sep withdrawal of 18,266.25
    is earnings from 23–29 Sep; the 7 Oct withdrawal of 18,341.76 is
    earnings from 30 Sep–6 Oct, not the 7 Oct earnings.
    """
    withdrawals = sorted(withdrawals, key=lambda p: p.payout_at or datetime.min.replace(tzinfo=BKK))
    pending: list[StatementLine] = []
    for order in orders:
        placed = False
        prev: datetime | None = None
        for payout in withdrawals:
            if payout.payout_at is None or order.txn_at is None:
                continue
            settled = order.txn_at.date()
            if settled < payout.payout_at.date() and (
                prev is None or settled >= prev.date()
            ):
                payout.lines.append(order)
                placed = True
                break
            prev = payout.payout_at
        if not placed:
            pending.append(order)
    if pending:
        last = max((line.txn_at for line in pending if line.txn_at), default=None)
        net = _q(sum((line.net for line in pending), Decimal("0")))
        withdrawals.append(
            Payout(
                platform="tiktok",
                shop=shop,
                payout_at=last,
                amount=net,
                reference="ยังไม่ถอนเข้าบัญชี",
                status="pending",
                source_file=source_file,
                note="เงินเข้าวอลเล็ตในวันถอนหรือหลังจากนั้น ยังไม่เข้าบัญชี",
                lines=pending,
            )
        )
    return withdrawals


def collect_payouts(root: Path | None = None) -> list[Payout]:
    root = root or statement_root()
    lazada_shopee: list[Payout] = []
    tiktok_orders: dict[str, list[StatementLine]] = {}
    tiktok_withdrawals: dict[str, list[Payout]] = {}
    tiktok_files: dict[str, str] = {}

    for platform, shop, path, wb in _iter_workbooks(root):
        rel = str(path.relative_to(root))
        if platform == "lazada":
            lazada_shopee.extend(parse_lazada_rows(_sheet_rows(wb, ("Transaction Overview",)), shop=shop, source_file=rel))
        elif platform == "shopee":
            lazada_shopee.extend(parse_shopee_workbook(wb, shop=shop, source_file=rel))
        elif platform == "tiktok":
            orders, withdrawals = parse_tiktok_rows(
                _sheet_rows(wb, ("รายละเอียดคำสั่งซื้อ", "Order details")),
                _sheet_rows(wb, ("บันทึกการถอน", "Withdrawals")),
                shop=shop,
                source_file=rel,
            )
            tiktok_orders.setdefault(shop, []).extend(orders)
            tiktok_withdrawals.setdefault(shop, []).extend(withdrawals)
            tiktok_files[shop] = rel

    payouts = _dedupe_payouts(lazada_shopee)
    drop_repeated_shopee_orders(payouts)
    for shop, orders in tiktok_orders.items():
        unique_orders = _dedupe_lines(orders)
        assigned = assign_tiktok(
            unique_orders,
            _dedupe_payouts(tiktok_withdrawals.get(shop, [])),
            shop=shop,
            source_file=tiktok_files.get(shop, ""),
        )
        payouts.extend(assigned)
    return payouts


def _dedupe_lines(lines: list[StatementLine]) -> list[StatementLine]:
    seen: set[tuple] = set()
    out: list[StatementLine] = []
    for line in lines:
        key = (line.kind, line.order_id, line.txn_at.isoformat() if line.txn_at else "", str(line.net))
        if key in seen:
            continue
        seen.add(key)
        out.append(line)
    return out


def drop_repeated_shopee_orders(payouts: list[Payout]) -> None:
    """Drop an income-file order that a later income file repeats at the same net.

    Weekly Shopee exports overlap on the boundary day. The later file is the
    settlement that pays those orders, so the earlier copy must not inflate
    that payout above the bank credit.
    """
    income = [
        payout
        for payout in payouts
        if payout.platform == "shopee" and payout.note.startswith(_SHOPEE_INCOME_NOTE)
    ]
    latest: dict[tuple[str, str, Decimal], datetime] = {}
    for payout in income:
        when = payout.payout_at or datetime.min.replace(tzinfo=BKK)
        for line in payout.lines:
            if not line.order_id:
                continue
            key = (payout.shop, line.order_id, _q(line.net))
            prev = latest.get(key)
            if prev is None or when > prev:
                latest[key] = when
    for payout in income:
        when = payout.payout_at or datetime.min.replace(tzinfo=BKK)
        kept: list[StatementLine] = []
        for line in payout.lines:
            key = (payout.shop, line.order_id, _q(line.net))
            if line.order_id and latest.get(key, when) > when:
                continue
            kept.append(line)
        if len(kept) == len(payout.lines):
            continue
        payout.lines = kept
        payout.amount = _q(sum((line.net for line in kept), Decimal("0")))


def _dedupe_payouts(payouts: list[Payout]) -> list[Payout]:
    """Overlapping weekly files repeat the same withdrawal. Keep the richer copy.

    The not-yet-withdrawn wallet row keeps the latest snapshot for that shop.
    """
    chosen: dict[str, Payout] = {}
    for payout in payouts:
        key = payout.payout_key
        current = chosen.get(key)
        if current is None:
            chosen[key] = payout
            continue
        if key.startswith("pending|"):
            current_at = current.payout_at or datetime.min.replace(tzinfo=BKK)
            incoming_at = payout.payout_at or datetime.min.replace(tzinfo=BKK)
            if incoming_at >= current_at:
                chosen[key] = payout
            continue
        if len(payout.lines) > len(current.lines):
            chosen[key] = payout
    return list(chosen.values())


def match_order(order_id: str, po_index: dict[str, list[dict]]) -> tuple[str, str, list[dict]] | None:
    oid = order_id.strip()
    if len(oid) < MIN_PO_LEN:
        return None
    strategies = [("exact", oid)]
    for n in MATCH_TRIMS:
        if len(oid) - n < MIN_PO_LEN:
            continue
        strategies.append((f"drop_front_{n}", oid[n:]))
        strategies.append((f"drop_end_{n}", oid[:-n]))
    for method, key in strategies:
        bills = po_index.get(key)
        if bills:
            return method, key, bills
    return None


def _is_tad(billno: str) -> bool:
    upper = billno.upper()
    return upper.startswith("TAD") or upper.startswith("CNTAD")


def _canceled(value: str) -> bool:
    return value.strip().upper() in {"1", "Y", "YES", "TRUE", "T"}


def load_tad_po_index(path: Path) -> dict[str, list[dict]]:
    index: dict[str, list[dict]] = {}
    with path.open(newline="", encoding="utf-8-sig", errors="replace") as handle:
        for row in csv.DictReader(handle):
            billno = (row.get("BILLNO") or "").strip()
            if not _is_tad(billno):
                continue
            po = (row.get("PO") or "").strip()
            if len(po) < MIN_PO_LEN:
                continue
            index.setdefault(po, []).append(
                {
                    "billno": billno,
                    "po": po,
                    "bill_date": (row.get("BILLDATE") or "").strip()[:10],
                    "aftertax": (row.get("AFTERTAX") or "").strip(),
                    "acctname": (row.get("ACCTNAME") or "").strip(),
                    "canceled": _canceled(row.get("CANCELED") or ""),
                }
            )
    return index


def link_bills(payouts: list[Payout], po_index: dict[str, list[dict]]) -> list[BillLink]:
    links: list[BillLink] = []
    seen: set[tuple] = set()
    for payout in payouts:
        for line in payout.lines:
            if not line.order_id:
                continue
            matched = match_order(line.order_id, po_index)
            if not matched:
                continue
            method, po, bills = matched
            for bill in bills:
                key = (payout.payout_key, line.order_id, bill["billno"])
                if key in seen:
                    continue
                seen.add(key)
                after = bill["aftertax"]
                links.append(
                    BillLink(
                        platform=payout.platform,
                        order_id=line.order_id,
                        payout_key=payout.payout_key,
                        billno=bill["billno"],
                        po=po,
                        match_method=method,
                        bill_date=bill["bill_date"],
                        aftertax=as_decimal(after) if after else None,
                        acctname=bill["acctname"],
                        canceled=bool(bill["canceled"]),
                    )
                )
    return links


def payout_totals(payout: Payout, links: list[BillLink]) -> dict:
    order_ids = {line.order_id for line in payout.lines if line.order_id}
    expense = _q(sum((line.expense for line in payout.lines), Decimal("0")))
    component_net = _q(sum((line.net for line in payout.lines), Decimal("0")))
    matched_ids = {link.order_id for link in links if link.payout_key == payout.payout_key}
    return {
        "order_count": len(order_ids),
        "expense_amount": expense,
        "component_net": component_net,
        "matched_order_count": len(matched_ids),
    }


def _fees_json(fees: list[FeeLine]) -> list[dict]:
    return [{"name": fee.name, "amount": str(fee.amount)} for fee in fees]


@dataclass(frozen=True)
class BankCredit:
    statement_line_id: str
    txn_date: date
    amount: Decimal
    description: str


@dataclass(frozen=True)
class BankDeposit:
    statement_line_id: str
    platform: str
    shop: str
    bank_date: date
    amount: Decimal
    period_from: date
    period_to: date
    payout_keys: tuple[str, ...]


# One Lazada/Shopee/TikTok bank credit is a shop's settlement week, paid a few days later.
# 10 days covers the usual 3–6 day Lazada lag plus one holiday slip (the 6 Oct 2026
# LAZ2 payout of 509.66 reached the bank on 15 Oct).
_MAX_SETTLEMENT_SPAN_DAYS = 6
_MAX_BANK_LAG_DAYS = 10


def bank_platform(description: str) -> str | None:
    text = (description or "").lower().replace("-", "").replace(" ", "")
    if "lazada" in text:
        return "lazada"
    if "shopee" in text or "0048471012131" in text or "9825080752" in text:
        return "shopee"
    if "tiktok" in text or "0041521670041" in text or "0246993647915" in text:
        return "tiktok"
    return None


def _payout_day(payout: Payout) -> date | None:
    if payout.payout_at is None:
        return None
    return as_aware(payout.payout_at).date()


def _pending_span(payout: Payout) -> tuple[date, date] | None:
    """Wallet remainder that has not been given a Withdrawal row yet.

    TikTok's weekly file lists the orders (and Earnings) that already equal the
    next bank credit, while the Withdrawal line for that sweep is still absent.
    The remainder is one payout, dated on its last order day, covering at most
    the same seven-day settlement window as a transferred week.
    """
    end = _payout_day(payout)
    if payout.status != "pending" or end is None or _q(payout.amount) == 0:
        return None
    start_dates = [
        as_aware(line.txn_at).date()
        for line in payout.lines
        if line.txn_at is not None and as_aware(line.txn_at) is not None
    ]
    start = min(start_dates) if start_dates else end
    if start > end or (end - start).days > _MAX_SETTLEMENT_SPAN_DAYS:
        return None
    return start, end


def match_bank_deposits(
    payouts: list[Payout],
    credits: list[BankCredit],
) -> list[BankDeposit]:
    """Link a bank credit to the statement days that sum to the same amount.

    A match is one shop, a window of at most seven calendar days, paid within
    10 days after the last statement day. Ambiguous sums are left unlinked.
    A not-yet-withdrawn wallet remainder is linked the same way when its amount
    is the only candidate for a credit the transferred weeks did not take.
    """
    grouped: dict[tuple[str, str], list[Payout]] = {}
    for payout in payouts:
        day = _payout_day(payout)
        if payout.status != "transferred" or day is None:
            continue
        grouped.setdefault((payout.platform, payout.shop), []).append(payout)

    windows: list[tuple[str, str, Decimal, date, date, tuple[str, ...]]] = []
    for (platform, shop), items in grouped.items():
        # A zero-net statement day (a refund that nets out) must not create a
        # second window with the same total as the real payout.
        items = [payout for payout in items if _q(payout.amount) != 0]
        items.sort(key=lambda payout: _payout_day(payout) or date.min)
        for start_i, first in enumerate(items):
            total = Decimal("0")
            keys: list[str] = []
            first_day = _payout_day(first)
            if first_day is None:
                continue
            for item in items[start_i:]:
                day = _payout_day(item)
                if day is None or (day - first_day).days > _MAX_SETTLEMENT_SPAN_DAYS:
                    break
                total += item.amount
                keys.append(item.payout_key)
                windows.append((platform, shop, _q(total), first_day, day, tuple(keys)))

    ranked: list[tuple[int, date, BankDeposit]] = []
    for credit in credits:
        platform = bank_platform(credit.description)
        if platform is None:
            continue
        amount = _q(credit.amount)
        found: dict[tuple[str, ...], BankDeposit] = {}
        for plat, shop, total, start, end, keys in windows:
            if plat != platform or total != amount:
                continue
            lag = (credit.txn_date - end).days
            if lag < 0 or lag > _MAX_BANK_LAG_DAYS:
                continue
            found[keys] = BankDeposit(
                statement_line_id=credit.statement_line_id,
                platform=platform,
                shop=shop,
                bank_date=credit.txn_date,
                amount=amount,
                period_from=start,
                period_to=end,
                payout_keys=keys,
            )
        if len(found) != 1:
            continue
        deposit = next(iter(found.values()))
        ranked.append(((deposit.bank_date - deposit.period_to).days, deposit.bank_date, deposit))

    ranked.sort(key=lambda item: (item[0], item[1], item[2].statement_line_id))
    used_keys: set[str] = set()
    used_lines: set[str] = set()
    chosen: list[BankDeposit] = []
    for _lag, _bank_date, deposit in ranked:
        if any(key in used_keys for key in deposit.payout_keys):
            continue
        used_keys.update(deposit.payout_keys)
        used_lines.add(deposit.statement_line_id)
        chosen.append(deposit)

    pending_ranked: list[tuple[int, date, BankDeposit]] = []
    for credit in credits:
        if credit.statement_line_id in used_lines:
            continue
        platform = bank_platform(credit.description)
        if platform is None:
            continue
        amount = _q(credit.amount)
        found: dict[str, BankDeposit] = {}
        for payout in payouts:
            if payout.platform != platform:
                continue
            span = _pending_span(payout)
            if span is None or _q(payout.amount) != amount:
                continue
            start, end = span
            lag = (credit.txn_date - end).days
            if lag < 0 or lag > _MAX_BANK_LAG_DAYS:
                continue
            found[payout.payout_key] = BankDeposit(
                statement_line_id=credit.statement_line_id,
                platform=platform,
                shop=payout.shop,
                bank_date=credit.txn_date,
                amount=amount,
                period_from=start,
                period_to=end,
                payout_keys=(payout.payout_key,),
            )
        if len(found) != 1:
            continue
        deposit = next(iter(found.values()))
        pending_ranked.append(
            ((deposit.bank_date - deposit.period_to).days, deposit.bank_date, deposit)
        )

    pending_ranked.sort(key=lambda item: (item[0], item[1], item[2].statement_line_id))
    for _lag, _bank_date, deposit in pending_ranked:
        if deposit.statement_line_id in used_lines:
            continue
        if any(key in used_keys for key in deposit.payout_keys):
            continue
        used_keys.update(deposit.payout_keys)
        used_lines.add(deposit.statement_line_id)
        chosen.append(deposit)
    return chosen


def load_bank_credits() -> list[BankCredit]:
    import psycopg2

    from src.kcw.tar import supabase_db_url

    conn = psycopg2.connect(supabase_db_url(), sslmode="require")
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                select id::text, txn_date, amount, coalesce(description, '')
                from bank.statement_lines
                where direction = 'in'
                  and description ~* 'lazada|shopee|tiktok|8471012131|9825080752|1521670041|6993647915'
                """
            )
            return [
                BankCredit(
                    statement_line_id=row[0],
                    txn_date=row[1],
                    amount=as_decimal(row[2]),
                    description=row[3],
                )
                for row in cur.fetchall()
            ]
    finally:
        conn.close()


def replace_links(
    payouts: list[Payout],
    links: list[BillLink],
    deposits: list[BankDeposit] | None = None,
) -> dict:
    import psycopg2
    from psycopg2.extras import Json, execute_values

    from src.kcw.tar import supabase_db_url

    payout_rows = []
    line_rows = []
    for payout in payouts:
        totals = payout_totals(payout, links)
        payout_rows.append(
            (
                payout.payout_key,
                payout.platform,
                payout.shop,
                payout.payout_at,
                payout.amount,
                "THB",
                payout.reference,
                payout.status,
                payout.source_file,
                payout.note,
                totals["order_count"],
                totals["expense_amount"],
                totals["component_net"],
                totals["matched_order_count"],
            )
        )
        for i, line in enumerate(payout.lines, start=1):
            line_rows.append(
                (
                    payout.payout_key,
                    i,
                    line.kind,
                    line.order_id or None,
                    line.fee_name or None,
                    line.detail or None,
                    line.gross,
                    line.expense,
                    line.net,
                    Json(_fees_json(line.fees)),
                    line.txn_at,
                )
            )
    bill_rows = [
        (
            link.payout_key,
            link.platform,
            link.order_id,
            link.billno,
            link.po,
            link.match_method,
            link.bill_date or None,
            link.aftertax,
            link.acctname,
            link.canceled,
        )
        for link in links
    ]
    deposit_rows = [
        (
            deposit.statement_line_id,
            deposit.platform,
            deposit.shop,
            deposit.bank_date,
            deposit.amount,
            deposit.period_from,
            deposit.period_to,
            len(deposit.payout_keys),
        )
        for deposit in (deposits or [])
    ]
    deposit_payout_rows = [
        (deposit.statement_line_id, payout_key)
        for deposit in (deposits or [])
        for payout_key in deposit.payout_keys
    ]

    conn = psycopg2.connect(supabase_db_url(), sslmode="require")
    try:
        with conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    truncate table
                      curated_kcw.online_payout_lines,
                      curated_kcw.online_order_bills,
                      curated_kcw.online_bank_deposit_payouts,
                      curated_kcw.online_bank_deposits,
                      curated_kcw.online_payouts
                    """
                )
                execute_values(
                    cur,
                    """
                    insert into curated_kcw.online_payouts (
                      payout_key, platform, shop, payout_at, amount, currency,
                      reference, status, source_file, note,
                      order_count, expense_amount, component_net, matched_order_count
                    ) values %s
                    """,
                    payout_rows,
                    page_size=500,
                )
                if line_rows:
                    execute_values(
                        cur,
                        """
                        insert into curated_kcw.online_payout_lines (
                          payout_key, line_no, line_kind, order_id, fee_name, detail,
                          gross_amount, expense_amount, net_amount, fees, txn_at
                        ) values %s
                        """,
                        line_rows,
                        page_size=1000,
                    )
                if bill_rows:
                    execute_values(
                        cur,
                        """
                        insert into curated_kcw.online_order_bills (
                          payout_key, platform, order_id, billno, po, match_method,
                          bill_date, aftertax, acctname, canceled
                        ) values %s
                        """,
                        bill_rows,
                        page_size=1000,
                    )
                if deposit_rows:
                    execute_values(
                        cur,
                        """
                        insert into curated_kcw.online_bank_deposits (
                          statement_line_id, platform, shop, bank_date, amount,
                          period_from, period_to, payout_count
                        ) values %s
                        """,
                        deposit_rows,
                        page_size=500,
                    )
                if deposit_payout_rows:
                    execute_values(
                        cur,
                        """
                        insert into curated_kcw.online_bank_deposit_payouts (
                          statement_line_id, payout_key
                        ) values %s
                        """,
                        deposit_payout_rows,
                        page_size=1000,
                    )
    finally:
        conn.close()
    return {
        "payouts": len(payout_rows),
        "lines": len(line_rows),
        "bills": len(bill_rows),
        "bank_deposits": len(deposit_rows),
    }


FORMAT_FOLDERS = {
    "lazada": "Lazada",
    "shopee": "Shopee",
    "tiktok": "Tiktok",
}


def upload_destination(root: Path, fmt: str, shop: str | None, filename: str) -> Path:
    name = Path(filename).name
    if name.startswith("~$") or not name.lower().endswith(".xlsx"):
        raise ValueError("รองรับเฉพาะไฟล์ .xlsx")
    folder = FORMAT_FOLDERS.get(fmt)
    if folder is None:
        raise ValueError("รูปแบบไม่รองรับ")
    if not shop:
        raise ValueError("ต้องระบุร้าน")
    return root / folder / shop / name


def staging_workbook_path(dest: Path) -> Path:
    """Hidden temp path that still ends in .xlsx.

    openpyxl picks the format from the suffix. A trailing ``.upload`` is rejected
    before the workbook bytes are read.
    """
    return dest.with_name(f".{dest.stem}.upload.xlsx")


def workbook_parse_error(path: Path, fmt: str, shop: str | None) -> str | None:
    from openpyxl import load_workbook

    wb = load_workbook(path, read_only=True, data_only=True)
    try:
        source = path.name
        if fmt == "lazada":
            rows = _sheet_rows(wb, ("Transaction Overview",))
            if not parse_lazada_rows(rows, shop=shop or "", source_file=source):
                return "ไฟล์ไม่ใช่ Lazada Transaction Overview"
        elif fmt == "shopee":
            if not parse_shopee_workbook(wb, shop=shop or "", source_file=source):
                return "ไฟล์ไม่ใช่รายงานรายรับหรือ Transaction Report ของ Shopee"
        elif fmt == "tiktok":
            orders, withdrawals = parse_tiktok_rows(
                _sheet_rows(wb, ("รายละเอียดคำสั่งซื้อ", "Order details")),
                _sheet_rows(wb, ("บันทึกการถอน", "Withdrawals")),
                shop=shop or "",
                source_file=source,
            )
            if not orders and not withdrawals:
                return "ไฟล์ไม่ใช่ TikTok"
        else:
            return "รูปแบบไม่รองรับ"
    finally:
        wb.close()
    return None


def apply_pending_uploads(root: Path | None = None) -> dict:
    """Copy pending kcw-v2 uploads into statement/online, then the link job can see them."""
    import os
    import urllib.request
    from urllib.parse import quote

    import psycopg2

    from src.kcw.tar import supabase_db_url

    root = root or statement_root()
    base = (os.getenv("SUPABASE_URL") or "").rstrip("/")
    key = os.getenv("SUPABASE_SERVICE_ROLE_KEY") or os.getenv("SUPABASE_SERVICE_KEY") or ""
    if not base or not key:
        raise RuntimeError("Missing SUPABASE_URL or service role key")

    conn = psycopg2.connect(supabase_db_url(), sslmode="require")
    applied = 0
    rejected = 0
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                select id::text, format, shop, original_filename, storage_path
                from curated_kcw.online_statement_uploads
                where status = 'pending'
                order by created_at
                """
            )
            pending = cur.fetchall()
        for upload_id, fmt, shop, filename, storage_path in pending:
            url = f"{base}/storage/v1/object/online-statements/{quote(storage_path, safe='/')}"
            request = urllib.request.Request(
                url,
                headers={"Authorization": f"Bearer {key}", "apikey": key},
            )
            with urllib.request.urlopen(request, timeout=120) as response:
                payload = response.read()
            dest = upload_destination(root, fmt, shop, filename)
            dest.parent.mkdir(parents=True, exist_ok=True)
            temporary = staging_workbook_path(dest)
            temporary.write_bytes(payload)
            try:
                error = workbook_parse_error(temporary, fmt, shop)
            except Exception as exc:
                error = str(exc)
            if error:
                temporary.unlink(missing_ok=True)
                with conn:
                    with conn.cursor() as cur:
                        cur.execute(
                            """
                            update curated_kcw.online_statement_uploads
                            set status = 'rejected', error_message = %s, applied_at = now()
                            where id = %s::uuid
                            """,
                            (error[:500], upload_id),
                        )
                rejected += 1
                continue
            temporary.replace(dest)
            with conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        update curated_kcw.online_statement_uploads
                        set status = 'applied', error_message = null, applied_at = now()
                        where id = %s::uuid
                        """,
                        (upload_id,),
                    )
            applied += 1
    finally:
        conn.close()
    return {"uploads_applied": applied, "uploads_rejected": rejected}


def run_link(*, upload: bool = True, root: Path | None = None) -> dict:
    payouts = collect_payouts(root)
    simas = simas_csv_path()
    po_index = load_tad_po_index(simas) if simas.is_file() else {}
    credits = load_bank_credits() if upload else []
    if upload:
        # Pickup fee changes the payout amount, and the payout key includes it.
        reconcile_shopee_pickup_fees(payouts, credits)
    links = link_bills(payouts, po_index) if po_index else []
    deposits = match_bank_deposits(payouts, credits) if upload else []
    summary = {
        "payouts": len(payouts),
        "transferred": sum(1 for p in payouts if p.status == "transferred"),
        "pending": sum(1 for p in payouts if p.status == "pending"),
        "orders": sum(1 for p in payouts for line in p.lines if line.order_id),
        "bills": len(links),
        "bank_deposits": len(deposits),
        "simas_po_keys": len(po_index),
        "uploaded": False,
    }
    if upload:
        summary.update(replace_links(payouts, links, deposits))
        summary["uploaded"] = True
    return summary
