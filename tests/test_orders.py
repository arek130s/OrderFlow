from datetime import datetime, timedelta
import pytest

from orders import (
    build_order_report,
    calculate_order_total,
    cancel_order,
    change_order_status,
    find_order_by_id,
    get_next_order_id,
    load_orders,
)


def _make_sample_order(
    order_id="ORD-0100",
    status="NEW",
    created_at="2026-12-27T12:00:00",
    payment_method="CARD",
):
    """Tworzy pomocniczy słownik zamówienia na potrzeby testów."""
    return {
        "id": order_id,
        "customer_id": "CUS-001",
        "created_at": created_at,
        "status": status,
        "payment_method": payment_method,
        "delivery_method": "COURIER",
        "items": [{"product_id": "PRD-001", "quantity": 2, "unit_price": 50.00}],
        "total": 100.00,
    }


def test_finds_existing_order():
    orders = load_orders()

    order = find_order_by_id(orders, "ORD-0001")

    assert order is not None
    assert order["customer_id"] == "CUS-001"


def test_returns_none_for_unknown_order():
    orders = load_orders()

    order = find_order_by_id(orders, "ORD-9999")

    assert order is None


def test_calculates_total_from_items():
    items = [
        {"product_id": "PRD-001", "quantity": 2, "unit_price": 10.50},
        {"product_id": "PRD-002", "quantity": 1, "unit_price": 5.25},
    ]

    assert calculate_order_total(items) == 26.25


def test_generates_next_order_id():
    orders = [{"id": "ORD-0003"}, {"id": "ORD-0011"}]

    assert get_next_order_id(orders) == "ORD-0012"


def test_cancel_new_order_succeeds_regardless_of_elapsed_time():
    """AC3: Zamówienie NEW można anulować nawet po wielu godzinach."""
    created = datetime(2026, 12, 27, 10, 0, 0)
    now = created + timedelta(hours=5)
    order = _make_sample_order(status="NEW", created_at=created.isoformat())

    result = cancel_order(order, current_time=now)

    assert order["status"] == "CANCELLED"
    assert result["status"] == "CANCELLED"


def test_cancel_processing_order_at_exact_15_minute_boundary():
    """AC4: Zamówienie PROCESSING można anulować dokładnie po 15 minutach."""
    created = datetime(2026, 12, 27, 10, 0, 0)
    now = created + timedelta(minutes=15)
    order = _make_sample_order(status="PROCESSING", created_at=created.isoformat())

    result = cancel_order(order, current_time=now)

    assert order["status"] == "CANCELLED"
    assert result["order_id"] == "ORD-0100"


def test_cancel_processing_order_fails_after_15_minutes_and_1_second():
    """AC4: Zamówienie PROCESSING po 15 min i 1 s zostaje odrzucone bez zmiany statusu."""
    created = datetime(2026, 12, 27, 10, 0, 0)
    now = created + timedelta(minutes=15, seconds=1)
    order = _make_sample_order(status="PROCESSING", created_at=created.isoformat())

    with pytest.raises(ValueError, match="Przekroczono dozwolony czas"):
        cancel_order(order, current_time=now)

    assert order["status"] == "PROCESSING"


def test_cancel_paid_order_at_exact_30_minute_boundary():
    """AC5: Zamówienie PAID można anulować dokładnie po 30 minutach."""
    created = datetime(2026, 12, 27, 10, 0, 0)
    now = created + timedelta(minutes=30)
    order = _make_sample_order(status="PAID", created_at=created.isoformat())

    result = cancel_order(order, current_time=now)

    assert order["status"] == "CANCELLED"
    assert result["status"] == "CANCELLED"


def test_cancel_paid_order_fails_after_30_minutes_and_1_second():
    """AC5: Zamówienie PAID po 30 min i 1 s zostaje odrzucone bez zmiany statusu."""
    created = datetime(2026, 12, 27, 10, 0, 0)
    now = created + timedelta(minutes=30, seconds=1)
    order = _make_sample_order(status="PAID", created_at=created.isoformat())

    with pytest.raises(ValueError, match="Przekroczono dozwolony czas"):
        cancel_order(order, current_time=now)

    assert order["status"] == "PAID"


@pytest.mark.parametrize("forbidden_status", ["SHIPPED", "DELIVERED", "CANCELLED"])
def test_cancel_forbidden_statuses_raises_value_error(forbidden_status):
    """AC6: Statusy SHIPPED, DELIVERED oraz ponowne CANCELLED są zabronione."""
    order = _make_sample_order(status=forbidden_status)

    with pytest.raises(ValueError):
        cancel_order(order, current_time=datetime(2026, 12, 27, 12, 5, 0))

    assert order["status"] == forbidden_status


@pytest.mark.parametrize(
    ("payment_method", "expected_refund"),
    [
        ("CARD", True),
        ("TRANSFER", True),
        ("CASH_ON_DELIVERY", False),
    ],
)
def test_cancel_order_returns_correct_refund_flag(payment_method, expected_refund):
    """AC8: Informacja o konieczności ręcznego zwrotu środków dla CARD i TRANSFER."""
    order = _make_sample_order(status="NEW", payment_method=payment_method)

    result = cancel_order(order, current_time=datetime(2026, 12, 27, 12, 5, 0))

    assert result["requires_manual_refund"] is expected_refund


def test_cancel_order_uses_time_utils_when_current_time_not_provided(monkeypatch):
    """Weryfikacja integracji z time_utils.get_current_datetime."""
    created = datetime(2026, 12, 27, 10, 0, 0)
    monkeypatch.setattr("orders.get_current_datetime", lambda: created + timedelta(minutes=10))
    order = _make_sample_order(status="PROCESSING", created_at=created.isoformat())

    cancel_order(order)

    assert order["status"] == "CANCELLED"


def test_cancel_order_preserves_historical_data_soft_delete():
    """AC9 (Regresja): Anulowanie zmienia wyłącznie status, zachowując resztę danych."""
    order = _make_sample_order(status="NEW", payment_method="TRANSFER")
    original_snapshot = {k: v for k, v in order.items() if k != "status"}

    cancel_order(order, current_time=datetime(2026, 12, 27, 12, 5, 0))

    assert order["status"] == "CANCELLED"
    for key, value in original_snapshot.items():
        assert order[key] == value


def test_standard_status_change_cannot_set_cancelled():
    """AC1 (Regresja): Standardowa zmiana statusu blokuje wybór CANCELLED."""
    order = _make_sample_order(status="NEW")

    with pytest.raises(ValueError):
        change_order_status(order, "CANCELLED")

    assert order["status"] == "NEW"


def test_report_includes_cancelled_orders():
    """AC9 (Regresja): Raport operacyjny poprawnie zlicza anulowane zamówienia."""
    order_1 = _make_sample_order(order_id="ORD-0001", status="NEW")
    order_2 = _make_sample_order(order_id="ORD-0002", status="PAID")
    cancel_order(order_1, current_time=datetime(2026, 12, 27, 12, 5, 0))

    report = build_order_report([order_1, order_2])

    assert report["order_count"] == 2
    assert report["status_counts"]["CANCELLED"] == 1
    assert report["status_values"]["CANCELLED"] == 100.00
