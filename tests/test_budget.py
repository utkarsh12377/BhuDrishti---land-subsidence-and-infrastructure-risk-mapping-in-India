import pytest

from bhudrishti.data.budget import (
    MONTHLY_CREDITS,
    credits_per_job,
    estimate_product_mb,
    plan_budget,
)


@pytest.mark.parametrize(
    ("job", "looks", "bursts", "credits"),
    [
        ("INSAR_GAMMA", "20x4", 1, 10),
        ("INSAR_GAMMA", "10x2", 1, 15),
        ("INSAR_ISCE_BURST", "20x4", 1, 1),
        ("INSAR_ISCE_MULTI_BURST", "20x4", 2, 1),
        ("INSAR_ISCE_MULTI_BURST", "20x4", 4, 1),
        ("INSAR_ISCE_MULTI_BURST", "20x4", 5, 5),
        ("INSAR_ISCE_MULTI_BURST", "20x4", 15, 10),
        ("INSAR_ISCE_MULTI_BURST", "10x2", 4, 5),
        ("INSAR_ISCE_MULTI_BURST", "5x1", 11, 90),
    ],
)
def test_credit_table(job, looks, bursts, credits):
    assert credits_per_job(job, looks, bursts) == credits


def test_invalid_requests():
    with pytest.raises(ValueError):
        credits_per_job("INSAR_GAMMA", "5x1")
    with pytest.raises(ValueError):
        credits_per_job("INSAR_ISCE_MULTI_BURST", "20x4", 16)
    with pytest.raises(ValueError):
        credits_per_job("INSAR_ISCE_BURST", "20x4", 2)
    with pytest.raises(ValueError):
        credits_per_job("RTC_GAMMA")


def test_plan_reports_months_and_labels_estimate():
    b = plan_budget(n_jobs=9000, n_bursts=2)
    assert b.total_credits == 9000
    assert b.months_of_allowance == 2
    assert "ESTIMATE" in b.report()
    measured = plan_budget(n_jobs=10, n_bursts=2, measured_product_mb=42.0)
    assert measured.total_gb == pytest.approx(0.42)
    assert "measured" in measured.report()


def test_burst_products_are_much_smaller_than_frames():
    assert estimate_product_mb("INSAR_ISCE_MULTI_BURST", n_bursts=2) < 0.2 * estimate_product_mb(
        "INSAR_GAMMA"
    )
    assert estimate_product_mb("INSAR_GAMMA", "10x2") == pytest.approx(
        4 * estimate_product_mb("INSAR_GAMMA", "20x4")
    )


def test_allowance_constant():
    assert MONTHLY_CREDITS == 8000
