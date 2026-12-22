"""Budget threshold regressions for decimal costs stored in PostgreSQL."""

import pytest

from weft.config import CostEnforcementConfig, CostThreshold
from weft.cost_enforcement import enforce_cost_thresholds
from weft.cost_tracking import CostEntryCreate, check_budget, record_cost
from weft.db.connection import acquire


@pytest.mark.parametrize("threshold", [75, 90, 100])
@pytest.mark.parametrize("offset", [-0.000001, 0, 0.000001])
async def test_decimal_spend_at_threshold(pool, threshold, offset):
    # $0.001 x 75 is exactly 75% of $0.10 in decimal arithmetic.
    for _ in range(threshold - 1):
        await record_cost(pool, CostEntryCreate(estimated_cost_usd=0.001))
    await record_cost(pool, CostEntryCreate(estimated_cost_usd=0.001 + offset))

    status = await check_budget(pool, 0.10)
    assert status.pct_used == pytest.approx(threshold + offset * 1000, abs=1e-9, rel=0)
    assert status.crosses_threshold(threshold) == (offset >= 0)
    if threshold == 100:
        assert status.within_budget == (offset <= 0)


async def test_budget_ignores_session_float_format(pool):
    await record_cost(pool, CostEntryCreate(estimated_cost_usd=12.345678))
    async with acquire(pool) as conn, conn.transaction():
        await conn.execute("SET LOCAL extra_float_digits = 0")
        status = await check_budget(pool, 12.34569)
        assert status.within_budget
        assert await conn.fetchval("SHOW extra_float_digits") == "0"


async def test_band_comparison_does_not_use_display_float(pool):
    for cost in (0.09999999, 0.000000009999999, 0.0000000000000009999):
        await record_cost(pool, CostEntryCreate(estimated_cost_usd=cost))
    status = await check_budget(pool, 0.1)
    assert status.pct_used == 100.0
    assert status.within_budget
    assert not status.crosses_threshold(100.0)
    config = CostEnforcementConfig(
        enabled=True, daily_limit_usd=0.1,
        thresholds=[CostThreshold(pct_used=100.0)],
    )
    report = await enforce_cost_thresholds(pool, config=config)
    assert report.threshold_band_active is None

    await record_cost(pool, CostEntryCreate(estimated_cost_usd=0.000000001))
    report = await enforce_cost_thresholds(pool, config=config)
    assert report.threshold_band_active == 100.0
