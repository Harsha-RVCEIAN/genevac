"""Statistical aggregation utilities for multi-sample and multi-run metrics."""

from __future__ import annotations

from dataclasses import dataclass
import math
import statistics
from typing import Dict, List, Optional, Sequence


@dataclass(frozen=True)
class MetricSummary:
    """Summary statistics for a numeric metric series with explicit exclusion provenance.

    Standard deviation uses the sample convention (``ddof = 1``, via ``statistics.stdev``).
    When ``sample_count < 2``, ``std_dev`` is ``float('nan')`` (never coerced to ``0.0``).
    When ``sample_count == 0``, all summary statistics are ``float('nan')`` and ``is_valid`` is ``False``.
    """
    metric_name: str
    unit: str
    sample_count: int
    mean: float
    median: float
    std_dev: float
    min_val: float
    max_val: float
    total_count: int = 0
    excluded_count: int = 0
    non_finite_count: int = 0
    missing_count: int = 0
    std_dev_convention: str = "sample_ddof_1"
    is_valid: bool = True

    def to_dict(self) -> Dict[str, object]:
        """Serialize summary to a strict JSON-compatible dict (non-finite floats -> None)."""
        def _finite_or_none(val: float) -> Optional[float]:
            return val if math.isfinite(val) else None

        return {
            "metric_name": self.metric_name,
            "unit": self.unit,
            "sample_count": self.sample_count,
            "mean": _finite_or_none(self.mean),
            "median": _finite_or_none(self.median),
            "std_dev": _finite_or_none(self.std_dev),
            "min_val": _finite_or_none(self.min_val),
            "max_val": _finite_or_none(self.max_val),
            "total_count": self.total_count,
            "excluded_count": self.excluded_count,
            "non_finite_count": self.non_finite_count,
            "missing_count": self.missing_count,
            "std_dev_convention": self.std_dev_convention,
            "is_valid": self.is_valid,
        }


def aggregate_metric_series(
    values: Sequence[Optional[float]],
    metric_name: str = "metric",
    unit: str = "",
) -> MetricSummary:
    """Compute summary statistics for a numeric series without silent exclusions.

    Args:
        values: Sequence of numeric values (``None`` and non-finite floats are
            excluded and explicitly counted in ``missing_count``, ``non_finite_count``,
            and ``excluded_count``).
        metric_name: Name of the metric.
        unit: Physical unit.

    Returns:
        MetricSummary containing sample/exclusion counts, mean, median, sample std_dev
        (``ddof=1``, ``nan`` if ``sample_count < 2``), min, max, and validity flag.
    """
    valid: List[float] = []
    missing_count = 0
    non_finite_count = 0

    for v in values:
        if v is None:
            missing_count += 1
            continue
        if isinstance(v, bool):
            raise ValueError(f"Boolean value {v!r} is not a valid numeric metric value.")
        fv = float(v)
        if not math.isfinite(fv):
            non_finite_count += 1
            continue
        valid.append(fv)

    total_count = len(values)
    excluded_count = missing_count + non_finite_count

    if not valid:
        return MetricSummary(
            metric_name=metric_name,
            unit=unit,
            sample_count=0,
            mean=float("nan"),
            median=float("nan"),
            std_dev=float("nan"),
            min_val=float("nan"),
            max_val=float("nan"),
            total_count=total_count,
            excluded_count=excluded_count,
            non_finite_count=non_finite_count,
            missing_count=missing_count,
            std_dev_convention="sample_ddof_1",
            is_valid=False,
        )

    mean_val = statistics.fmean(valid)
    median_val = statistics.median(valid)
    std_val = statistics.stdev(valid) if len(valid) > 1 else float("nan")

    return MetricSummary(
        metric_name=metric_name,
        unit=unit,
        sample_count=len(valid),
        mean=mean_val,
        median=median_val,
        std_dev=std_val,
        min_val=min(valid),
        max_val=max(valid),
        total_count=total_count,
        excluded_count=excluded_count,
        non_finite_count=non_finite_count,
        missing_count=missing_count,
        std_dev_convention="sample_ddof_1",
        is_valid=True,
    )

