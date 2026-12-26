"""Metrology: core-shell derivations and distribution summaries."""

from corpus.metrology.aggregate import QUANTITIES, aggregate_statistics, describe, quantity_values
from corpus.metrology.core_shell import (
    RATIO_MAX,
    RATIO_MIN,
    core_outer_ratio,
    is_ratio_outlier,
    object_row,
    shell_thickness,
)
from corpus.metrology.counting import COUNTING_RULES, assign_count_roles, count_objects, select_objects
from corpus.metrology.statistics import (
    MIN_N_FOR_NORMALITY,
    build_normality_report,
    normality_stats,
    summarize_class_measurements,
    summarize_decorated,
    summarize_objects,
)

__all__ = [
    "COUNTING_RULES",
    "QUANTITIES",
    "aggregate_statistics",
    "assign_count_roles",
    "count_objects",
    "describe",
    "quantity_values",
    "select_objects",
    "RATIO_MAX",
    "RATIO_MIN",
    "core_outer_ratio",
    "is_ratio_outlier",
    "object_row",
    "shell_thickness",
    "MIN_N_FOR_NORMALITY",
    "build_normality_report",
    "normality_stats",
    "summarize_class_measurements",
    "summarize_decorated",
    "summarize_objects",
]
