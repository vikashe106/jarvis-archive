"""Reusable statistical utilities.

Gathered into one tested package rather than reimplemented per experiment,
because a subtly wrong bootstrap in three notebooks is three chances to believe
something false. Every function here is unit-tested against synthetic data with
a known answer, and methods drawn from papers carry their citation.

The organising principle: financial data is dependent, so nothing here assumes
IID observations without saying so.
"""

from jarvis.statistics.bootstrap import (
    BootstrapResult,
    bootstrap_statistic,
    max_drawdown_statistic,
    mean_statistic,
    optimal_block_length,
    profit_factor_statistic,
    sharpe_statistic,
    win_rate_statistic,
)
from jarvis.statistics.calibration import (
    CalibrationReport,
    IsotonicCalibrator,
    PlattCalibrator,
    brier_score,
    choose_calibrator,
    sharpness,
)
from jarvis.statistics.calibration import (
    assess as assess_calibration,
)
from jarvis.statistics.multiple_testing import (
    CorrectionResult,
    SnoopingResult,
    benjamini_hochberg,
    bonferroni,
    correct,
    holm,
    reality_check,
    recommend_method,
    superior_predictive_ability,
)
from jarvis.statistics.permutation import (
    PlaceboResult,
    concentration_warning,
    contribution_concentration,
    shuffle_selection_test,
    shuffle_timing_test,
    sign_flip_test,
)
from jarvis.statistics.significance import (
    SignificanceResult,
    economic_significance,
    effective_sample_size,
    mean_significance,
    newey_west_variance,
    overlapping_effective_size,
)

__all__ = [
    "BootstrapResult",
    "CalibrationReport",
    "CorrectionResult",
    "IsotonicCalibrator",
    "PlaceboResult",
    "PlattCalibrator",
    "SignificanceResult",
    "SnoopingResult",
    "assess_calibration",
    "benjamini_hochberg",
    "bonferroni",
    "bootstrap_statistic",
    "brier_score",
    "choose_calibrator",
    "concentration_warning",
    "contribution_concentration",
    "correct",
    "economic_significance",
    "effective_sample_size",
    "holm",
    "max_drawdown_statistic",
    "mean_significance",
    "mean_statistic",
    "newey_west_variance",
    "optimal_block_length",
    "overlapping_effective_size",
    "profit_factor_statistic",
    "reality_check",
    "recommend_method",
    "sharpe_statistic",
    "sharpness",
    "shuffle_selection_test",
    "shuffle_timing_test",
    "sign_flip_test",
    "superior_predictive_ability",
    "win_rate_statistic",
]
