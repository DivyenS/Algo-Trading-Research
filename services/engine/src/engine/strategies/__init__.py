"""Strategy interface, global registry, and built-in rule-based strategies."""

from engine.strategies.base import (
    REQUIRED_SIGNAL_COLUMNS,
    STRATEGIES,
    BuyAndHoldStrategy,
    Strategy,
    get_strategy,
    list_strategies,
    register_strategy,
    validate_signals_frame,
)
from engine.strategies.bb_rsi2_meanrev import BbRsi2MeanRevStrategy
from engine.strategies.donchian_turtle import DonchianTurtleStrategy
from engine.strategies.lazy_prices import (
    LazyPricesStrategy,
    compute_lazy_prices_similarities,
    load_10k_sections_from_db,
    tfidf_pair_cosine,
)
from engine.strategies.llm_pead import (
    LlmPeadStrategy,
    compute_pead_event_study,
    load_pead_events_from_db,
    plot_pead_event_study,
    score_earnings_extraction,
)
from engine.strategies.pairs_kalman import (
    PairsKalmanDiagnostics,
    PairsKalmanStrategy,
    check_pair_cointegration,
    estimate_ou_half_life,
    run_kalman_hedge_filter,
)
from engine.strategies.trend_ma_adx import TrendMaAdxStrategy
from engine.strategies.xs_momentum import XsMomentumStrategy

__all__ = [
    "REQUIRED_SIGNAL_COLUMNS",
    "STRATEGIES",
    "BbRsi2MeanRevStrategy",
    "BuyAndHoldStrategy",
    "DonchianTurtleStrategy",
    "LazyPricesStrategy",
    "LlmPeadStrategy",
    "PairsKalmanDiagnostics",
    "PairsKalmanStrategy",
    "Strategy",
    "TrendMaAdxStrategy",
    "XsMomentumStrategy",
    "check_pair_cointegration",
    "compute_lazy_prices_similarities",
    "compute_pead_event_study",
    "estimate_ou_half_life",
    "get_strategy",
    "list_strategies",
    "load_10k_sections_from_db",
    "load_pead_events_from_db",
    "plot_pead_event_study",
    "register_strategy",
    "run_kalman_hedge_filter",
    "score_earnings_extraction",
    "tfidf_pair_cosine",
    "validate_signals_frame",
]
