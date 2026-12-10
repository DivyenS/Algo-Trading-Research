"""Standalone point-in-time-safe financial feature library."""

from features.cv import PurgedKFold, sample_uniqueness_weights
from features.feature_set import (
    SUPPORTED_FEATURE_SET_VERSIONS,
    build_feature_set,
    feature_frame_hash,
)
from features.indicators import (
    adx,
    atr,
    bollinger_bands,
    dist_from_52w_high,
    donchian,
    ema,
    ichimoku,
    log_returns,
    macd,
    momentum_12_1,
    realised_volatility,
    relative_return_to_sector_etf,
    returns,
    rolling_beta_to_benchmark,
    rsi,
    session_vwap,
    sma,
    true_range,
    validate_bars_index,
    volume_zscore,
)
from features.labels import (
    ewm_vol,
    forward_vol_adjusted_return_rank,
    purged_walk_forward_splits,
    triple_barrier,
)
from features.lookahead import assert_no_lookahead
from features.transforms import (
    cs_rank,
    cs_sector_neutralise,
    cs_winsorise,
    cs_zscore,
)

__version__ = "0.1.0"

__all__ = [
    "SUPPORTED_FEATURE_SET_VERSIONS",
    "PurgedKFold",
    "__version__",
    "adx",
    "assert_no_lookahead",
    "atr",
    "bollinger_bands",
    "build_feature_set",
    "cs_rank",
    "cs_sector_neutralise",
    "cs_winsorise",
    "cs_zscore",
    "dist_from_52w_high",
    "donchian",
    "ema",
    "ewm_vol",
    "feature_frame_hash",
    "forward_vol_adjusted_return_rank",
    "ichimoku",
    "log_returns",
    "macd",
    "momentum_12_1",
    "purged_walk_forward_splits",
    "realised_volatility",
    "relative_return_to_sector_etf",
    "returns",
    "rolling_beta_to_benchmark",
    "rsi",
    "sample_uniqueness_weights",
    "session_vwap",
    "sma",
    "triple_barrier",
    "true_range",
    "validate_bars_index",
    "volume_zscore",
]
