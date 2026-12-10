"""Machine learning strategies, regime detection, and MLflow registry integration."""

from engine.ml.hmm_regime import (
    GaussianHMMModel,
    HMMRegimePyfuncModel,
    build_regime_observations,
    compute_regime_weight_series,
    fit_gaussian_hmm,
    learn_regime_strategy_weights,
    persist_filtered_regimes,
    select_gaussian_hmm_by_bic,
    train_and_register_hmm_regime,
)
from engine.ml.lgbm_ranker import (
    LGBMRankerPyfuncModel,
    LGBMRankerStrategy,
    compute_daily_ic_metrics,
    compute_decile_spread,
    rank_normalise_features_daily,
    run_purged_walk_forward_cv,
)
from engine.ml.registry import (
    FeatureSetVersionMismatchError,
    LoadedModel,
    LoggedModelInfo,
    ModelRegistryLoader,
    ReloadResult,
    log_model_with_metadata,
)
from engine.ml.seq_triple_barrier import (
    SEQ_FEATURE_COLUMNS,
    OnnxSequencePredictor,
    SeqTripleBarrierStrategy,
    SequenceTripleBarrierPyfuncModel,
    build_causal_sequences,
    build_symbol_vocab,
    fit_sequence_scaler,
)

__all__ = [
    "SEQ_FEATURE_COLUMNS",
    "FeatureSetVersionMismatchError",
    "GaussianHMMModel",
    "HMMRegimePyfuncModel",
    "LGBMRankerPyfuncModel",
    "LGBMRankerStrategy",
    "LoadedModel",
    "LoggedModelInfo",
    "ModelRegistryLoader",
    "OnnxSequencePredictor",
    "ReloadResult",
    "SeqTripleBarrierStrategy",
    "SequenceTripleBarrierPyfuncModel",
    "build_causal_sequences",
    "build_regime_observations",
    "build_symbol_vocab",
    "compute_daily_ic_metrics",
    "compute_decile_spread",
    "compute_regime_weight_series",
    "fit_gaussian_hmm",
    "fit_sequence_scaler",
    "learn_regime_strategy_weights",
    "log_model_with_metadata",
    "persist_filtered_regimes",
    "rank_normalise_features_daily",
    "run_purged_walk_forward_cv",
    "select_gaussian_hmm_by_bic",
    "train_and_register_hmm_regime",
]
