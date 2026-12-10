"""Meta-labelling package: events, pooled LightGBM meta-model, bet sizing, and live scoring."""

from engine.meta.events import (
    DEFAULT_PRIMARY_STRATEGIES,
    META_INDICATOR_COLUMNS,
    build_market_context_frame,
    build_meta_feature_matrix,
    collect_primary_events,
    extract_entry_events_from_weights,
)
from engine.meta.model import (
    MetaCVResult,
    MetaLabellerPyfuncModel,
    apply_meta_filter_and_sizing,
    persist_events_and_meta_scores,
    run_purged_meta_cv,
    train_and_register_meta_labeller,
)
from engine.meta.service import score_signals_in_db
from engine.meta.sizing import (
    average_active_bet_sizes,
    discretise_bet_size,
    meta_bet_size,
    meta_bet_sizes_array,
)

__all__ = [
    "DEFAULT_PRIMARY_STRATEGIES",
    "META_INDICATOR_COLUMNS",
    "MetaCVResult",
    "MetaLabellerPyfuncModel",
    "apply_meta_filter_and_sizing",
    "average_active_bet_sizes",
    "build_market_context_frame",
    "build_meta_feature_matrix",
    "collect_primary_events",
    "discretise_bet_size",
    "extract_entry_events_from_weights",
    "meta_bet_size",
    "meta_bet_sizes_array",
    "persist_events_and_meta_scores",
    "run_purged_meta_cv",
    "score_signals_in_db",
    "train_and_register_meta_labeller",
]
