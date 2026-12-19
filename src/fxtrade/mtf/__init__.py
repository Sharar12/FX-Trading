"""Multi-timeframe research pipeline (Phases 1-2 foundation).

Modules
-------
config    load experiment configs merged over configs/mtf_default.yaml
store     GPU causal feature stores per timeframe with as-of indexing
dataset   synchronized multi-timeframe dataset, train-only normalisation, splits
"""

from .config import load_mtf_config
from .dataset import MTFDataset, MultiPairMTFDataset, prepare_dataset, prepare_mtf_dataset
from .store import MultiTimeframeStore, TimeframeStore, build_timeframe_store

__all__ = [
    "load_mtf_config",
    "MTFDataset",
    "MultiPairMTFDataset",
    "prepare_dataset",
    "prepare_mtf_dataset",
    "MultiTimeframeStore",
    "TimeframeStore",
    "build_timeframe_store",
]
