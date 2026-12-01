"""Multi-session feature alignment and positive semidefinite kernel estimation."""

from .arrangement import ArrangementDistances, arrangement_distances
from .completion import complete_kernel, merge_observations
from .datasets import SyntheticViews, make_synthetic_views
from .kernels import nystrom_features, pairwise_kernel
from .model import GCCA
from .session import fit_session_embeddings

__all__ = [
    "ArrangementDistances",
    "GCCA",
    "SyntheticViews",
    "arrangement_distances",
    "complete_kernel",
    "fit_session_embeddings",
    "make_synthetic_views",
    "merge_observations",
    "nystrom_features",
    "pairwise_kernel",
]
