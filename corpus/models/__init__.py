"""Official model registry, explicit download and local cache.

The software is MIT. The weights are separate works with their own licence, so they
are never bundled and never fetched without an explicit request.
"""

from corpus.models.registry import (
    ModelInfo,
    ResolvedModel,
    cache_dir,
    download_model,
    get_model_info,
    list_models,
    resolve_model,
)

__all__ = [
    "ModelInfo",
    "ResolvedModel",
    "cache_dir",
    "download_model",
    "get_model_info",
    "list_models",
    "resolve_model",
]
