"""Core Atlas platform infrastructure.

The core package is deliberately boring: typed contracts, registries,
configuration, artifacts, and experiment tracking. Research capability should
plug into these seams instead of hard-coding cross-module assumptions.
"""

from atlas.core.artifacts import ArtifactMetadata, FileArtifactStore
from atlas.core.config import AtlasConfig, config_hash, load_config
from atlas.core.experiments import FileExperimentTracker, RunInfo, RunStatus
from atlas.core.registry import ComponentInfo, Registry

__all__ = [
    "ArtifactMetadata",
    "AtlasConfig",
    "ComponentInfo",
    "FileArtifactStore",
    "FileExperimentTracker",
    "Registry",
    "RunInfo",
    "RunStatus",
    "config_hash",
    "load_config",
]
