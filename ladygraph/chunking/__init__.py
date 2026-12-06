"""Cutting a long, loosely structured text into passages that know their section path (see `ChunkingConfig` for the settings)."""
from ladygraph.chunking.config import ChunkingConfig, load_chunking_config
from ladygraph.chunking.flattener import ChunkOut, chunk_document
from ladygraph.chunking.quality import balanced, failed, z_dips

__all__ = ["ChunkOut", "ChunkingConfig", "balanced", "chunk_document", "failed", "load_chunking_config", "z_dips"]
