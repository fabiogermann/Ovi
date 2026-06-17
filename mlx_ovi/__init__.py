"""mlx_ovi — native Apple MLX port of character-ai/Ovi (text/image → video+audio).

Package marker for the MLX re-implementation of the Ovi twin-tower fusion DiT
pipeline. The PyTorch repo at `/workspace/Ovi/ovi/` is the authoritative spec
and weight source; this package re-implements every module in `mlx.core` /
`mlx.nn`.

This is card p0-1 (SCAFFOLD ONLY). No symbols are exported yet — modules are
imported directly by their submodule path until implementations land.

Reference brief: mlx_port_docs/Ovi_MLX_port_plan.md
"""

# TODO(brief §11): expose public API (WanModel, FusionModel, OviMLXEngine, ...)
# once the corresponding modules are implemented. Intentionally empty for now.

__all__: list[str] = []
__version__ = "0.0.0.dev0"
