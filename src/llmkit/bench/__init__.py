"""The bench command's stages.

planning -- prompt sources and the estimator row (the pre-flight face)
pricing  -- the shared bench pricing memo (one home for _pricing_of)
reports  -- the typed record core, aggregation, and the report faces
runs     -- the drive: warmup, round-robin, the ring pool, run_bench

The import face stays ``llmkit.cli_bench`` (the full seal lives
there); the stage modules are the homes, not public faces.
"""
