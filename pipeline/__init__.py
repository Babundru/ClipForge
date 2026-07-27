"""ClipForge processing pipeline.

Stage order: download -> transcribe -> score -> reframe -> captions -> export.
Each stage is independently importable and caches its work under ``cache/`` so
re-runs skip completed stages.
"""
