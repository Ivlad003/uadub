"""The local web editor (`uadub --web`): a window onto a work folder's review files.

Design: docs/superpowers/specs/2026-12-23-web-editor-design.md. The server process loads no TTS,
ASR or LLM model; edits go into review.md and stress.txt, which the pipeline already reads.
"""
