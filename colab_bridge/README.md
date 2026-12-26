# Colab Demucs transfer for AIManiaMapper4k V6

See [checkpoint and restore instructions](CHECKPOINT_2026-12-26.md). The current
workflow uses the exact code-only source bundle plus versioned PCM wrappers,
checksums, a bounded three-stage pipeline and separate cloud cache. The older
single-file worker remains available only as a historical/synthetic pilot tool.
Do not start production using the old notebook queue cell. Use the resume
notebook with explicit paths and a reviewed current runtime.

Never commit private spool data, model weights, raw audio, charts, OAuth tokens,
Drive IDs, or generated caches. The public source-bundle ZIP is code-only and
preserves the approved producer bytes.