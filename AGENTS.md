# AI Research Learning

- Preserve the learning sequence: foundations first, then Spark Research Course exercises and clearly labeled reference answers. Keep learner attempts outside tracked files.
- Use synthetic inputs. Do not commit personal notes, experiment logs, credentials, host identifiers, model weights, or private repository history.
- Do not execute notebook cells, training, GPU labs, deployment, API calls, or model downloads as part of routine checks.
- Preserve `MATERIALS.tsv` and `SOURCES.md`. Update the manifest with authorized changes only; retain original source notices and attribution. Do not fetch or republish third-party material without permission.
- Before a commit, run `python3 .github/check_source.py` from the root. It only parses scoped source syntax and notebook JSON, validates declared materials metadata, and checks selected credential signatures. It does not validate PDF bytes, run research code, or provide exhaustive scanning. See `.github/SOURCE-INTEGRITY.md`.
