# Pipeline, architecture and maintenance guide

## Scope and architecture

AI Research Learning Lab. Foundations precede the Spark Research Course. `foundations/` and `spark-research-course/` are the first-party learning path; examples and clearly labeled reference answers remain separate from learner attempts. [SOURCES.md](SOURCES.md) and `MATERIALS.tsv` record external material provenance and declared inventory. `reading/` and `third-party/` are not treated as first-party executable code.

This page records the committed workflow, source checks and branch policy, not a guarantee that all teaching materials, dependencies, hardware or external services have been tested. Read [README.md](README.md) and [AGENTS.md](AGENTS.md) before changes. Configuration reviewed 2027-01-01 at [7871519389c7](https://github.com/tbols2721/ai-research-learning-lab/tree/7871519389c70eb06a9e55b54385bc579832b611).

## CI workflow and scope

[Offline source integrity](.github/workflows/source-integrity.yml) triggers on pull requests, pushes to main, and manual dispatch. One job `static` on Ubuntu 24.04, timeout 10 minutes, checks out the reviewed snapshot through a SHA-pinned Actions checkout with `persist-credentials: false`, then runs `python3 .github/check_source.py`. Workflow permissions are `contents: read`. There is no build, test-execution, release, signing, deployment or publication job. Manual dispatch only repeats the static checker.

[Source integrity scope](.github/SOURCE-INTEGRITY.md): `AGENTS.md`, `.github/`, `foundations/`, `spark-research-course/`, `README.md`, `SOURCES.md`, `MATERIALS.tsv`, `PIPELINE.md`. `reading/`, `third-party/`, binary papers and unrelated materials are excluded from the checker, though the current hosted checkout is not sparse.

## Local checks and dependencies

Use Python 3.11+ (standard library including tomllib), Git and Bash in an isolated source checkout. The check is a safe static entry point, without model/runtime imports or training.

```sh
python3 .github/check_source.py
git diff --check
```

Use the static checker at the root. README gives the separate learning path `cd spark-research-course`, `python3 study.py 1` and `python3 check.py 1 --reference`. These are exercises, not CI tasks; review their exact inputs and keep learner attempts, research logs and generated results outside Git. Do not fetch PDFs or execute training/notebooks for a routine change.

## Security, provenance and known limitations

The checker enumerates tracked paths, rejects unsafe/symlink paths within the configured text scope, reads UTF-8 text and fails on selected high-confidence credential signatures (credential type and filename only, value withheld). Its self-test uses synthetic signatures. It parses Python AST, JSON/notebook structure, TOML and shell syntax, but does not execute course or model code, validate YAML semantics or check every possible security issue. It does not scan history, ignored files, all possible credential formats or binary inputs. No dedicated Gitleaks, CodeQL, dependency/advisory or runner OS vulnerability scan is configured. Do not call a green static result a complete security audit.

For `MATERIALS.tsv`, the checker validates each declared path is safe relative to the repo, is a tracked entry, has a lowercase 64-hex SHA-256 field and numeric bytes field. It does not hash that artifact, open PDFs, resolve source rights, or execute research exercises. Preserve author/source notices and distinguish reference answers from new independent experiments. No claim of complete material/license audit or pedagogical correctness.

No custom secret name is referenced by the workflow. Only GitHub's implicit short-lived checkout token is used under contents-read permissions with no retention; do not print it or add broad credentials. No cloud API key, model provider key, learner data, credentials, private paths or real outputs belong in source or test logs. If a credential is confirmed exposed, revoke or rotate it and separately review history. Preserve source notices and original license terms; do not infer redistribution permission from an existing URL, hash or public repository.

## Protected branch and release policy

Main has active default-branch deletion/non-fast-forward protections. The Verified merge checks ruleset requires normal pull requests, resolved review threads, and successful up-to-date `static` check; the approval count is zero but independent review remains normal project practice. There are no bypass actors. Version-tag patterns `v*`, `rust-v*` and numeric-leading tags cannot be updated/deleted. No version or release is created for a documentation change.

A main merge publishes source and already authorized repository material; no automated distribution of books, model artifacts, research outputs, new PDFs, or deployment. Treat any new third-party material and manifest changes as a separate licensing/provenance review. Preserve existing materials and license terms.

## Failure handling

Inspect the exact failing job and its candidate SHA. Fix the underlying invalid path, parsing error, manifest inconsistency or confirmed credential problem; never add an ignore pattern to conceal an actual finding. If a legitimate new document is added, extend only the exact intended scope entry, not the broad scope or credential rules. Revalidate before normal PR merge and verify main checks separately. Revert through a reviewed PR instead of rewriting history. Keep previous known-good source, current local data, rights metadata and learner state intact. Document what was actually checked and what was outside scope.
