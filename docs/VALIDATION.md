# Repository validation

Checked while preparing this package on 4 December 2026, using Python 3.12 in
the packaging environment. The current checks do not rerun the recorded GPU
experiments.

| Check | Result |
|---|---|
| Original unit suite | 34 tests passed |
| Synthetic end-to-end smoke pipeline | Passed |
| Canonical notebook offline execution | All 23 code cells passed |
| Notebook ZIP traversal guard | Passed |
| DEMO aggregate / per-class matrix | Valid, 66 / 264 rows |
| Source archive manifest | 38 entries verified by size and SHA-256 |
| Results archive manifest | 135 entries verified by size and SHA-256 |
| Three checkpoint hashes | Match the supplied metrics and release archive |
| Python and notebook-cell syntax | Checked |
| Local Markdown/image links | Checked |
| Common credential patterns | No matching credential found; not a security audit |
| Source ZIP integrity and browser-upload limits | Checked |

Fresh test reports are in `pipeline/results/`. Recorded model metrics are
separately retained in `results/demo/`. Reports may contain paths from the
environment in which a check was run; these are provenance, not setup paths.

## Small source fixes made for clean checkouts

`pipeline/scripts/run_smoke_test.py` and
`pipeline/scripts/validate_notebook_offline.py` now create their report directory
before writing. Without an existing `results/` directory, the original scripts
could finish their work but fail to save their report. The model, training,
augmentation, and inference implementations are unchanged.

The standalone T4 notebook has its outputs removed and its first source-copy
cell generalized to avoid a hardcoded Kaggle username. The canonical notebook
is unchanged.

## Not checked by this packaging run

- A complete fresh install of all GPU/Gradio dependencies.
- Training or inference with the supplied neural-network weights.
- Gradio interaction in a browser.
- The cleaned T4 notebook running inside an actual Kaggle session.
- A new FULL experiment or official BaDLAD hidden-test evaluation.

The README's performance numbers are summaries of supplied evidence, not new
measurements or a claim that these offline checks prove model accuracy.
