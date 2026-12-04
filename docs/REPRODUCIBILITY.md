# Reproduction guide

## Use the existing weights

Install the root `requirements.txt`, extract the companion checkpoint archive
into the repository root, and run the Gradio command in the root README.
The three checkpoint SHA-256 values are listed in
[models/checkpoints.json](../models/checkpoints.json). Match E1, E2, and E3 by
filename; do not replace a model while retaining an old evaluation CSV.

The original experiment records Ultralytics 8.4.127 and PyTorch 2.10.0+cu128.
The Ultralytics pin is retained. The original requirements are not a fully
locked environment: several libraries have version ranges and PyTorch is
resolved as a dependency. Reproducing an old score exactly requires recovering
the original environment as well as data split, configuration, and checkpoint.

## Kaggle T4

1. Extract the GitHub-ready ZIP locally.
2. Create a Kaggle Dataset containing the **contents of `pipeline/`**. Preserve
   its `src/`, `configs/`, `tests/`, and `scripts/` directory structure.
3. Import `notebooks/BongoScan_AI_Kaggle_T4.ipynb` into a Kaggle notebook.
4. Add the source Dataset and `reasat/badlad-train` as inputs.
5. Enable Internet and a GPU accelerator, then run cells in order.
6. Keep `RUN_MODE = "DEMO"` for a first reproduction. The configuration selects
   E1, E2, and E3 by default.
7. The first cell finds one source folder, copies it to writable
   `/kaggle/working/BongoScan_AI_Final_V2_2`, and changes to that directory.

If it finds multiple source copies, remove the duplicate input. If no source is
found, check that the input exposes `configs/project.yaml` and `src/__init__.py`
as files rather than leaving them inside an unopened ZIP.

Runtime state is written to `/kaggle/working/BongoScan_AI_Runtime_V2`. Save a
notebook version to retain its outputs. To resume in a later session, add the
saved output as input and set `KAGGLE_RESTORE_STATE_FROM` to its runtime folder.
Do not treat `/kaggle/working` as automatically persistent between sessions.

The cleaned T4 notebook preserves the supplied run's experiment cells. Its
cell outputs, execution counts, widget metadata, and transient Gradio URL have
been removed. Only source-location bootstrap code was generalized. It has been
syntax-checked but has not been re-executed on Kaggle during packaging.

## Google Colab

After publishing the repository, upload
`pipeline/BongoScan_AI_End_to_End_Colab_Kaggle_V2_2.ipynb` into Colab. Enable a
GPU. Before its first code cell, add a cell like the following, replacing
`YOUR_USERNAME` with the actual repository owner:

```python
!git clone https://github.com/YOUR_USERNAME/bongoscan-ai.git /content/bongoscan-ai
%cd /content/bongoscan-ai/pipeline
```

Then run the original notebook. Its existing project locator will find the
source in the current folder. `PERSISTENCE = "AUTO"` uses Google Drive in Colab;
use the same Drive folder when resuming. Restart the runtime if the installed
Ultralytics version differs from the already imported version.

The legacy upload route also accepts the original
`BongoScan_AI_CSE465_Final_V2_2.zip`. The GitHub-ready archive has a different
outer structure, so use the clone route above for this repository.

## FULL study

`RUN_MODE = "FULL"` uses the selected public dataset and the configured longer
training schedule: E1 up to 50 epochs, E2/E3 up to 80 epochs. These are planned
settings in the source, not completed FULL results in this package.

The source supports running individual experiments across sessions and
restoring compatible state. Keep dependency versions, seed, image size, dataset
fingerprint, and checkpoint provenance consistent. Collect all three models and
all conditions before interpreting the final gate.

## Offline verification

From the repository root:

```bash
python pipeline/scripts/run_all_tests.py
python scripts/summarize_demo.py
```

The first command runs the existing unit suite, synthetic end-to-end smoke
test, and canonical notebook's offline path. Its reports are written to
`pipeline/results/`. It creates temporary synthetic data, not real BaDLAD
training results. The second validates the supplied DEMO matrix and prints a
fresh numerical summary.

The original source packager under `pipeline/scripts/` still builds the
historical code-only archive. It does not package the GitHub root's assets,
documentation, or separate checkpoints. Download the repository as a ZIP or
clone it when those materials are needed.
