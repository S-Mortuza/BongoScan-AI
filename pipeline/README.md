# BongoScan AI — Final V2.2

Robust Bangla Document Layout Analysis for Noisy Mobile-Captured Documents.

This is the **code-only CSE465.2 project**. It contains runnable source code,
tests, configurations, and a Colab/Kaggle notebook. It deliberately contains no
generated academic report, slide deck, dataset, trained weight, or invented
metric.

## Team

| Student | ID |
|---|---:|
| Sayeed Mortuza | 2311448042 |
| Md. Abu Sufian Protik | 2312234042 |
| Md Ahnaf Zaman | 2011043042 |

Supervisor: Dr. Mohammad Ashrafuzzaman Khan [AzK]

## Final V2.2 safety changes

- source code and long-running runtime state are separated;
- Colab `AUTO` persistence stores checkpoints, metrics, logs, and outputs in
  `MyDrive/BongoScan_AI_Runtime_V2`;
- `last.pt`, `best.pt`, training curves, manifests, evaluation CSV files, and
  event logs persist together;
- `ultralytics==8.4.127` is exact-pinned and verified after installation, so a
  patch release cannot silently invalidate an interrupted checkpoint;
- E1, E2, and E3 can be completed in separate sessions and are rediscovered
  only after signature and checkpoint-hash verification;
- resume requires the same run mode, model, dataset fingerprint, dependency
  versions, seed, image size, batch contract, patience, and checkpoint hash;
- an incompatible run is archived before a fresh run starts;
- a compatible checkpoint that was archived after a transient version mismatch
  is automatically restored to its canonical run name;
- a resumed checkpoint survives CUDA OOM and retries the same `last.pt` with
  half the batch, down to one; fresh failed attempts remain archived;
- robust data is not built for E1/E2-only sessions; E3 uses resumable JPEG
  augmentation capped at a 960-pixel long edge and a fixed 12 GiB budget;
- clean E3 members use hard links or safe symlinks when supported instead of
  duplicating the full clean dataset;
- evaluation rows merge by mode/model/noise/severity and verify the checkpoint
  hash before being reused;
- every validated bundle requires exactly one checkpoint hash per model across
  all clean/noise/severity conditions;
- DEMO and FULL outputs live in separate directories and filenames;
- Strong DEMO evaluates clean and every noisy condition on the same held-out
  image population, covering all seven noise families and three severities;
- a separate Strong DEMO package is allowed only when all 66 aggregate and 264
  per-class rows pass, and is permanently marked publication-ineligible;
- final-result packaging is blocked until exactly 66 aggregate rows and 264
  per-class rows pass validation;
- the main E3-vs-E2 claim is evaluated by a pre-registered gate: E3 must win at
  least 11/21 noisy conditions, reduce mean degradation, improve mean noisy
  mAP@0.5, and lose no more than 0.03 clean mAP@0.5 versus E2;
- the final notebook creates a dedicated claim-verdict JSON/plot and seven
  same-input ground-truth/E2/E3 visual comparison panels;
- the source ZIP uses fixed archive timestamps, a per-file SHA-256 manifest,
  excluded-file checks, and a credential-pattern scan.

## Correct project scope

BaDLAD officially provides four classes:

```text
0 text-box
1 paragraph
2 image
3 table
```

The model detects those layout regions in clean or noisy mobile photographs.
It does not identify arbitrary “noise” as an object and it does not perform
Bengali OCR. It detects layout after controlled blur, low light, shadow, JPEG
compression, rotation, and perspective corruption.

## Google Colab — easiest route

1. Enable a T4 GPU.
2. Upload `BongoScan_AI_End_to_End_Colab_Kaggle_V2_2.ipynb`.
3. If V2 already ran in this browser runtime, choose **Runtime → Restart
   session** once so the exact dependency pin is loaded cleanly.
4. Run all cells.
5. Cell 1 asks for `BongoScan_AI_CSE465_Final_V2_2.zip` if the project is absent.
6. Keep `RUN_MODE = "DEMO"` for the first rehearsal.
7. Approve the Google Drive mount. `PERSISTENCE = "AUTO"` uses Drive by
   default, so a disconnect does not remove experiment state.
8. After DEMO succeeds, change to `RUN_MODE = "FULL"`.

For a long FULL study, use the same Drive folder in every session:

```python
EXPERIMENTS_TO_RUN = ["E1"]  # first session
EXPERIMENTS_TO_RUN = ["E2"]  # second session
EXPERIMENTS_TO_RUN = ["E3"]  # third session
```

The notebook discovers the selected compatible experiments and merges their
evaluation conditions. Select all three in a final consolidation session if
you want to rediscover all three together. Re-running a completed condition is
skipped only when its rows and checkpoint hash are valid.

## Kaggle

1. Enable a GPU and Internet.
2. Add `reasat/badlad-train` as input.
3. Add the Final V2.2 ZIP as a private input and import the V2.2 notebook.
4. Run all cells. Generated state is written below
   `/kaggle/working/BongoScan_AI_Runtime_V2`.
5. Save a notebook version after each long session. To continue in a new
   notebook, add the earlier output as input and set
   `KAGGLE_RESTORE_STATE_FROM` to that input's runtime folder. Restore refuses
   an implicit overwrite of an already populated destination.

Kaggle input is read-only; only `/kaggle/working` is writable. Cross-session
persistence therefore requires saving and re-adding the previous output.

## DEMO and FULL

### DEMO

- at most 600 representative images;
- ten epochs per experiment;
- seven noise families × mild, medium, and strong severity;
- the same complete held-out DEMO test set for clean and every noisy condition;
- 66 aggregate rows and 264 per-class rows when E1/E2/E3 are complete;
- separate DEMO checkpoint and CSV names;
- publication gate is always blocked, while a separate provisional DEMO gate
  controls the clearly watermarked course-results package.

### FULL

- all selected public BaDLAD images after exact deduplication;
- E1: YOLOv8n, up to 50 epochs;
- E2: YOLOv8s, up to 80 epochs;
- E3: robust YOLOv8s, up to 80 epochs;
- seven noise families × three severities × three models, plus three clean
  rows = 66 aggregate conditions;
- four AP rows per condition = 264 per-class rows.

## Final supervisor demonstration

If the submission deadline arrives before all FULL training finishes, run an
honest course demonstration first:

```python
RUN_MODE = "DEMO"
EXPERIMENTS_TO_RUN = ["E1", "E2", "E3"]
```

This trains all three baselines on the deterministic representative subset,
evaluates the same held-out images under clean plus all 21 noise/severity
conditions, and creates seven
same-input comparison panels visibly marked
`DEMO - PROVISIONAL, NOT A FULL/PAPER RESULT`. The DEMO publication gate remains
blocked by design. When its exact matrix and checkpoint provenance pass, the
notebook also creates `BongoScan_AI_STRONG_DEMO_Results_V2_2.zip`. Submit that
bundle with the source ZIP/notebook as a working proof-of-concept.

After E1 and E2 are complete, run E3 with the V2.2 notebook. Because E3 needs
the robust dataset anyway, that final session also verifies the completed E1
and E2 runs, fills only missing evaluation conditions, and builds the complete
evidence package.

Show the supervisor these outputs in order:

1. For Strong DEMO, `demo_gate.json` proves the exact 66 aggregate and 264
   per-class rows are present, single-checkpoint consistent, and explicitly
   provisional;
2. the clean/noisy plots and robustness heatmap from `outputs/demo/plots`;
3. `claim_demo/DEMO_PROVISIONAL/E2_vs_E3/`: seven watermarked four-panel
   comparisons using the same noisy input for E2 and E3;
4. the live E3 inference cell on an uploaded real phone photo.

After FULL computation is available, show `publication_gate.json`, then
`claim_evidence.json` and `claim_E2_vs_E3.png`, which state whether the
   pre-registered claim is supported, with E2/E3 clean, mean-noisy, degradation,
   and 21-condition win counts;

The notebook never changes a failed result into a success. If the evidence gate
says `not_supported`, report that honestly and discuss which noise families or
clean-accuracy trade-off caused it.

Training duration depends on the GPU, dataset access, and early stopping. No
real FULL metric is bundled with the source package.

## Leakage controls

1. category mapping uses names, never assumed source IDs;
2. exact image SHA-256 duplicates are removed before splitting;
3. split membership is checked by image ID, source filename, and image hash;
4. validation checks image/label pairing, duplicate stems, class IDs,
   normalized coordinates, and class coverage;
5. robust augmentation materializes clean data with links when supported and
   augments only training images; validation/test remain clean;
6. noisy benchmark generation reads only `images/test` and `labels/test`;
7. geometric transforms update boxes with the same transformation matrix;
8. Ultralytics hidden geometric augmentation is disabled for controlled
   experiment comparison.

## Verification commands

Run every verification layer:

```bash
python scripts/run_all_tests.py
```

Or run them separately:

```bash
python -m unittest discover -s tests -v
python scripts/run_smoke_test.py
python scripts/validate_notebook_offline.py
```

The notebook validator executes all 23 code cells through the dependency-light
offline path. This validates control flow and the complete data/augmentation
pipeline; real BaDLAD GPU training still has to be performed on Colab or
Kaggle.

## Packaging

Create the code-only source package:

```bash
python scripts/package_submission.py
```

After all three Strong DEMO experiments and all 21 conditions finish, create
the explicitly provisional results-and-weights package:

```bash
python scripts/package_demo_results.py --state-root /path/to/BongoScan_AI_Runtime_V2
```

After a real FULL run passes the strict publication gate, create the separate
results-and-best-weights package:

```bash
python scripts/package_runtime_results.py --state-root /path/to/BongoScan_AI_Runtime_V2
```

Both runtime packagers refuse partial, duplicate, non-finite, out-of-range,
mixed-checkpoint, or manifest-inconsistent results. Only the FULL packager can
produce publication-eligible evidence.

## Runtime layout

```text
BongoScan_AI_Runtime_V2/
├── runs/
│   ├── demo/bongoscan/
│   └── full/bongoscan/
├── results/
│   ├── demo/
│   └── full/
├── outputs/
│   ├── demo/
│   └── full/
└── logs/
    ├── demo/
    └── full/
```

## Main metrics

- precision, recall, and F1;
- mAP@0.5 and mAP@0.5:0.95;
- per-class AP;
- clean-to-noisy degradation;
- batch-one latency and FPS;
- parameter count and checkpoint size.

The research question is whether E3 reduces noisy-condition degradation
relative to E2 without an unacceptable clean-test loss. Synthetic corruption
is a controlled benchmark, not a replacement for a future annotated real-phone
test set.

## Primary references

1. M. I. H. Shihab et al., “BaDLAD: A Large Multi-Domain Bengali Document
   Layout Analysis Dataset,” ICDAR 2023.
2. BengaliAI BaDLAD project and official repository.
3. Ultralytics YOLO train, validation, and prediction documentation.
