# Recorded results and limitations

## Evidence status

All numerical model results in this repository come from the supplied
`BongoScan_AI_STRONG_DEMO_Results_V2_2.zip`. Its SHA-256 and manifest verification
are recorded in [provenance.json](provenance.json). Training was not rerun while
preparing this repository.

The archive records a DEMO run from August 2026. The repository packaging date
is December 2026; it is not a new experiment date.

## Evaluation design

- 600 selected images before exact-image deduplication; 599 retained.
- 419 training, 89 validation, and 91 test images.
- E1: YOLOv8n clean baseline. E2: YOLOv8s clean baseline.
- E3: YOLOv8s trained with clean and synthetic-noise examples.
- 10 training epochs per experiment, image size 640, seed 42.
- Seven noise families × three severities = 21 noisy conditions.
- Each model also has one clean condition: 3 × 22 = 66 aggregate rows.
- Four layout classes produce 264 per-class rows.

The original DEMO gate reports complete and consistent evidence. The original
publication gate explicitly rejects DEMO as a FULL/paper result.

## Metric interpretation

`mAP@0.5` summarizes detection average precision at intersection-over-union 0.5.
`mAP@0.5:0.95` averages over stricter overlap thresholds. Values are reported on
a 0–1 scale. Neither metric measures recognition of Bengali characters.

Mean noisy mAP is an unweighted arithmetic mean across the 21 noise/severity
conditions. The reported relative degradation is:

`100 × (clean mAP@0.5 − noisy mAP@0.5) / clean mAP@0.5`

The mean degradation averages that expression over the same 21 conditions.
A negative value means a noisy condition scored above that model's clean score.
A small relative drop can coexist with low absolute detection performance.

## E2 versus E3

| Criterion configured in the project | DEMO observation | Outcome |
|---|---|---|
| Higher mean noisy mAP | E2: 0.5025; E3: 0.4818 | Not met |
| Lower mean degradation | E2: 9.51%; E3: 1.28% | Met |
| At least 11/21 noisy-condition wins | E3: 6/21 | Not met |
| At most 0.03 clean mAP loss | Loss: 0.0672 | Not met |

The project configuration calls these pre-registered criteria. The supplied
files do not independently establish when the criteria were registered. They
are reported here as configured thresholds applied to the recorded DEMO.
One of four criteria is met, so the broad claim is not supported in this run.

The helper [summarize_demo.py](../scripts/summarize_demo.py) recomputes these
comparisons directly from the DEMO CSVs. It does not relabel the records as FULL
or bypass the original FULL-only claim gate.

![Per-condition relative degradation](../assets/plots/robustness_degradation_heatmap.png)

## Qualitative comparison

![Same-input E2 and E3 comparison under strong low light](../assets/comparisons/low_light_strong.jpg)

This is one supplied illustrative panel. A selected example cannot establish
overall superiority; use all conditions in the CSV for that assessment.

## Limitations supported by the files

1. **Small, short DEMO.** The study uses 599 unique selected images and 10 epochs,
   rather than a completed FULL protocol or repeated-seed study.
2. **Sparse table coverage.** Only two held-out test images contain a table class
   according to `split_summary.json`; the table estimate is weakly supported.
3. **Missing domain labels in this export.** `dataset_summary.json` assigns all
   20,365 source images to `unspecified`. The code supports domain-aware splits,
   but the supplied run does not demonstrate six-domain stratification.
4. **Exact duplicates only.** A zero hash-leakage report detects identical image
   files across splits; it does not exclude near-duplicate or same-document leakage.
5. **Synthetic corruption.** The controlled benchmark does not replace a labeled
   real-phone test set. Uploaded demo images have no quantitative ground truth here.
6. **Detection errors remain.** Missed text, duplicate/overlapping boxes, and
   wrong image/table labels are visible in the example outputs.
7. **No OCR or table structure recovery.** Crops are outputs for later processing.
   Reading order, transcribed text, and table cells are not produced.
8. **No uncertainty estimate.** Confidence intervals, multiple seeds, and an
   independently annotated real-phone benchmark are not included.

Useful next experiments are a completed FULL run, improved table coverage,
repeated seeds, and matched clean/noisy photographs with independent annotations.
