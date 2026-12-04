# BongoScan AI

**Bangla document layout analysis with YOLOv8 and OCR-ready region export.**

BongoScan AI detects the structure of Bangla document images: **text-box,
paragraph, image, and table**. It includes a Gradio demo, a reproducible training
pipeline, and experiments on seven kinds of synthetic mobile-image corruption.
The exported regions can feed a separate OCR system; Bengali text recognition is
not implemented here.

| Project status | Evidence |
|---|---|
| Course proof of concept | CSE465.2, North South University |
| Completed experiments | Three models, 10 epochs each, DEMO subset |
| Evaluation | 91 held-out images; clean + 21 corruption conditions per model |
| Research status | FULL study and annotated real-phone benchmark pending |

![BongoScan predictions on a Bangla government webpage](assets/predictions/pid_webpage.webp)

*Supplied qualitative output, with confidence scores and predicted bounding
boxes. It is not a ground-truth annotation or a measured OCR result.*

## What is included

- **Layout detection:** four BaDLAD classes, colored boxes, and confidence scores.
- **Crop export:** class-organized image regions and `detections.json` in a ZIP.
- **Gradio interface:** upload an image, adjust confidence, inspect and download results.
- **Data preparation:** COCO-to-YOLO conversion, exact-image deduplication, split checks.
- **Controlled comparison:** YOLOv8n clean, YOLOv8s clean, and YOLOv8s noise-augmented.
- **Noise evaluation:** Gaussian blur, motion blur, low light, shadow, rotation,
  perspective, and JPEG compression, each at three severities.
- **Reproducibility:** checkpoint hashes, saved experiment state, offline tests,
  and separate DEMO/FULL result gates.

## Example predictions

| Historical magazine | Low-resolution newspaper |
|---|---|
| <img src="assets/predictions/langal.webp" width="300" alt="Predicted regions on Langal magazine"> | <img src="assets/predictions/sangbad_prabhakar.webp" width="300" alt="Predicted regions on Sangbad Prabhakar"> |

[Original input images](examples/inputs/) and [supplied crop exports](examples/crops/)
are included. These examples illustrate behavior and include mistakes. For
example, part of the decorative advertisement layout in the magazine is labeled
as a table.

The [periodic-table example](assets/predictions/periodic_table.webp) is an
out-of-domain stress case: the model misses much of the dense structure and labels
a large region as an image. It is not evidence of reliable table extraction.
Image credits and licenses are in [ATTRIBUTION.md](docs/ATTRIBUTION.md).

## Recorded DEMO results

These values are recomputed from the supplied
[aggregate CSV](results/demo/metrics_demo_clean_noisy.csv). The run selected 600
images, retained **599 after exact deduplication**, and used **419 train / 89
validation / 91 test** images. Each model trained for **10 epochs**.

| Experiment | Model and training data | Clean mAP@0.5 | Clean mAP@0.5:0.95 | Mean noisy mAP@0.5 | Mean degradation |
|---|---|---:|---:|---:|---:|
| E1 | YOLOv8n, clean | 0.4437 | 0.3006 | 0.4413 | 0.52% |
| E2 | YOLOv8s, clean | **0.5552** | **0.3547** | **0.5025** | 9.51% |
| E3 | YOLOv8s, clean + synthetic noise | 0.4881 | 0.3409 | 0.4818 | 1.28% |

**Interpretation:** E3 has a smaller relative clean-to-noisy drop than E2, but E2
has higher clean and mean noisy mAP. E3 wins 6 of 21 noisy conditions and loses
0.0672 clean mAP@0.5 relative to E2. The broad E3-over-E2 claim is therefore
**not supported by this DEMO run** under the configured criteria.

The completeness gate passed with 66 aggregate rows and 264 per-class rows.
The publication gate remains blocked because the evidence is DEMO-only.
Completeness is not proof of model superiority. The box scores shown on example
images are model confidence, not accuracy percentages.

![Recorded clean and mean noisy mAP comparison](assets/plots/clean_vs_noisy_map50.png)

See [results and limitations](docs/RESULTS.md) for interpretation. Recompute the
summary without downloading the dataset or models:

```bash
python scripts/summarize_demo.py
```

## Run the local demo

Use Python 3.10 or newer; Python 3.11 is a suitable starting environment. Run
these commands from the repository root after downloading or cloning it.

```bash
python -m venv .venv
```

Activate the environment on Windows Command Prompt:

```bat
.venv\Scripts\activate.bat
```

Or on macOS/Linux:

```bash
source .venv/bin/activate
```

Install the original project dependencies:

```bash
python -m pip install -r requirements.txt
```

Obtain `BongoScan_AI_DEMO_Checkpoints.zip` from the maintainer or the repository's
Release assets **when published**, then extract it into this repository root.
The result should include `models/E3_yolov8s_robust_demo.pt`. The checkpoints are
provided separately from the source ZIP; no public release URL exists in this
package yet.

```bash
python pipeline/demo/app.py --weights models/E3_yolov8s_robust_demo.pt
```

Open the local URL printed by Gradio, upload an image from `examples/inputs/`,
and select **Detect layout**. The interface returns an annotated image, crop
gallery, summary, and download links. To compare the clean baseline, relaunch
with `--weights models/E2_yolov8s_clean_demo.pt`.

Dependencies retain the original `ultralytics==8.4.127` pin. GPU training and the
Gradio interface were not rerun during repository preparation; only the offline
pipeline and bundled evidence were checked. See [validation](docs/VALIDATION.md).

## Train on Kaggle or Colab

- [Kaggle T4 notebook](notebooks/BongoScan_AI_Kaggle_T4.ipynb): cleaned copy of
  the supplied executed notebook; output removed and source input discovery
  generalized. Add the extracted `pipeline/` folder as a Kaggle Dataset and add
  [`reasat/badlad-train`](https://www.kaggle.com/datasets/reasat/badlad-train).
- [Canonical Colab/Kaggle notebook](pipeline/BongoScan_AI_End_to_End_Colab_Kaggle_V2_2.ipynb):
  original V2.2 notebook, retained with its source code.

Start with `RUN_MODE = "DEMO"`. The FULL protocol requires new training and
evaluation; changing a label on existing results does not make them FULL results.
Setup and resume instructions are in [REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

## Repository map

| Path | Contents |
|---|---|
| `pipeline/src/` | Data conversion, augmentation, training, evaluation, inference |
| `pipeline/demo/app.py` | Gradio application |
| `pipeline/configs/` | Classes and experiment settings |
| `pipeline/tests/` | Original unit tests |
| `pipeline/scripts/` | Original test and packaging utilities |
| `notebooks/` | Cleaned Kaggle notebook |
| `assets/` | Supplied predictions, plots, and a comparison panel |
| `examples/` | Demo inputs and sample crop ZIPs |
| `results/demo/` | Recorded CSVs, provenance, and recomputed summary |
| `models/` | Checkpoint metadata and setup instructions |
| `docs/` | Results, reproduction, attribution, and validation notes |

The original source is grouped under `pipeline/` to keep its relative paths and
packaging behavior intact. Two offline-check scripts now create their report
folder when it is missing. Its historical README describes the original
code-only distribution. This root README describes the GitHub presentation.

## Verification

With the required dependencies installed:

```bash
python pipeline/scripts/run_all_tests.py
python scripts/summarize_demo.py
```

Offline checks exercise conversion, split leakage checks, transformed boxes,
result validation, recovery logic, and notebook control flow. They do not
measure real-model accuracy. Supplied source and result manifests were also
checked against file sizes and SHA-256 hashes; see [provenance](docs/provenance.json).

## Team and acknowledgments

| Student | ID |
|---|---|
| Sayeed Mortuza | 2311448042 |
| Md. Abu Sufian Protik | 2312234042 |
| Md Ahnaf Zaman | 2011043042 |

**Course:** CSE465.2 — Pattern Recognition and Neural Network  
**Institution:** North South University  
**Supervisor:** Dr. Mohammad Ashrafuzzaman Khan [AzK]

Built using the [BaDLAD dataset](https://github.com/BengaliAI/BADLAD),
[Ultralytics YOLO](https://docs.ultralytics.com/), and Gradio.
The reported box-detection metrics use this project's held-out subset; they are
not the official BaDLAD hidden-test leaderboard scores.

No project-wide license was included in the supplied source. Third-party code,
models, data, and images retain their own terms; see
[attribution and licensing](docs/ATTRIBUTION.md).

**বাংলায় GitHub upload নির্দেশনা:** [GITHUB_UPLOAD_BN.md](GITHUB_UPLOAD_BN.md).
