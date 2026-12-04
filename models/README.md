# DEMO checkpoints

The companion `BongoScan_AI_DEMO_Checkpoints.zip` contains all three original
DEMO checkpoints. Extract it into the repository root; the files will appear
inside `models/`. Model binaries are excluded from Git commits by `.gitignore`.

| Checkpoint | Role |
|---|---|
| `E1_yolov8n_clean_demo.pt` | Small clean baseline |
| `E2_yolov8s_clean_demo.pt` | Matched-capacity clean baseline; highest mean noisy mAP in this run |
| `E3_yolov8s_robust_demo.pt` | Noise-augmented model used for the project demo |

Each model was trained for 10 epochs in DEMO mode. These are not FULL-study weights.
Exact sizes and SHA-256 values are in [checkpoints.json](checkpoints.json).
The supplied experiment recorded Ultralytics 8.4.127 and PyTorch 2.10.0+cu128.

Maintainers can attach the companion ZIP to a GitHub Release. A published download
URL has not yet been supplied. Until a release exists, train with the notebook or
obtain the companion archive from the project maintainer.

From the repository root after installing the requirements:

```bash
python pipeline/demo/app.py --weights models/E3_yolov8s_robust_demo.pt
```

Use only trusted checkpoint files. Third-party dependency and model terms remain
applicable; see [attribution and licensing](../docs/ATTRIBUTION.md).
