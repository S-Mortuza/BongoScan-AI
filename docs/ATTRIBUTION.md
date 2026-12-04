# Attribution and licensing

## Project source and dependencies

The supplied BongoScan source credits Sayeed Mortuza, Md. Abu Sufian Protik,
and Md Ahnaf Zaman, with Dr. Mohammad Ashrafuzzaman Khan [AzK] as supervisor.
No project-wide license was present in that source archive. This GitHub package
does not assign one on behalf of the contributors.

- BaDLAD: [official BengaliAI repository](https://github.com/BengaliAI/BADLAD)
  and [public training dataset](https://www.kaggle.com/datasets/reasat/badlad-train).
  The training dataset is not bundled in this repository. Consult its current
  terms when obtaining or redistributing it.
- Ultralytics: [8.4.127 release metadata](https://pypi.org/project/ultralytics/8.4.127/)
  lists AGPLv3+; [official licensing information](https://www.ultralytics.com/license)
  describes available licensing. This package does not grant a different
  license to third-party code or models.

## Demo images

Original input pixels were copied from the supplied demo-image archive.
Annotated WebP outputs and crop ZIPs were supplied separately. They add model
boxes/labels or crop the original page; no new inference was run during packaging.
These public examples are not counted as additional test data in the CSV results.

| Repository asset | Original source and credit | License/status stated by source |
|---|---|---|
| `examples/inputs/langal.jpg`, `assets/predictions/langal.webp`, `examples/crops/langal_crops.zip` | [Langal weekly, 16 December 1925](https://commons.wikimedia.org/wiki/File:%E0%A6%B2%E0%A6%BE%E0%A6%99%E0%A6%B2_%28%E0%A6%B8%E0%A6%BE%E0%A6%AA%E0%A7%8D%E0%A6%A4%E0%A6%BE%E0%A6%B9%E0%A6%BF%E0%A6%95_%E0%A6%AA%E0%A6%A4%E0%A7%8D%E0%A6%B0%E0%A6%BF%E0%A6%95%E0%A6%BE%29.jpg), attributed on Commons to Kazi Nazrul Islam | Public domain as described on the Commons file page |
| `examples/inputs/sangbad_prabhakar.jpg`, corresponding prediction and crop ZIP | [Sangbad Prabhakar, 5 December 1840](https://commons.wikimedia.org/wiki/File:%E0%A6%B8%E0%A6%82%E0%A6%AC%E0%A6%BE%E0%A6%A6_%E0%A6%AA%E0%A7%8D%E0%A6%B0%E0%A6%AD%E0%A6%BE%E0%A6%95%E0%A6%B0_%E0%A6%AA%E0%A6%A4%E0%A7%8D%E0%A6%B0%E0%A6%BF%E0%A6%95%E0%A6%BE_%28%E0%A7%AB_%E0%A6%A1%E0%A6%BF%E0%A6%B8%E0%A7%87%E0%A6%AE%E0%A7%8D%E0%A6%AC%E0%A6%B0_%E0%A7%A7%E0%A7%AE%E0%A7%AA%E0%A7%A6%29.jpg), author unknown | Public domain / Public Domain Mark 1.0 |
| `examples/inputs/pid_webpage.jpg`, corresponding prediction and crop ZIP | [PID Public Domain (Bengali)](https://commons.wikimedia.org/wiki/File:PID_Public_Domain_%28Bengali%29.jpg), Press Information Department, Bangladesh | Public-domain PID work; this is not a blanket CC0 claim |
| `examples/inputs/periodic_table.jpg`, `assets/predictions/periodic_table.webp` | [Periodic Table by Mehedi Hasan](https://commons.wikimedia.org/wiki/File:Periodic_Table_by_Mehedi_Hasan.jpg), Mohammad Mehedi Hasan | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); the annotated version adds boxes/labels and is distributed under the same license |

The comparison panel in `assets/comparisons/` and the plots in `assets/plots/`
come from the supplied Strong DEMO result archive. The panel includes a BaDLAD
page and remains subject to the underlying dataset's terms. Model predictions
do not imply endorsement by any source author or government office.

Source pages were consulted during packaging on 4 December 2026. The source
pages, rather than this short summary, provide the full attribution and terms.
