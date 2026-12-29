# Deep learning localization of implantable port catheter tip and carina on intraprocedural radiographs

This pipeline locates the tip of an implantable port catheter (`PORTA`) and the
carina (`CARINA`) on radiographs taken during a procedure. It measures each
landmark's distance from its annotation in millimeters and reports how often
**both landmarks meet their error limits on the same image**.

![Synthetic scoring example. Image A passes at both limits. Image B misses the carina and exceeds the tip limit. One of two passes.](examples/synthetic-metrics.svg)

## Try the scoring step

Run this command from the repository root with Python 3.13. It uses only the
standard library and needs no images, model weights or GPU.

```bash
python3 -m tools.summarize_predictions examples/synthetic-metrics.json
```

The [two synthetic records](examples/synthetic-metrics.json) use the errors from
the [summary test](tests/test_summarize_predictions.py). They illustrate the
scoring rules only. **These are synthetic inputs, unrelated to patients or model performance.**

- Image A passes at the exact limits of 5.0 mm for the tip and 5.8 mm for the carina.
- Image B has a tip error of 5.1 mm and no carina entry. It stays in the denominator.

Look for `pass_rates.both` of `0.5` and `missing_detections.carina` of `1`.
The [summary tool](tools/summarize_predictions.py) reads precomputed errors.
During [inference](precision_cath/predict.py), the pipeline multiplies the
horizontal offset by column spacing and the vertical offset by row spacing,
then computes the Euclidean distance for each landmark.

## Research workflow

```mermaid
flowchart TD
    A["Local DICOM radiographs"] --> B["Convert to PNG and crop borders"]
    B --> C["Annotate PORTA and CARINA in COCO format"]
    C --> D["Generate random and cluster-stratified folds"]
    D --> E["Train RetinaNet per fold"]
    E --> F["Run inference and compute landmark errors"]
    F --> G["Summarize pass rates per fold"]
    S["Synthetic error records"] -.-> G
    G --> H["Compare joint pass rates across folds"]
```

**Research use only.** The scoring limits are study evaluation criteria.
This software has no clinical validation or clearance for patient care.

## Availability and reproducibility

This release contains code and synthetic examples. The study data, annotations, split files, trained
weights, outputs and the complete experiment configuration are not included.
You must prepare your own data and train a model before running inference. The
repository cannot currently reproduce the manuscript results end to end. See
[REPRODUCIBILITY.md](REPRODUCIBILITY.md) for the workflow and checks performed.

The authors supplied the manuscript title shown at the top of this page. Publication details and a
citation will be added when available.

## Install the full pipeline

Prerequisites:

- Python 3.13
- [uv](https://github.com/astral-sh/uv)

Install dependencies:

```bash
uv sync
```

Run the basic checks:

```bash
uv run ruff check precision_cath tools tests
uv run pytest
```

## Data layout

The default paths follow the project layout below. Dataset contents are ignored
by git and must be created locally.

```text
data/
  raw/dcm/                  # Local DICOM inputs
  interim/png/              # DICOM-to-PNG output
  interim/png_crop/         # Cropped PNGs used for training/viewing
  interim/annotations_coco.json
experiments/                # Local training and inference outputs
```

The COCO file is expected to contain one image entry per case and keypoints for
`PORTA` and `CARINA`.

For example, the following is a synthetic annotation excerpt for one cropped
image. It illustrates the fields used by the training loader; it is not a
complete dataset or a usable train/validation/test split:

```json
{
  "images": [{"id": 1, "file_name": "1.png", "width": 512, "height": 512,
              "pixel_spacing": {"row": 0.2, "col": 0.2}}],
  "annotations": [{"id": 1, "image_id": 1, "category_id": 1,
                   "keypoints": [200, 300, 2, 250, 180, 2], "num_keypoints": 2}],
  "categories": [{"id": 1, "name": "medical_keypoint",
                  "keypoints": ["PORTA", "CARINA"], "skeleton": []}]
}
```

Keypoints are `[x, y, visibility]` triples in `PORTA`, then `CARINA` order.
The example coordinates correspond to the cropped image; verify the coordinate
space and row/column spacing in millimeters per pixel against your source data.
The converter stores DICOM metadata separately; ensure each image entry also
has the top-level `pixel_spacing` object required by training and inference.

## Run with your own data

Convert local DICOMs into PNGs and update the annotation workspace:

```bash
uv run python precision_cath/dicom_to_png.py
```

Create cropped PNGs after crop settings are available:

```bash
uv run python precision_cath/crop_black_borders.py
```

Launch the Streamlit viewer and annotation/review interface:

```bash
uv run streamlit run precision_cath/viewer_app.py
```

Generate random and ResNet18/K-means-stratified folds from your annotations and
cropped images:

```bash
uv run python -m tools.generate_splits --coco data/interim/annotations_coco.json \
  --images data/interim/png_crop --output data/interim/split_json/stratified_10fold
```

This may download ImageNet pretrained weights. It uses all supplied images;
filter annotations beforehand as needed. As in the study, feature standardization and
clustering use the entire dataset, including held-out images. This limits
what the evaluation can establish about generalization to unseen data. Split files contain case identifiers and should
remain private. The generator does not train models.

Training requires cropped images, COCO annotations and a split JSON. The split
file groups image filenames under `train`, `val` and `test`, each containing
one or more cluster-name keys. See [examples/split.example.json](examples/split.example.json)
for a synthetic structure; it is not a usable dataset. Numeric image filenames
must match COCO image IDs. Create your own split and copy and edit
[examples/train.yaml](examples/train.yaml), then run from the repository root:

```bash
uv run python -m precision_cath.train --config examples/train.yaml
```

Training and inference require positive, finite row and column pixel spacing
for each annotated image; missing or invalid values raise an error. Verify the
spacing values and coordinate system before interpreting physical measurements.
Mean error is reported as `nan` if no detections are available; detection pass
rates count missed detections as failures.

The example is a path template and is not ready to run without local data.
Without `--config`, training uses defaults in `train.py`, including a split path
specific to the original study. YAML values override those defaults. Training
may download pretrained torchvision weights. The default settings are not a
claim that every published experiment can be reproduced by a single run.

Run inference for experiments with available checkpoints (see `--help` for options):

```bash
uv run python precision_cath/predict.py
```

Summarize landmark pass rates for one saved inference file:

```bash
uv run python -m tools.summarize_predictions experiments/EXPERIMENT/inference/predictions_best.json
```

The summary counts missing detections as failures. Prediction files contain
case-level data and must remain private.

For the historical fold-level statistical comparison, run
`uv run python -m tools.compare_folds fold_rates.json` with `k1` and `k2` arrays
of joint pass rates. Summarize each fold as above and verify its rates against
the original experiment records. See [REPRODUCIBILITY.md](REPRODUCIBILITY.md)
for the historical rounding procedure.

View TensorBoard logs from local experiments:

```bash
uv run tensorboard --logdir experiments
```

## Project structure

```text
precision_cath/
  config.py                 # Shared paths and logging setup
  dicom_to_png.py           # DICOM conversion and COCO workspace update
  crop_black_borders.py     # Crop generation
  annotation_tool.py        # COCO-backed annotation utilities
  viewer_app.py             # Streamlit viewer and annotation UI
  coco_viewer.py            # Viewer rendering helpers
  train.py                  # Training entrypoint
  predict.py                # Inference entrypoint
  clinical_mm.py            # Training-time clinical metric helpers
  spacing.py                # Required pixel-spacing validation
  quality_scores.py         # DICOM rendering quality scores
```

## Privacy and safety

- Use only de-identified data in any public or shared environment.
- Do not publish protected health information, raw DICOMs, case-level outputs,
  split files or unreviewed model checkpoints.
- Review generated PNGs and figures before sharing; image pixels can still
  contain burned-in identifiers.
- The DICOM preprocessing code exports only non-identifying technical metadata
  by default.
- This software is for research and engineering review only. It is not cleared
  or validated for diagnosis, treatment planning, or clinical decision-making.

## License

This project's code is licensed under the MIT License. See [LICENSE](LICENSE).
Dependencies are separately licensed. In particular, `pylibjpeg-libjpeg`, used
to decode JPEG-compressed DICOM images, is distributed under [GPLv3](https://pypi.org/project/pylibjpeg-libjpeg/);
NVIDIA CUDA packages and pretrained model weights have their own terms. Review
applicable terms before redistributing dependencies, weights, or a combined
distribution.
