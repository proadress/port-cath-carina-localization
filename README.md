# deep-learning-port-catheter-tip-carina-localization

Research code for automated Port-A catheter tip and carina detection in chest
X-rays.

This repository contains the Python pipeline used for DICOM preprocessing,
COCO-style keypoint annotation, RetinaNet training, inference, clinical-distance
metrics, and local review tools. It is intended as research software, not as a
clinical product or medical device.

## Public Release Notice

The public code release is intentionally code-only. It does not include clinical
data, DICOM files, derived PNG images, model weights, experiment outputs, paper
drafts, reviewer documents, reports, or X-ray figures. Prepare and review your
own de-identified data before running the pipeline.

Do not commit protected health information (PHI), raw DICOMs, model checkpoints,
or local experiment outputs to a public repository.

## Associated Manuscript

This repository accompanies the research project:

**Deep learning localization of implantable port catheter tip and carina on
intraprocedural radiographs**

Manuscript title supplied by the authors; publication details and citation will be
added when available.

## Installation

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

## Data Layout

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

## Usage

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

View TensorBoard logs from local experiments:

```bash
uv run tensorboard --logdir experiments
```

## Project Structure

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

## Split generation

A research utility creates random and ResNet18/K-means-stratified folds from
your own COCO annotations and cropped images:

```bash
uv run python -m tools.generate_splits --coco data/interim/annotations_coco.json \
  --images data/interim/png_crop --output data/interim/split_json/stratified_10fold
```

It may download ImageNet pretrained weights. It uses all supplied images; filter
annotations beforehand as needed. It writes study-specific image identifiers,
so do not publish the output. Generating splits uses features from the entire
dataset, including held-out images; this mirrors the study procedure and should
be considered when interpreting generalization. The generator does not train
models. The fold-level statistical comparison is available separately through
`uv run python -m tools.compare_folds fold_rates.json`, where the JSON contains
`k1` and `k2` arrays of fold-level joint pass rates. The statistical method and
its defaults follow the historical analysis. Summarize each fold as above and
provide its joint pass rate; verify the rates against the original experiment
records before using the comparison.

## Reproducibility limitations

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for the workflow and checks.


The repository does not include the original study data, split files, model
weights, or the complete experiment configuration and analysis workflow.
Consequently it cannot yet reproduce the manuscript results end to end. The
training and evaluation code should be checked against the final manuscript
and original experiment records before drawing reproduction claims.

## Privacy and Safety

- Use only de-identified data in any public or shared environment.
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
