# Research workflow and limitations

The reference for this release is the authors' v0.9 manuscript review draft.
The manuscript and the data are not included here. Confirm the final manuscript
and citation details before publication.

## Workflow

1. Convert local DICOMs to PNG, crop borders, and annotate the catheter tip and
   carina. Review images for identifiers; removing DICOM tags does not remove
   text burned into the image.
2. Generate random and cluster-stratified folds with `tools.generate_splits`.
   The image-level ResNet18 features, standardization, and K-means clustering
   are fitted on the full image set before splitting. This reflects the study
   protocol; it is a transductive evaluation and should not be presented as a
   fully independent external validation.
3. Train one detector per fold with the settings in `precision_cath.train` and
   a fold-specific YAML configuration. The study used no gradient accumulation
   beyond a single batch. Results also depend on the input data, preprocessing,
   random state, libraries, pretrained weights, and hardware.
4. Run inference with the saved checkpoint. Summarize each fold with
   `tools.summarize_predictions`, then pass the two arrays of joint pass rates
   to `tools.compare_folds`. The historical paper analysis used the rates rounded
   to three decimal places before statistical testing; the summary tool outputs
   unrounded rates, so round only when reproducing that specific analysis.

The split generator expects numeric PNG filenames matching COCO image IDs and
uses every image in the supplied annotations. It does not reproduce study
exclusions automatically; use the appropriate study cohort. It generates split
files containing image IDs. Treat those files, annotations, inference outputs,
logs, and model checkpoints as private until independently reviewed.

## What has and has not been checked

The maintainers compared regenerated feature clusters and fold assignments with
historical study artifacts and checked historical prediction metrics against
the evaluation code. A small number of inference cases and synthetic-data tests
have been exercised; the release has not been used to rerun the complete study.
These checks do not establish that independent training will reproduce the
reported weights or numerical results. The study data, annotations, generated
splits, trained weights and case-level results are not distributed.

## Research use

This is research software. Its output is not a clinical decision or a substitute
for professional review. The pixel spacing and annotation coordinate space
must be checked against the source images before interpreting distances.
