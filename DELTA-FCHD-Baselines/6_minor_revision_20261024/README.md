# DELTA minor-revision reproducibility files

This directory contains the jointly trained image-video Perceiver baseline, its retained validation/test predictions and checkpoint, and the analysis inputs needed to reproduce the gestational-age sensitivity and diagnostic-agreement statistics.

The original model was trained once from random initialization on 521 Train cases, selected using 77 Val cases, and evaluated on 154 Test cases. The reported checkpoint was selected at epoch 10. Test accuracy is 0.8052 and Macro F1 is 0.7169. Gestational age was not an input to the image-video model.

Python 3.11 or later is required. The tested package versions are recorded in `tested_environment.json`.

## Reproduce the reported statistical checks (CPU only)

```bash
pip install -r requirements.txt
python analysis/reproduce_checks.py
```

This reads the saved Perceiver probabilities and anonymized Test-case gestational ages. It does not train a model. Matching and random seeds reproduce the reported procedure. The diagnostic matrix contains original independent ratings from two senior specialists before consensus, across normal and 12 CHD categories. It contains no names or re-identification mapping. Plane-level original paired ratings were not retained; no plane kappa is supplied. Class IDs are nominal, so kappa is unweighted.

## Reproduce the Perceiver training configuration

Download and extract the published DELTA dataset from https://doi.org/10.6084/m9.figshare.32358771, including metadata.csv.

```bash
python prepare_cache.py --dataset /path/to/DELTA_Dataset --cache cache
python perceiver/train.py --cache cache
```

Training requires a CUDA GPU and starts a new run in `perceiver/runs`. The five images and 32 uniformly sampled video frames are jointly input into the model. No augmentation is used. `perceiver/protocol.json` records architecture, optimization and selection settings. The retained original experiment is in `reported_results`; these files are not overwritten by training.

`original_train_native.py` is the exact original training source retained for provenance. `train.py` has only portability changes: a configurable cache path, a separate output folder, and reading the vendor commit from a text file instead of requiring an embedded Git checkout. Model, preprocessing, optimizer and selection logic are unchanged. Exact retraining numbers may depend on hardware and software; the checkpoint and retained predictions document the reported experiment.

The third-party MultiModalityPerceiver implementation comes from https://github.com/fac2003/perceiver-multi-modality-pytorch at commit e63eacd0f822a2d75afd1b525aed7119bf502348. Its original license is retained under `perceiver/vendor/`. The underlying Perceiver paper is Jaegle et al., ICML 2021: https://proceedings.mlr.press/v139/jaegle21a.html.

This addition leaves the existing baseline scripts unchanged. It does not replace historical image/video results or supply a new Swin reproduction claim. All included case identifiers are anonymous DELTA identifiers; no original clinical spreadsheet, patient name, or identity linkage is included.
