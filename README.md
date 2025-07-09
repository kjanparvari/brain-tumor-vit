# Brain Tumor MRI Classification with ViT

This project trains and runs a Vision Transformer classifier for brain tumor MRI images. It supports the common four-class dataset layout for glioma, meningioma, no tumor, and pituitary tumor images, while keeping results text-only for clean reports and reproducible logs.

## Project Structure

| Path | Purpose |
| --- | --- |
| `brain_tumor_vit/` | Python package with training, evaluation, prediction, cleanup, reporting, and CLI modules. |
| `train.py` | Compatibility wrapper for `python -m brain_tumor_vit train`. |
| `test.py` | Compatibility wrapper for `python -m brain_tumor_vit predict`. |
| `cleanup.py` | Compatibility wrapper for `python -m brain_tumor_vit cleanup`. |
| `debug.py` | Environment and dataset diagnostic wrapper. |
| `transformer.py` | Compatibility import for `TumorClassifierViT`. |
| `tests/` | Lightweight tests for CLI parsing, text reporting, and duplicate cleanup. |

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Prepare your dataset with this directory layout:

```text
data/
  Training/
    glioma/
    meningioma/
    notumor/
    pituitary/
  Testing/
    glioma/
    meningioma/
    notumor/
    pituitary/
```

A compatible public dataset is the Brain Tumor MRI Dataset on Kaggle: `masoudnickparvar/brain-tumor-mri-dataset`.

## CLI Usage

| Task | Command |
| --- | --- |
| Train | `python -m brain_tumor_vit train --data-dir data --epochs 100 --batch-size 32` |
| Evaluate | `python -m brain_tumor_vit evaluate --data-dir data --checkpoint best_model.pth` |
| Predict | `python -m brain_tumor_vit predict --image path/to/image.jpg --checkpoint best_model.pth` |
| Cleanup dry run | `python -m brain_tumor_vit cleanup --data-dir data --dry-run` |
| Diagnose setup | `python -m brain_tumor_vit diagnose --data-dir data` |

The top-level wrappers still work:

```bash
python train.py --data-dir data
python test.py --image path/to/image.jpg
python cleanup.py --data-dir data --dry-run
python debug.py --data-dir data
```

## Text Reports

Training writes text and tabular outputs only.

| File | Contents |
| --- | --- |
| `best_model.pth` | Best validation checkpoint, saved as a PyTorch state dict. |
| `reports/training_metrics.csv` | Epoch, elapsed time, loss, and accuracy values. |
| `reports/training_summary.md` | Class table, best epoch, best validation accuracy, epoch metrics, and final confusion matrix table. |
| `reports/evaluation_summary.md` | Evaluation loss, accuracy, and confusion matrix table. |

Prediction prints a confidence table to the terminal. It can also write a Markdown or CSV table:

```bash
python -m brain_tumor_vit predict \
  --image data/Testing/pituitary/Te-pi_0018.jpg \
  --checkpoint best_model.pth \
  --output reports/prediction.md
```

Example prediction report:

| Rank | Class | Confidence |
| --- | --- | --- |
| 1 | pituitary | 97.42% |
| 2 | meningioma | 1.44% |
| 3 | glioma | 0.82% |
| 4 | notumor | 0.32% |

## Historical Baseline

The original experiment reported this headline result:

| Metric | Value |
| --- | --- |
| Validation accuracy | 95.58% |
| Model | Vision Transformer |
| Classes | glioma, meningioma, notumor, pituitary |

New runs should be compared through the generated CSV and Markdown reports rather than image plots.

## Development Checks

```bash
python3 -m py_compile $(find . -name '*.py' -not -path './venv/*')
python3 -m unittest discover tests
```

