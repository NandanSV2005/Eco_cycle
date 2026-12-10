# EcoCycle Waste Classifier Evaluation & Benchmark

This directory contains the reproducible offline benchmark suite for EcoCycle's waste classification pipeline (`LocalCLIPWasteClassifier` using MobileCLIP2-S0 ONNX).

## Directory Structure

```text
backend/eval/
├── README.md
├── prepare_eval_data.py   # Downloads TrashNet + Food-101 subsets and builds train/val/test splits
├── evaluate.py            # Runs evaluation, prints P/R/F1, saves confusion_matrix.png & top-20 errors
├── custom_photos/         # Drop your own labelled phone photos here: custom_photos/<Category>/*.jpg
└── eval_data/             # Generated dataset splits (gitignored)
    ├── train/<Category>/*.jpg
    ├── val/<Category>/*.jpg
    └── test/<Category>/*.jpg
```

Canonical 8 categories:
`Organic`, `Plastic`, `Paper`, `Glass`, `Metal`, `E-Waste`, `Hazardous`, `Other`

## Adding Your Own Phone Photos

1. Create a folder under `backend/eval/custom_photos/<Category>/` (using one of the 8 exact category names above, e.g. `backend/eval/custom_photos/E-Waste/` or `backend/eval/custom_photos/Hazardous/`).
2. Drop `.jpg`, `.jpeg`, `.png`, or `.webp` photos taken on your phone into that folder.
3. Re-run `python eval/prepare_eval_data.py` from `backend/` to include your photos in the stratified `train`/`val`/`test` splits.

## Running Benchmark Evaluation

```powershell
cd backend
python eval/prepare_eval_data.py
python eval/evaluate.py --split test --cv
```

## Regenerating & Comparing Text Embeddings

To regenerate `backend/app/models_ml/clip_text_embeddings.npy` from `backend/ml/clip_prompts.json` and compare old vs. new embeddings on the test split:

```powershell
cd backend
pip install -r requirements-ml.txt
Copy-Item app/models_ml/clip_text_embeddings.npy app/models_ml/clip_text_embeddings_old.npy
python ml/export_text_embeddings.py
python eval/evaluate.py --split test --text-embeddings app/models_ml/clip_text_embeddings_old.npy --tag old_embeddings
python eval/evaluate.py --split test --text-embeddings app/models_ml/clip_text_embeddings.npy --tag new_embeddings
```

