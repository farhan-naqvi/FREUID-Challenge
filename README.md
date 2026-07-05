# FREUID Challenge 2026 Local ML Project

Local project scaffold for the Kaggle competition **The FREUID Challenge 2026 - IJCAI-ECAI**.

The competition dataset is not included in this repository. It is large, governed by Kaggle competition rules, and must not be committed, re-uploaded, or redistributed.

## Project Layout

```text
configs/              Small config files
  paths.yaml          Relative local paths used by scripts
  baseline.json       Baseline training and submission settings
data/
  raw/                Manually downloaded Kaggle zip goes here
  extracted/          Extracted competition files go here
notebooks/            Local exploratory notebooks
scripts/              Command-line utilities
src/                  Reusable Python package code
outputs/
  models/             Trained local models, ignored by Git
  submissions/        Generated submission.csv files, ignored by Git
logs/                 Local logs, ignored by Git
```

Expected local structure:

```text
FREUID-Challenge/
  configs/
    paths.yaml
    baseline.json
  data/
    raw/
    extracted/
  logs/
  notebooks/
  outputs/
    models/
    submissions/
  scripts/
  src/
    data/
    features/
    inference/
    models/
    training/
    utils/
```

## Setup

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks script activation, use:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Check your local environment:

```powershell
python scripts/check_environment.py
```

This prints Python version, current working directory, project root, configured paths, data directory availability, disk usage, and installed versions of `pandas`, `numpy`, `sklearn`, and `torch` if available.

## GPU Setup

Use the Python 3.12 virtual environment for GPU training, not Python 3.14:

```powershell
.\.venv\Scripts\activate
python --version
```

Verify CUDA:

```powershell
python scripts/check_gpu.py
```

If `torch` shows `+cpu`, GPU acceleration is not being used. A CUDA build should look like `+cu126`, and `torch.cuda.is_available()` should print `True`.

RTX 4050-safe first-run defaults are in `configs/model_image_baseline.yaml`:

```text
image_size: 320
batch_size: 4
num_workers: 0
mixed_precision: true
```

`num_workers: 0` is intentional for Windows stability. Mixed precision is enabled automatically when CUDA is available.

## Path Configuration

Project paths live in:

```text
configs/paths.yaml
```

All paths are relative to the project root by default. Avoid adding absolute machine-specific paths to config files.

## Add the Dataset

Place the manually downloaded Kaggle competition zip in:

```text
data/raw/
```

Example:

```text
data/raw/the-freuid-challenge-2026-ijcai-ecai.zip
```

Do not commit this file. The `.gitignore` is configured to exclude raw data, extracted data, outputs, checkpoints, logs, and other large artifacts.

## Extract the Dataset

Before extracting, inspect the zip contents without writing files:

```powershell
python scripts/extract_dataset.py --list-only
```

Extract into `data/extracted/`:

```powershell
python scripts/extract_dataset.py
```

The script searches `data/raw/` for `.zip` files. If exactly one zip exists, it uses that file. If multiple zip files exist, pass the intended archive explicitly:

```powershell
python scripts/extract_dataset.py --zip-path data/raw/the-freuid-challenge-2026-ijcai-ecai.zip
```

If `data/extracted/` already contains files, the script refuses to overwrite silently. Use `--force` only when you intentionally want to extract over the existing folder:

```powershell
python scripts/extract_dataset.py --force
```

The script extracts in place and does not duplicate, upload, or redistribute the dataset.

## Inspect the Data

After extraction, run:

```powershell
python scripts/inspect_data.py --data-dir data/extracted
```

This recursively scans the extracted folder, prints a sorted sample table of files, summarizes common file types, reads only small CSV/Parquet samples, counts images by extension, and writes:

```text
outputs/data_inspection_report.md
```

To include image dimensions for up to 20 sampled images:

```powershell
python scripts/inspect_data.py --data-dir data/extracted --image-dims
```

The inspector is designed for large local datasets and does not load full CSV files unless you explicitly pass `--full`.

Run dataset discovery to infer train labels, test images, sample submission, and metadata files:

```powershell
python -m src.data.dataset_discovery
```

For the FREUID image dataset specifically, run:

```powershell
python scripts/discover_freuid_data.py
```

You can also run discovery through the baseline entrypoint:

```powershell
python scripts/run_baseline.py --discover-only
```

For a beginner-friendly notebook workflow, open:

```text
notebooks/01_data_exploration.ipynb
```

If you do not want to use Jupyter, generate a lightweight Markdown summary instead:

```powershell
python scripts/create_exploration_summary.py
```

This writes:

```text
outputs/data_exploration_notes.md
```

## Train a Baseline

The practical baseline is a PyTorch image classifier that uses `train_labels.csv`, reads JPEGs lazily from disk, and writes a submission matching `sample_submission.csv` exactly.

Start with a tiny debug run:

```powershell
python scripts/train_image_baseline.py --debug --sample-size 1000 --epochs 1
```

Train the full baseline:

```powershell
python scripts/train_image_baseline.py --epochs 3 --batch-size 8
```

Generate the submission CSV:

```powershell
python scripts/predict_image_baseline.py --output-path outputs/submissions/submission_image_scores.csv --score-mode probability
```

For this competition, Kaggle expects higher `label` values to mean higher fraud likelihood. Prefer continuous score/probability submissions over hard `0/1` labels.

To create and audit a probability submission in one command:

```powershell
python scripts/make_probability_submission.py
```

This writes:

```text
outputs/submissions/submission_probability.csv
```

Outputs:

```text
outputs/models/image_baseline.pt
outputs/models/label_mapping.json
outputs/image_baseline_metrics.json
outputs/submissions/submission_image_baseline.csv
```

Do not commit datasets, checkpoints, metrics, outputs, generated submissions, or other large artifacts. These paths are ignored by Git on purpose.

## Train a Strong GPU Image Model

For a stronger local baseline on the RTX 4050, use the `timm`-based binary probability model. It predicts one logit per image, trains with `BCEWithLogitsLoss`, and writes `p(label=1 fraudulent/attack)` as a float score in `[0, 1]`.

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

The default config is:

```text
configs/model_strong.yaml
```

It starts with RTX 4050-safe settings:

```text
model_name: convnext_tiny
image_size: 320
batch_size: 4
num_workers: 0
use_amp: true
missing_strategy: train_prior
```

Run a small smoke train first:

```powershell
python scripts/train_strong_image_model.py --sample-size 1000 --epochs 1 --batch-size 4 --image-size 320 --grad-accum-steps 4
```

By default, `--sample-size` uses `--sample-mode stratified`, which preserves the label ratio while deliberately keeping rare `is_digital/type` groups represented. For debugging only, you can also choose:

```powershell
python scripts/train_strong_image_model.py --sample-size 5000 --sample-mode random --epochs 1
python scripts/train_strong_image_model.py --sample-size 5000 --sample-mode head --epochs 1
```

Training prints full, sampled, train, and validation distributions, and saves split IDs to:

```text
outputs/splits/sampled_ids.csv
outputs/splits/train_ids.csv
outputs/splits/validation_ids.csv
```

Then train the stronger baseline:

```powershell
python scripts/train_strong_image_model.py --epochs 10 --batch-size 4 --grad-accum-steps 4 --image-size 320 --model-name convnext_tiny
```

The strong trainer uses a two-stage schedule by default:

```text
Stage A: freeze backbone for 1 epoch and train the classifier head at lr=1e-4
Stage B: unfreeze backbone and fine-tune with lr=3e-5
```

It also uses warmup plus cosine decay:

```powershell
python scripts/train_strong_image_model.py --warmup-epochs 1 --scheduler cosine
```

Useful stability overrides:

```powershell
python scripts/train_strong_image_model.py --learning-rate 0.00003 --head-learning-rate 0.0001 --freeze-backbone-epochs 1
```

Other supported model names are:

```text
efficientnet_b3
swin_tiny_patch4_window7_224
resnet18 fallback if timm is unavailable
```

Training writes:

```text
outputs/models/best_model.pt
outputs/models/last_model.pt
outputs/models/label_mapping.json
outputs/strong_model_metrics.json
outputs/validation_predictions.csv
outputs/strong_training_history.csv
```

Generate and audit the strong probability submission:

```powershell
python scripts/predict_strong_image_model.py --output-path outputs/submissions/submission_strong.csv --missing-strategy train_prior
```

Because this local dataset has many `sample_submission.csv` rows without matching local `public_test` images, the prediction script uses the training fraud prior for missing-image rows by default. It never uses `0.0` for missing images unless you explicitly request a constant fallback:

```powershell
python scripts/predict_strong_image_model.py --missing-strategy constant --fallback-score 0.5 --output-path outputs/submissions/submission_strong_constant.csv
```

Do not submit automatically. Audit the CSV first and only use Kaggle after confirming it contains float probabilities, preserves `sample_submission.csv` row order, and has exactly:

```text
id,label
```

## Submit to Kaggle

Install the Kaggle CLI:

```powershell
python -m pip install kaggle
```

Authenticate with the Kaggle CLI:

```powershell
python -m kaggle auth login
```

If you prefer the classic API-token file workflow, download your Kaggle API token from your Kaggle account settings. On Windows, place `kaggle.json` here:

```text
%USERPROFILE%\.kaggle\kaggle.json
```

Some newer Kaggle CLI versions may instead create/use `%USERPROFILE%\.kaggle\access_token`. Follow the message printed by `python scripts/check_kaggle_auth.py`.

Do not place `kaggle.json`, `access_token`, or any Kaggle credential in this repository. Credentials are ignored by Git defensively.

Check that the CLI is installed and authenticated:

```powershell
python scripts/check_kaggle_auth.py
```

Submit a CSV:

```powershell
python scripts/submit_to_kaggle.py --submission-path outputs/submissions/submission_image_baseline.csv --message "image baseline"
```

If you omit `--submission-path`, the helper defaults to `outputs/submissions/submission_baseline.csv` when it exists. Add `--yes` to skip the confirmation prompt:

```powershell
python scripts/submit_to_kaggle.py --submission-path outputs/submissions/submission_image_baseline.csv --message "image baseline" --yes
```

### Older Lightweight Baseline

This repository also includes a simple image-feature baseline using Pillow, NumPy, pandas, and scikit-learn. It is intentionally lightweight and meant as a sanity-check model, not the final fraud detector.

Run the end-to-end baseline after extraction:

```powershell
python scripts/run_baseline.py
```

By default this trains on a capped sample of up to 5,000 labeled images for speed and memory safety, saves metrics, then generates a baseline submission. To change the cap:

```powershell
python scripts/run_baseline.py --max-train-samples 10000
```

Outputs:

```text
outputs/models/baseline_image_logreg.joblib
outputs/baseline_metrics.json
outputs/submissions/submission_baseline.csv
```

For this extracted dataset, `sample_submission.csv` contains more IDs than the locally available `public_test/public_test` images. The baseline predicts rows with available local images and fills missing local images with the training majority class so the submission keeps the required sample-submission shape.

The submission file to upload is:

```text
outputs/submissions/submission_baseline.csv
```

Older direct training command:

```powershell
python scripts/train_baseline.py --config configs/baseline.json
```

The baseline looks for labeled training data using common Kaggle patterns:

- image folders under `train/<class_name>/...`
- or a CSV containing an image path column and a label column

It writes a local model to `outputs/models/`, which is ignored by Git.

## Generate a Submission

After training:

```powershell
python scripts/make_submission.py --config configs/baseline.json
```

The script writes:

```text
outputs/submissions/submission.csv
```

Check the competition's sample submission file after extraction and adjust column names in `configs/baseline.json` if needed.

## Notes

- Keep all competition data under `data/`.
- Keep trained models, checkpoints, and predictions under `outputs/`.
- Never commit the dataset, extracted files, model checkpoints, or generated submissions.
- Prefer small, inspectable scripts until the dataset schema and submission format are fully understood.
