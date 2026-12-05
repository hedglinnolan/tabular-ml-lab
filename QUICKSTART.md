# Quick Start Guide

This guide is the terminal install. If you'd rather not use a terminal at all,
the [download in the README](README.md#download) is a double-click install of
the same app.

## Prerequisites

- **uv** (recommended): [Install uv](https://docs.astral.sh/uv/getting-started/installation/) — it downloads its own Python 3.12, so you need no Python of your own
- **Python 3.12**, only without uv — the version CI, the Dockerfile and the setup scripts pin (3.13 works locally but isn't covered by CI)
- Git (for cloning)
- 4GB RAM minimum
- **Optional:** Install and run [Ollama](https://ollama.ai) if you want LLM-powered interpretations.

## How Much Data Can It Handle?

Check this before you install. The binding limit is **column count**, not file
size — reading is fast (a 194 MB, 60,000 × 1,000 matrix parses in ~4.3 s at ~1.3 GB
peak).

- **Up to ~500 columns:** comfortable, any reasonable row count.
- **~500-2,000 columns:** works, but the exploratory pages slow down and start reporting on declared subsets — every cap names itself on the page.
- **Above ~2,000 columns:** you get a warning, not a refusal. Nothing hangs — the pairwise work is budgeted, so the exploratory pages report on the 1,000 highest-variance columns and say so — but you trade completeness for the run. Subset to the features you intend to model before uploading.

The "4GB RAM minimum" above is also your data ceiling. Uploads are admitted by
measuring the parsed frame against free memory, budgeting ~32 bytes per cell for
numbers — text and categorical columns cost several times that and are measured,
not assumed — so 4 GB admits numeric frames on the order of a hundred million
cells, less the few hundred megabytes the app itself occupies. A loaded frame
costs roughly 6.6-7.2× the size of its CSV. Files over 1,500 MB are refused
without being parsed.

Longer version in the [README](README.md#how-much-data-can-it-handle); server-side
limits in [UNIVERSITY_DEPLOYMENT.md](UNIVERSITY_DEPLOYMENT.md#hardware).

## Windows (PowerShell)

### From Fresh Clone

```powershell
# 1. Install uv (one-time): irm https://astral.sh/uv/install.ps1 | iex

# 2. Clone the repository (if not already cloned)
# git clone https://github.com/hedglinnolan/tabular-ml-lab.git
# cd tabular-ml-lab

# 3. First time setup (creates .venv, installs deps via uv)
.\setup.ps1

# 4. Run smoke check (optional but recommended)
uv run python scripts/smoke_check.py

# 5. Run the app
.\run.ps1
```

**Or minimal:**
```powershell
.\setup.ps1
.\run.ps1
```

## macOS/Linux (bash/zsh)

### From Fresh Clone

```bash
# 1. Install uv (one-time): curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Clone the repository (if not already cloned)
# git clone https://github.com/hedglinnolan/tabular-ml-lab.git
# cd tabular-ml-lab

# 3. Make scripts executable (first time)
chmod +x setup.sh run.sh

# 4. First time setup (creates .venv, installs deps via uv)
./setup.sh

# 5. Run smoke check (optional but recommended)
uv run python scripts/smoke_check.py

# 6. Run the app
./run.sh
```

**Or minimal:**
```bash
chmod +x setup.sh run.sh
./setup.sh
./run.sh
```

## Branch Information

**Current branch:** Check with `git branch --show-current`

**To switch to feature branch (if needed):**
```bash
git checkout <branch-name>
```

## Smoke Check

Run before starting the app to verify dependencies and core functionality:

```bash
# Windows
python scripts/smoke_check.py

# macOS/Linux
python3 scripts/smoke_check.py
```

This exercises module imports (ml/*, models/*, utils/*) and core workflow
functions without starting the UI.

## Common Errors & Fixes

### Error: "uv not found"
**Fix:** Install uv first — see [uv installation](https://docs.astral.sh/uv/getting-started/installation/).

### Error: "streamlit: command not found"
**Fix:** Run via uv (uses .venv automatically)
```bash
uv run streamlit run app.py
```

### Error: "No module named 'torch'"
**Fix:** Reinstall dependencies
```bash
uv pip install -r requirements.txt
```

### Error: "No module named 'sklearn'"
**Fix:** Reinstall dependencies
```bash
uv pip install -r requirements.txt
```

### Error: "numpy version incompatible"
**Fix:** Upgrade numpy
```bash
uv pip install --upgrade "numpy>=1.24.0"
```

### Error: "shap not found" (when using SHAP features)
**Fix:** SHAP is part of `requirements.txt`, so reinstall dependencies
```bash
uv pip install -r requirements.txt
```

### LLM / Ollama interpretations not working
**Symptom:** "Interpret these results using an LLM" shows setup instructions or an error.  
**Fix:**
1. Install [Ollama](https://ollama.ai).
2. Run `ollama serve` in a terminal (and keep it running).
3. Pull a model appropriate for your hardware:
   - 8 GB RAM: `ollama pull qwen3.5:1.5b`
   - 16 GB RAM: `ollama pull qwen3.5:9b` (app default)
   - 32 GB+ / GPU: `ollama pull qwen3.5:32b`
4. Change the model in the sidebar under LLM Settings if needed.

The app works fully without Ollama; this only affects the optional LLM interpretation feature. See [README](README.md#-optional-ai-interpretation) for more detail on model selection.

### Error: `uv pip install` fails — "llvmlite" build error
**Cause:** Older versions of `llvmlite` (used by numba/SHAP) required Python &lt;3.10. This is resolved in current versions.  
**Fix:** Ensure you have Python 3.12 (or let uv supply it) and upgrade pip/uv, then recreate the environment:
```bash
rm -rf .venv && ./setup.sh   # macOS/Linux
# Windows: Remove-Item -Recurse -Force .venv; .\setup.ps1
```

### Error: "Port 8501 already in use"
**Fix:** Use a different port
```bash
streamlit run app.py --server.port 8502
```

### Error: Import errors for ml/* or models/*
**Fix:** Ensure you're in the repo root directory
```bash
# Verify you're in the right directory
pwd  # Should show: .../tabular-ml-lab

# Check that directories exist
ls ml/ models/ utils/
```

## 5-Minute Smoke Test Checklist

### Test 1: Linear Regression with Outliers

1. **Upload & Audit Page**
   - Open "Need a practice dataset instead?", choose "Linear Regression with Outliers"
   - Click "Add Built-in Dataset"
   - **Expected:** Dataset preview shows 500 rows, 3 columns (feature_1, feature_2, target)
   - Select "target" as target variable
   - Select "feature_1" and "feature_2" as features
   - **Expected:** Task type auto-detects as "Regression"

2. **EDA Page**
   - **Expected:** Summary statistics table, target distribution histogram, correlation heatmap
   - **Expected:** Scatter plots showing target vs features

3. **Preprocess Page**
   - Click "Build Pipelines"
   - **Expected:** Pipeline recipe displayed, transformation preview shows numeric features

4. **Train & Compare Page**
   - Click "Prepare Splits"
   - Select: Neural Network, Random Forest, GLM (OLS), GLM (Huber)
   - Click "Train Models"
   - **Expected:** All models train successfully
   - **Expected:** The performance table ranks the models on cross-validated RMSE (the Neural Network is listed as not cross-validated)
   - **Expected:** Huber GLM should have competitive/better RMSE than OLS (due to outliers)
   - Under "Models to report in the paper", pick one or more models and click "Record the marks and open the test set"
   - **Expected:** Test-set metrics with 95% intervals for the marked models only

5. **Explainability Page**
   - Tick "Permutation Importance" and "Partial Dependence", then click "Run Selected Analyses"
   - **Expected:** Feature importance bars for each model
   - **Expected:** Partial dependence plots

6. **Report Export Page**
   - **Expected:** Markdown report displayed
   - Click "Download Complete Package (ZIP)"
   - **Expected:** ZIP downloads with report.md, metrics.csv, manifest.json and a plots/ folder, plus predictions/ and models/ folders when those export options are ticked, and manuscript.tex once you have clicked "Compile Draft from Workflow"

### Test 2: Nonlinear Regression

1. **Upload & Audit Page**
   - Select "Nonlinear Regression" dataset
   - Generate and configure (target + 3 features)
   - **Expected:** Task type: Regression

2. **Train & Compare Page**
   - Train all models
   - **Expected:** RF and NN should outperform GLM (lower RMSE) due to nonlinearity

### Test 3: Imbalanced Classification

1. **Upload & Audit Page**
   - Select "Imbalanced Classification" dataset
   - Generate and configure
   - **Expected:** Task type auto-detects as "Classification"

2. **EDA Page**
   - **Expected:** Class balance chart shows ~80% class 0, ~20% class 1

3. **Train & Compare Page**
   - **Expected:** Huber GLM is not offered (regression only)
   - Train: Random Forest, GLM (Logistic)
   - **Expected:** Models are ranked on cross-validated AUC, with calibration slope, calibration-in-the-large, F1 and accuracy beside it
   - **Expected:** AUC more informative than accuracy (due to imbalance)

4. **Explainability Page**
   - Calculate importance and partial dependence
   - **Expected:** Works correctly for classification models

## Expected Page Behaviors

### Upload & Audit Page
- Dataset preview table
- Data audit summary (missing values, duplicates, etc.)
- Target/feature selection dropdowns
- Task type selection (auto-detect with override)
- Built-in dataset dropdown

### EDA Page
- Summary statistics table
- Target distribution (histogram + box plot)
- Correlation heatmap
- Target vs feature plots (scatter for numeric, box for categorical)
- Class balance (if classification)

### Preprocess Page
- Numeric preprocessing options (imputation, scaling, log transform)
- Categorical preprocessing options (imputation, encoding)
- Pipeline recipe display
- Transformation preview (before/after)

### Train & Compare Page
- Split configuration sliders (train/val %; the test % is fixed by the test set sealed on Upload & Audit)
- Cross-validation toggle (on by default)
- Model selection checkboxes
- Hyperparameter expanders
- Training progress bars
- Performance table on cross-validation (or the validation set), a validity matrix, and the coach summary
- "Models to report in the paper" and the button that opens the test set for those models only
- Learning curves (for NN)
- Predictions vs Actual plots
- Residual plots (regression) or Confusion matrix (classification)

### Explainability Page
- Analysis checkboxes (Permutation Importance, SHAP Values, Partial Dependence) and a "Run Selected Analyses" button
- Feature importance bar charts
- Partial dependence plots

### Report Export Page
- Generated markdown report preview
- Download buttons (Complete Package ZIP, Report, Metrics, Manuscript, PDF)
- ZIP includes: report.md, metrics.csv, manifest.json, plots/, and predictions/ and models/ when ticked

## Time Estimate

- **Setup:** 2-3 minutes (venv + dependencies)
- **Smoke check:** 10 seconds
- **Smoke test:** 5 minutes (3 scenarios × ~1.5 min each)

**Total:** ~8 minutes from clone to verified working app
