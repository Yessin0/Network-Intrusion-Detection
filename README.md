# Network Intrusion Detection on UNSW-NB15

Machine Learning 1 capstone project, Tek-Up (Semester 7, 2026-2027).

An end-to-end machine learning pipeline that classifies network flows as **normal** or **attack**, from raw data to a served model: exploratory analysis, preprocessing, supervised and unsupervised modeling, interpretation, a FastAPI prediction service and a React interface.

## Team

| Member | Responsibilities |
|--------|------------------|
| Yessin | [e.g. data, preprocessing, modeling, api] |
| Rayen | [e.g. data, preprocessing, modeling, frontend] |

Instructor: Haythem Ghazouani.

## Problem

- **Task:** binary classification of `label` (0 = normal, 1 = attack). A 10-class extension on `attack_cat` is optional.
- **Why it matters:** missing an intrusion is costly, and false alarms waste analyst time, so we do not rely on accuracy alone.
- **Primary metric:** F1-score on the attack class, with ROC-AUC and attack recall as secondary metrics.

## Dataset

- **Name:** UNSW-NB15 (UNSW Canberra Cyber Range Lab).
- **Source:** Kaggle copy (`mrwellsdavid/unsw-nb15`). Original reference: Moustafa, N. and Slay, J., "UNSW-NB15: a comprehensive data set for network intrusion detection systems", MilCIS 2015.
- **Files used:** `UNSW_NB15_training-set.csv` (82,332 flows) and `UNSW_NB15_testing-set.csv` (175,341 flows), merged into 257,673 flows and re-split by us.
- **Features:** about 40 flow-level features (durations, packet and byte counts, rates, TTL, TCP timing, connection counters) and three categorical features (`proto`, `service`, `state`).
- **Excluded from features:** `id` (identifier) and `attack_cat` (it leaks the target).
- **Class balance:** in the raw merged data attacks outnumber normal traffic almost 2:1 (164,673 attack vs. 93,000 normal), and the two official files have different class mixes (55% vs. 68% attack). About 37% of the rows are exact duplicates.
- **After cleaning:** 154,098 flows, 85,722 normal (55.6%) and 68,376 attack (44.4%). Attack families are imbalanced: Exploits 25,825, Fuzzers 19,408, Reconnaissance 8,664, Generic 7,326, DoS 4,304, Shellcode 1,451, Analysis 810, Backdoor 425, Worms 163.

### Data cleaning

| Step | Rows | Normal | Attack |
|------|------|--------|--------|
| Merged raw files | 257,673 | 93,000 | 164,673 |
| After removing exact duplicates and rows with conflicting labels | 154,098 | 85,722 | 68,376 |

- **Duplicates:** rows with identical features and label (ignoring `id` and `attack_cat`) are kept once. They would otherwise land in both train and test and inflate scores.
- **Conflicting labels:** 414 rows had identical features but different labels, so they were removed.
- **Limitation:** some flows appear under different `attack_cat` values with identical features, so the attack family is ambiguous for those. This does not affect the binary task.

> The raw data is not stored in Git. It is versioned with DVC (see [Data](#data)).

## Methodology

1. **Problem framing and EDA:** distributions, skew and outliers, correlations, class balance.
2. **Cleaning:** merge the training and testing files, remove duplicates and conflicting rows (see above).
3. **Preprocessing:** `log1p` on skewed numeric features, `StandardScaler`, `OneHotEncoder` for categoricals, all inside a scikit-learn `Pipeline` with `ColumnTransformer` to prevent leakage.
4. **Splitting:** stratified train/test split with `random_state=42`. The test set keeps its natural class distribution.
5. **Class balancing (experiment):** K-means-based undersampling of one class, applied to the **training set only**. Compared against training on the full cleaned data. The target class and size are still to be confirmed.
6. **Feature engineering:** `bytes_ratio`, `pkts_ratio`, `bytes_per_pkt` and `ttl_diff` (to be validated).
7. **Baseline models (4):** Logistic Regression, KNN, Random Forest, XGBoost or LightGBM, compared with stratified 5-fold cross-validation.
8. **Tuning:** `RandomizedSearchCV` then `GridSearchCV` on the best two models.
9. **Interpretation:** feature importances, permutation importance, partial dependence plots.
10. **Unsupervised extension (2):** PCA for visualization and K-means or DBSCAN for structure and anomaly analysis.

## Results

Filled in as the project progresses.

| Model | CV F1 (mean ± std) | Test F1 | Test ROC-AUC | Train time (s) |
|-------|--------------------|---------|--------------|----------------|
| Logistic Regression | | | | |
| KNN | | | | |
| Random Forest | | | | |
| XGBoost / LightGBM | | | | |

## Repository structure

Based on the Cookiecutter Data Science template, with two extra folders for the service and the interface.

```
.
├── README.md
├── requirements.txt
├── Makefile
├── data/
│   ├── raw/              # original files, tracked by DVC, never edited
│   ├── interim/
│   ├── processed/
│   └── external/
├── notebooks/            # exploration and the final end-to-end notebook
├── src/                  # reusable code: loading, features, training, prediction
├── models/               # trained pipelines (tracked by DVC)
├── reports/
│   └── figures/
├── api/                  # FastAPI service
├── frontend/             # React interface
└── dvc.yaml              # reproducible pipeline stages (optional)
```

## Getting started

### 1. Environment

```bash
git clone <repo-url>
cd <repo-name>
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Data

```bash
dvc pull                         # if a DVC remote (e.g. DagsHub) is configured
```

Otherwise download the dataset from Kaggle and place the CSV files in `data/raw/`.

### 3. Run the notebook

Open the final notebook in `notebooks/` and use **Restart Kernel and Run All**. It runs top to bottom with `random_state=42`.

### 4. Track experiments (MLflow)

```bash
mlflow ui                        # then open http://127.0.0.1:5000
```

Each training run logs its parameters, metrics and training time.

### 5. Start the API

```bash
uvicorn api.main:app --reload
```

- Interactive docs: `http://127.0.0.1:8000/docs`
- `GET /health`: service status.
- `POST /predict`: takes the flow features as JSON and returns the predicted label and attack probability.

### 6. Start the interface

```bash
cd frontend
npm install
npm run dev
```

The interface sends requests to the API. CORS must allow the dev server origin.

## Tools

| Tool | Purpose | Status |
|------|---------|--------|
| Python, pandas, NumPy | Data manipulation | Required |
| scikit-learn, XGBoost / LightGBM | Modeling and pipelines | Required |
| FastAPI | Prediction endpoints | Required |
| React | User interface | Required |
| MLflow | Experiment tracking and model comparison | Recommended |
| DVC | Data and model versioning | Recommended |
| DagsHub | Remote for DVC and MLflow | Recommended |
| Git and GitHub | Version control and collaboration | Required |

## Workflow

- `main` is protected. Work on feature branches and open pull requests, reviewed by the other team member.
- Do not commit data or model files, they go through DVC.
- Keep reusable logic in `src/` so notebooks, the API and training scripts share the same code.

## Reproducibility

- All random seeds are set to 42.
- The pipeline is fitted on training data only.
- Dependencies are pinned in `requirements.txt`.

## References

- Moustafa, N. and Slay, J. (2015). UNSW-NB15: a comprehensive data set for network intrusion detection systems. MilCIS.
- scikit-learn, XGBoost, LightGBM, MLflow, DVC, FastAPI and React documentation.
- Course guide: Machine Learning 1 Capstone Project Guide, Tek-Up 2026-2027.

## License

[Add a license, or state that the repository is for coursework only.]
