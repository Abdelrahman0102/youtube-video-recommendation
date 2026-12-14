# Short-Video Recommendation System with Apache Spark

Big Data course project. We build a system that recommends, for each user, the short videos
they are most likely to click, using PySpark and the KuaiRand dataset.

**Live dashboard:** https://short-video-recommendation.streamlit.app

## Phase Status

| Phase | Deliverable | Status |
|---|---|---|
| 1. Data collection | `notebooks/01_data_collection.ipynb`, `docs/proposal.md` | Done |
| 2. Cleaning and Spark transformations | `notebooks/02_data_cleaning.ipynb`, `notebooks/03_spark_transformations.ipynb` | Done |
| 3. EDA and model | `notebooks/04_eda.ipynb`, `notebooks/05_recommendation_model.ipynb` | Done |
| 4. Dashboard | `notebooks/06_dashboard_data.ipynb`, `dashboard/app.py` | Done |
| 5. Report and presentation | `docs/Final_Report.pdf`, `docs/Final_Presentation.pptx` | Done |

## Results (Phase 3)

Target: predict whether a user clicks a video (`is_click`). Time-based split: warm-up April 9 to 14,
training April 15 to May 1, test May 2 to 8. Every feature uses only events that happened before
the impression (point-in-time features with Spark Window functions).

| Model | AUC (test) | NDCG@10 (test) | AUC (random videos) |
|---|---|---|---|
| Popularity (baseline) | 0.673 | 0.840 | 0.545 |
| ALS (collaborative filtering) | 0.578 | 0.818 | 0.550 |
| Logistic Regression | 0.757 | 0.838 | 0.700 |
| **Gradient-Boosted Trees** | **0.761** | **0.842** | **0.710** |

GBT accuracy on the test week is 69.0%, compared with 55.1% for always predicting "no click".
Details are in `notebooks/05_recommendation_model.ipynb`.

## Project Structure

```
├── data/                         (not in Git, see "Download the data")
│   ├── raw/                      original CSV files
│   └── processed/                Parquet files produced by the notebooks
├── notebooks/
│   ├── project_utils.py          Spark setup and save helper
│   ├── 01_data_collection.ipynb  load the CSV files, checks, save as Parquet
│   ├── 02_data_cleaning.ipynb    clean users, videos and interactions
│   ├── 03_spark_transformations.ipynb  filter, groupBy, join, Spark SQL, Window
│   ├── 04_eda.ipynb              charts and findings
│   ├── 05_recommendation_model.ipynb   ALS, Logistic Regression, GBT, evaluation
│   ├── 06_dashboard_data.ipynb   small Spark-aggregated tables for the dashboard
│   └── legacy/                   first exploration notebooks
├── dashboard/
│   └── app.py                    Streamlit dashboard (Phase 4)
├── .streamlit/config.toml        dashboard theme
├── docs/
│   ├── proposal.md               project proposal
│   ├── Final_Report.docx / .pdf  final report (10 pages)
│   ├── Final_Presentation.pptx   final presentation (12 slides)
│   └── figures/                  charts saved by the notebooks
└── requirements.txt
```

## Requirements

- Python 3.11 or newer (tested on 3.13)
- Java 17 or 21 (needed by Spark)
- About 500 MB of free disk space

## Setup

### 1. Install the libraries

```powershell
python -m venv .venv
```

```powershell
.venv\Scripts\activate
```

```powershell
pip install -r requirements.txt
```

### 2. Download the data (47 MB)

```powershell
Invoke-WebRequest "https://zenodo.org/records/10439422/files/KuaiRand-Pure.tar.gz?download=1" -OutFile KuaiRand-Pure.tar.gz
```

```powershell
tar -xzf KuaiRand-Pure.tar.gz
```

```powershell
New-Item -ItemType Directory -Force data\raw
```

```powershell
Move-Item KuaiRand-Pure\data\*.csv data\raw\
```

### 3. Run the notebooks in order

Open the `notebooks` folder in Jupyter or VS Code and run the notebooks in order (01 to 06).
Each notebook saves its output to `data/processed`, and the next one reads it.

### 4. Start the dashboard

The dashboard is online at https://short-video-recommendation.streamlit.app (Streamlit Community
Cloud; it may take a minute to wake up after a few quiet days). To run it locally, from the project root:

```powershell
streamlit run dashboard/app.py
```

It opens at http://localhost:8501. The dashboard has six pages: Overview, Videos, Users,
Model performance, Recommendations and Key findings, with filters for date, feed, app tab,
user activity, video length, upload type and user.

Use the **Dark mode** switch in the sidebar to change the theme. Charts are interactive: hover for
values, click a legend item to highlight one series, and drag on the daily charts to zoom (double-click
to reset).

## Notes for Windows

- **Computer name with `_`:** Spark rejects it. `project_utils.py` fixes this automatically.
- **No `winutils.exe` needed:** Parquet files are saved with `pyarrow` instead of `df.write`.

## Data Source

KuaiRand-Pure, license CC BY-SA 4.0
https://kuairand.com/

Gao, C. et al. (2022). KuaiRand: An Unbiased Sequential Recommendation Dataset with Randomly Exposed Videos. CIKM '22.
https://doi.org/10.1145/3511808.3557624
