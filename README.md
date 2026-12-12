# YouTube Recommendation System (PySpark + Streamlit)

A simple, lab-aligned Big Data course project that analyzes **YouTube Trending Videos (US)** with **PySpark DataFrames**, **Spark SQL**, and **Spark MLlib**, then serves interactive recommendations in a **Streamlit** dashboard.

## Dataset Attribution (Ready Kaggle Dataset — No Web Scraping)
- **Source:** [Kaggle — YouTube Trending Video Dataset (`rsrishav/youtube-trending-video-dataset`)](https://www.kaggle.com/datasets/rsrishav/youtube-trending-video-dataset)
- **Files used (inside `data/`):**
  - `data/US_youtube_trending_data.csv`
  - `data/US_category_id.json`

## Project Files
- `Youtube_Recommendation_System.ipynb` — **Single end-to-end notebook** covering data loading, cleaning, Spark Window aggregation, Spark SQL EDA, Lab 6 MLlib Pipeline, Lab 7 model comparison (`LogisticRegression`, `DecisionTree`, `RandomForest`, `GBT` + class weights), Lab 8 `CrossValidator` tuning & `PipelineModel` persistence, TF-IDF + ML hybrid recommendations, and CSV export.
- `dashboard.py` — Lightweight interactive Streamlit + Plotly dashboard reading exported CSVs from `output/`.
- `Report.md` — Concise project report covering problem, dataset, Spark usage, methodology, results, and conclusions.
- `saved_model/` — Persisted Spark MLlib `PipelineModel`.
- `output/` — Exported `videos_clean.csv`, `model_results.csv`, `feature_importance.csv`, and `monthly_trends.csv`.

## Setup & Running Instructions (Windows)
1. **Prerequisites:** Java 17 LTS (`EclipseAdoptium.Temurin.17.JDK`), Windows `hadoop/bin` (`winutils.exe`), and Python 3.12 virtual environment `.venv`.
2. **Install dependencies (already installed in `.venv`):**
   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
3. **Run the complete notebook:**
   ```powershell
   .\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=youtube-recsys Youtube_Recommendation_System.ipynb
   ```
4. **Launch the Streamlit dashboard:**
   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run dashboard.py
   ```

## 3-Minute Live Demo Checklist
1. Walk through `Youtube_Recommendation_System.ipynb`: show Spark cleaning (`try_cast`, `Window`), Spark SQL KPIs, Lab 7 4-model table, and Lab 8 `CrossValidator` + `saved_model/`.
2. Open **Tab 1 (`YouTube Recommender`)** in `dashboard.py`: test **"Similar Videos (Up Next)"**, switch to **"Search by Topic / Keywords"** (`"python"` or `"music"`), and drag the **Hybrid Weight `α` slider** live.
3. Show **Tab 2 (`Exploratory Data Analysis`)** KPIs & category/channel charts and **Tab 3 (`ML Model Results`)** model comparison & top feature importances.
