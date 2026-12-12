# YouTube Recommendation System — Project Report

## 1. Problem Statement
Finding engaging, topically relevant videos on YouTube is challenging because purely popularity-based trending feeds ignore user topic preferences, while pure keyword matching can surface low-engagement videos. This project builds a simple **YouTube Recommendation & Engagement Ranking System** using **PySpark** and **Spark MLlib** that:
1. Explores and cleans real YouTube trending video data at scale using PySpark DataFrames, Window functions, and Spark SQL.
2. Predicts whether a video belongs to the top 25% **High Engagement** tier using Spark MLlib classification pipelines modeled directly after the course labs (Labs 4–8).
3. Combines **TF-IDF content similarity** with the **Spark MLlib engagement probability** (`FinalScore = α · Similarity + (1 − α) · EngagementProb`) in an interactive Streamlit dashboard.

---

## 2. Dataset & Attribution (Ready Kaggle Dataset — No Web Scraping)
- **Source:** Kaggle — *YouTube Trending Video Dataset* (`rsrishav/youtube-trending-video-dataset`)
- **Link:** https://www.kaggle.com/datasets/rsrishav/youtube-trending-video-dataset
- **Files Used:** `data/US_youtube_trending_data.csv` (`268,787` raw daily rows across 16 columns) and `data/US_category_id.json` (category ID-to-name lookup).
- No web scraping was performed; the dataset was acquired directly as a ready-made Kaggle release.

---

## 3. Data Preprocessing & PySpark Usage
All ingestion, cleaning, aggregation, EDA, and ML training execute inside **one self-contained PySpark notebook** (`Youtube_Recommendation_System.ipynb`):
1. **Multiline CSV Ingestion & Category Join:** Read CSV with `multiLine=True, escape='"', quote='"'` so line breaks inside video descriptions never shift columns, then left-join `category_name` from `US_category_id.json`.
2. **Type-Safe Cleaning (Lab 4 & 6 Style):** Cast `view_count`, `likes`, `dislikes`, and `comment_count` safely with `expr("try_cast(trim(...) AS BIGINT)")`, parse UTC timestamps (`try_to_timestamp`), filter out corrupted/null IDs with `dropna()` and `where()`, replace `[none]` tags via `regexp_replace()`, binary-encode `comments_disabled` and `ratings_disabled` with `when(...).otherwise(0)`, and deduplicate `(video_id, trending_date)` (`268,787` raw rows → `264,717` clean daily snapshots).
3. **Window Aggregation:** Partitioned by `video_id` ordered by `trending_date` to collapse daily snapshots into **`47,142` unique videos** across **`8,514` channels**, computing `views`, `likes`, `comment_count`, `days_trending`, `days_to_trend`, and `engagement_rate = (likes + comment_count) / views`.
4. **Spark SQL Exploratory Data Analysis:** Registered `videos` and `trending_daily` views via `createOrReplaceTempView()` and ran `spark.sql(...)` aggregations covering overall KPIs, top categories, top channels, and monthly trending volume.

### Key EDA Insights
- **Scale & Metrics:** Across `47,142` unique US trending videos, average peak views are **`2,668,477`**, median engagement rate is **`4.54%`**, and videos trend for **`5.62` days** on average.
- **Top Categories:** **Gaming** (`9,434` videos), **Entertainment** (`9,186` videos), **Music** (`7,351` videos, highest avg views at `4.91M`), **Sports** (`6,073` videos), and **People & Blogs** (`4,034` videos).
- **Dec 2021 Dislike Removal Anomaly:** Spark SQL monthly aggregation confirms public `dislikes` averaged `3,035.7` in Oct 2021 and dropped to `0.0` from Jan 2022 onward after YouTube hid public dislike counts, validating our decision to exclude `dislikes` from engagement targets and ML features.

---

## 4. Methodology & MLlib Pipeline (Labs 6–8 Style)
- **Target Definition:** Filtering out videos with disabled ratings/comments or `< 1,000` views left `46,309` eligible videos (`37,241` train / `9,068` test via `randomSplit([0.8, 0.2], seed=42)`). Videos in the top 25% of `engagement_rate` (`>= 0.0679`) are labeled `HighEngagement = 1`.
- **Feature Pipeline (Lab 6):** Combined binary flags (`is_weekend`, `has_question_or_exclam`), numeric metadata (`publish_hour`, `title_len`, `tag_count`, `desc_len`, `days_to_trend`, `log_views`), and one-hot encoded categoricals (`category_name`, `publish_day`) using `StringIndexer(handleInvalid="keep")` → `OneHotEncoder` → `VectorAssembler` → `StandardScaler`.
- **Model Comparison & Class Weighting (Lab 7):** Evaluated four Spark MLlib classifiers inside the shared `Pipeline`, plus tested `weightCol` class balancing on `LogisticRegression` (boosting `HighEngagement` recall from **`0.1432` to `0.7185`**).
- **Tuning & Persistence (Lab 8):** Tuned `GBTClassifier` via 3-fold `CrossValidator` + `ParamGridBuilder` (`maxDepth` ∈ `{4, 5}`, `maxIter` ∈ `{15, 25}`) and saved the winning `PipelineModel` to `saved_model/`.
- **Hybrid Recommendation:** Used PySpark's text pipeline (`RegexTokenizer` → `StopWordsRemover` → `CountVectorizer` → `IDF` → `Normalizer`) and TF-IDF cosine similarity over `title + tags + category_name`, blended with Spark's predicted `engagement_prob` (`FinalScore = α · Similarity + (1 − α) · engagement_prob`).

---

## 5. Model Results (`output/model_results.csv`)

| Model | Accuracy | F1 Score | ROC-AUC | High-Engagement Recall | Notes |
|---|---:|---:|---:|---:|---|
| **`GBT_Tuned_CV`** | **0.7637** | **0.7109** | **0.7404** | **0.1706** | **Winner (`maxDepth=5, maxIter=25`, CV AUC `0.7525`)** |
| `GBT` (Baseline) | 0.7609 | 0.7060 | 0.7376 | 0.1591 | Default `maxIter=20` |
| `LogisticRegression` | 0.7566 | 0.6987 | 0.7072 | 0.1432 | Recall rises to `0.7185` with `weightCol` |
| `RandomForest` | 0.7536 | 0.6554 | 0.7045 | 0.0230 | `numTrees=50` |
| `DecisionTree` | 0.7529 | 0.6982 | 0.5440 | 0.1511 | Single tree baseline |

Top features in the winning tuned `GBTClassifier` are `category_name_vec_Sports` (`0.1431`), `log_views` (`0.1256`), `tag_count` (`0.1192`), `desc_len` (`0.1137`), `title_len` (`0.1099`), `days_to_trend` (`0.0723`), and `publish_hour` (`0.0671`).

---

## 6. Interactive Dashboard (`dashboard.py`)
The Streamlit + Plotly dashboard reads the Spark-exported CSV files from `output/` and provides:
- **Sidebar Controls:** Hybrid blend slider `α` (`0.0–1.0`), `Top-K` (`5–15`), Publish Year range, and Category filter.
- **Tab 1 — YouTube Recommender:** Two interactive modes (**Similar Videos (Up Next)** and **Search by Topic / Keywords**) showing thumbnails (with inline SVG fallback), clickable YouTube watch links, views/likes/engagement rate, and per-video score breakdown (`Final Score`, `Similarity`, `ML Prob`).
- **Tab 2 — Exploratory Data Analysis:** Live KPI cards (`Unique Videos`, `Unique Channels`, `Average Views`, `Median Engagement Rate`) and interactive Plotly charts for top categories, monthly trends, and top channels.
- **Tab 3 — ML Model Results:** Interactive comparison table, grouped bar chart across all 4 Spark models, and top feature importance bar chart.

---

## 7. Conclusion & Limitations
This project demonstrates a complete, lab-aligned Big Data workflow in PySpark: cleaning `268,787` raw trending rows down to `47,142` unique videos, analyzing patterns via Spark SQL, training and tuning four MLlib classifiers (`0.7404` ROC-AUC), and serving fast hybrid recommendations in Streamlit. Key limitations are that public trending snapshots lack per-user watch histories (making recommendations content- and engagement-driven rather than collaborative) and public dislike counts are unavailable after December 2021.
