"""Simple interactive Streamlit dashboard for the YouTube Recommendation System."""

from __future__ import annotations

import base64
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

OUTPUT_DIR = Path(__file__).resolve().parent / "output"

_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="320" height="180" viewBox="0 0 320 180">'
    '<rect width="320" height="180" fill="#18181b"/>'
    '<rect x="118" y="62" width="84" height="56" rx="12" fill="#ef4444"/>'
    '<polygon points="150,76 150,104 176,90" fill="#ffffff"/>'
    "</svg>"
)
FALLBACK_THUMB = "data:image/svg+xml;base64," + base64.b64encode(_SVG.encode("utf-8")).decode("ascii")


@st.cache_data
def load_data():
    videos = pd.read_csv(OUTPUT_DIR / "videos_clean.csv")
    videos["title"] = videos["title"].fillna("")
    videos["tags"] = videos["tags"].fillna("")
    videos["category_name"] = videos["category_name"].fillna("Unknown")
    videos["channelTitle"] = videos["channelTitle"].fillna("Unknown")
    videos["thumbnail_link"] = videos["thumbnail_link"].fillna("")
    models = pd.read_csv(OUTPUT_DIR / "model_results.csv")
    features = pd.read_csv(OUTPUT_DIR / "feature_importance.csv")
    monthly = pd.read_csv(OUTPUT_DIR / "monthly_trends.csv")
    return videos, models, features, monthly


@st.cache_resource
def build_tfidf(videos: pd.DataFrame):
    corpus = videos["title"] + " " + videos["tags"].str.replace("|", " ", regex=False) + " " + videos["category_name"]
    vec = TfidfVectorizer(max_features=5000, stop_words="english")
    mat = vec.fit_transform(corpus)
    return vec, mat


def show_cards(recs: pd.DataFrame) -> None:
    if recs.empty:
        st.info("No matching videos found for the current query and filters.")
        return
    for rank, r in enumerate(recs.itertuples(index=False), start=1):
        thumb = str(r.thumbnail_link).strip()
        img_src = thumb if thumb.startswith(("http://", "https://")) else FALLBACK_THUMB
        yt_url = f"https://www.youtube.com/watch?v={r.video_id}"
        with st.container(border=True):
            c1, c2, c3 = st.columns([1.2, 2.8, 1.2])
            with c1:
                st.markdown(
                    f'<img src="{img_src}" onerror="this.onerror=null;this.src=\'{FALLBACK_THUMB}\';" '
                    f'style="width:100%; border-radius:8px;"/>',
                    unsafe_allow_html=True,
                )
            with c2:
                st.markdown(f"**#{rank}. {r.title}**")
                st.caption(
                    f"Channel: {r.channelTitle} | Category: {r.category_name} | Year: {int(r.publish_year)} | "
                    f"Views: {int(r.views):,} | Likes: {int(r.likes):,} | Eng. Rate: {float(r.engagement_rate):.2%}"
                )
                st.link_button("Watch on YouTube", yt_url, width="content")
            with c3:
                st.metric("Final Score", f"{r.final_score:.3f}")
                st.caption(f"Similarity: {r.similarity:.3f} | ML Prob: {r.engagement_prob:.3f}")


def main() -> None:
    st.set_page_config(page_title="YouTube Recommendation System", page_icon="▶", layout="wide")
    st.title("YouTube Video Recommendation & Engagement System")
    st.markdown(
        "Built with **PySpark**, **Spark SQL**, and **Spark MLlib** on Kaggle's US YouTube Trending dataset."
    )

    videos, models_df, features_df, monthly_df = load_data()
    vec, tfidf_mat = build_tfidf(videos)

    # Sidebar Controls
    st.sidebar.header("Filters & Ranking")
    alpha = st.sidebar.slider("Hybrid Weight α (Content vs ML Engagement)", 0.0, 1.0, 0.7, 0.05)
    top_k = st.sidebar.slider("Top-K Recommendations", 5, 15, 10)
    min_yr, max_yr = int(videos["publish_year"].min()), int(videos["publish_year"].max())
    yr_range = st.sidebar.slider("Publish Year", min_yr, max_yr, (max(min_yr, 2020), max_yr))
    cats = sorted(videos["category_name"].unique().tolist())
    sel_cats = st.sidebar.multiselect("Categories", cats, default=cats)

    tab1, tab2, tab3 = st.tabs(["YouTube Recommender", "Exploratory Data Analysis", "ML Model Results"])

    # Tab 1: Simple 2-Mode Recommender
    with tab1:
        mode = st.radio(
            "Recommendation Mode",
            ["Similar Videos (Up Next)", "Search by Topic / Keywords"],
            horizontal=True,
        )
        popular = videos.sort_values("views", ascending=False).head(500)
        titles_list = popular["title"].tolist()

        col_a, col_b = st.columns(2)
        with col_a:
            seed_title = st.selectbox("Select a Video (Up Next)", titles_list, index=0)
        with col_b:
            query = st.text_input("Search by Topic / Keywords", value="python music gaming")

        mask = (videos["publish_year"].between(yr_range[0], yr_range[1])) & (videos["category_name"].isin(sel_cats))
        if mode == "Similar Videos (Up Next)":
            seed_idx = videos.index[videos["title"] == seed_title][0]
            seed_row = videos.loc[seed_idx]
            st.info(f"**Watching:** {seed_row['title']} ({seed_row['channelTitle']} — {seed_row['category_name']})")
            sims = cosine_similarity(tfidf_mat[seed_idx], tfidf_mat).ravel()
            mask = mask & (videos.index != seed_idx)
        else:
            if not query.strip():
                sims = np.zeros(len(videos))
                mask = mask & False
            else:
                sims = cosine_similarity(vec.transform([query]), tfidf_mat).ravel()
                mask = mask & (sims > 0)

        cand_idx = np.flatnonzero(mask.to_numpy())
        if len(cand_idx) == 0:
            show_cards(pd.DataFrame())
        else:
            scores = alpha * sims[cand_idx] + (1.0 - alpha) * videos["engagement_prob"].to_numpy()[cand_idx]
            best = cand_idx[np.argsort(-scores)[:top_k]]
            recs = videos.iloc[best].copy()
            recs["similarity"] = sims[best]
            recs["final_score"] = alpha * sims[best] + (1.0 - alpha) * recs["engagement_prob"]
            show_cards(recs)

    # Tab 2: Simple EDA & KPIs
    with tab2:
        filt_vid = videos[videos["category_name"].isin(sel_cats) & videos["publish_year"].between(yr_range[0], yr_range[1])]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Unique Videos", f"{len(filt_vid):,}")
        k2.metric("Unique Channels", f"{filt_vid['channelTitle'].nunique():,}")
        k3.metric("Average Views", f"{filt_vid['views'].mean():,.0f}" if len(filt_vid) else "0")
        k4.metric("Median Engagement Rate", f"{filt_vid['engagement_rate'].median():.2%}" if len(filt_vid) else "0%")

        c1, c2 = st.columns(2)
        cat_counts = filt_vid["category_name"].value_counts().head(10).reset_index()
        cat_counts.columns = ["category_name", "videos"]
        c1.plotly_chart(px.bar(cat_counts, x="videos", y="category_name", orientation="h", title="Top 10 Categories"), width="stretch")

        c2.plotly_chart(
            px.line(monthly_df, x="trending_month", y="unique_videos", title="Monthly Trending Volume (US)"),
            width="stretch",
        )

        ch_counts = filt_vid["channelTitle"].value_counts().head(10).reset_index()
        ch_counts.columns = ["channelTitle", "videos"]
        st.plotly_chart(px.bar(ch_counts, x="videos", y="channelTitle", orientation="h", title="Top 10 Trending Channels"), width="stretch")

    # Tab 3: MLlib Model Comparison
    with tab3:
        st.subheader("Spark MLlib Classification Results (HighEngagement = Top 25%)")
        st.dataframe(models_df, width="stretch")
        melt = models_df.melt(id_vars="model", value_vars=["accuracy", "f1", "auc", "high_eng_recall"], var_name="metric", value_name="score")
        st.plotly_chart(px.bar(melt, x="model", y="score", color="metric", barmode="group", title="Model Comparison Across Metrics"), width="stretch")
        st.plotly_chart(
            px.bar(features_df.sort_values("importance"), x="importance", y="feature", orientation="h", title="Top Feature Importances (Tuned GBT)"),
            width="stretch",
        )


if __name__ == "__main__":
    main()
