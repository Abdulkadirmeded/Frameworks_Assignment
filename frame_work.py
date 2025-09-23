import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import io
import re
from typing import Optional

try:
    from wordcloud import WordCloud
    WORDCLOUD_AVAILABLE = True
except Exception:
    WORDCLOUD_AVAILABLE = False


METADATA_URL = "https://ai2-semanticscholar-cord-19.s3-us-west-2.amazonaws.com/latest/metadata.csv"


@st.cache_data(show_spinner=True)
def load_metadata(url: str) -> pd.DataFrame:
    return pd.read_csv(url, low_memory=False)


def add_derived_features(input_df: pd.DataFrame) -> pd.DataFrame:
    df_out = input_df.copy()
    candidate_date_cols = [
        col for col in ["publish_time", "update_date", "published", "date"] if col in df_out.columns
    ]
    for col in candidate_date_cols:
        df_out[col] = pd.to_datetime(df_out[col], errors="coerce", infer_datetime_format=True)

    if "publish_time" in df_out.columns:
        try:
            df_out["publish_year"] = df_out["publish_time"].dt.year
        except Exception:
            pass

    if "abstract" in df_out.columns:
        df_out["abstract_word_count"] = (
            df_out["abstract"].fillna("").astype(str).str.split().apply(len)
        )

    return df_out


def main() -> None:
    st.title("CORD-19 metadata.csv Explorer")
    st.write("Downloading and loading `metadata.csv` from the CORD-19 dataset...")

    df = load_metadata(METADATA_URL)

    st.sidebar.header("Feature engineering")
    apply_features = st.sidebar.checkbox(
        "Add derived features (dates to datetime, publish_year, abstract_word_count)",
        value=True,
    )
    df_display = add_derived_features(df) if apply_features else df

    st.subheader("First 5 rows")
    st.dataframe(df_display.head())

    st.subheader("DataFrame info")
    info_buffer = io.StringIO()
    df_display.info(buf=info_buffer)
    st.text(info_buffer.getvalue())

    st.subheader("Dimensions (rows, columns)")
    st.write((df_display.shape[0], df_display.shape[1]))

    st.subheader("Column data types")
    dtypes_df = (
        df_display.dtypes
        .reset_index()
        .rename(columns={"index": "column", 0: "dtype"})
    )
    dtypes_df.columns = ["column", "dtype"]
    st.dataframe(dtypes_df)

    st.subheader("Missing values in important columns")
    important_columns = [
        "cord_uid",
        "title",
        "abstract",
        "authors",
        "journal",
        "publish_time",
        "doi",
        "url",
    ]
    existing_important = [c for c in important_columns if c in df.columns]
    if existing_important:
        missing_counts = (
            df[existing_important]
            .isna()
            .sum()
            .reset_index()
            .rename(columns={"index": "column", 0: "missing_count"})
        )
        missing_counts.columns = ["column", "missing_count"]
        st.dataframe(missing_counts)
    else:
        st.info("None of the expected important columns were found in the dataset.")

    st.subheader("Basic statistics for numerical columns")
    numeric_df = df_display.select_dtypes(include="number")
    if not numeric_df.empty:
        st.dataframe(numeric_df.describe().T)
    else:
        st.info("No numerical columns detected.")

    st.subheader("Missing values by column")
    missing_summary = (
        df.isna().sum().to_frame(name="missing_count").reset_index()
        .rename(columns={"index": "column"})
    )
    missing_summary["missing_pct"] = (missing_summary["missing_count"] / len(df)).round(4)
    missing_summary = missing_summary.sort_values("missing_pct", ascending=False)
    st.dataframe(missing_summary)

    st.sidebar.header("Cleaning options")
    col_drop_thresh = st.sidebar.slider(
        "Drop columns with missing ratio above",
        min_value=0.0,
        max_value=1.0,
        value=0.6,
        step=0.05,
        help="Columns with a missing fraction greater than this will be removed.",
    )

    default_required = [c for c in ["cord_uid", "title", "abstract", "publish_time"] if c in df.columns]
    required_cols = st.sidebar.multiselect(
        "Required (non-missing) columns for rows",
        options=list(df.columns),
        default=default_required,
        help="Rows missing any of these columns will be dropped.",
    )

    numeric_fill_strategy = st.sidebar.selectbox(
        "Numeric fill strategy",
        options=["none", "mean", "median", "zero"],
        index=2,
        help="How to fill missing values in numeric columns.",
    )

    text_fill_toggle = st.sidebar.checkbox(
        "Fill missing text/object columns",
        value=True,
    )
    text_fill_value = st.sidebar.text_input(
        "Text fill value",
        value="",
        help="Used when filling object/text columns.",
    )

    if st.sidebar.button("Generate cleaned dataset"):
        df_clean = df.copy()

        # Drop high-missing columns
        high_missing_cols = missing_summary.loc[missing_summary["missing_pct"] > col_drop_thresh, "column"].tolist()
        if high_missing_cols:
            df_clean = df_clean.drop(columns=high_missing_cols, errors="ignore")

        # Drop rows missing any required columns
        if required_cols:
            existing_required = [c for c in required_cols if c in df_clean.columns]
            if existing_required:
                df_clean = df_clean.dropna(subset=existing_required)

        # Fill numeric columns
        numeric_cols = df_clean.select_dtypes(include="number").columns
        if numeric_fill_strategy != "none" and len(numeric_cols) > 0:
            if numeric_fill_strategy == "mean":
                fill_values = df_clean[numeric_cols].mean(numeric_only=True)
                df_clean[numeric_cols] = df_clean[numeric_cols].fillna(fill_values)
            elif numeric_fill_strategy == "median":
                fill_values = df_clean[numeric_cols].median(numeric_only=True)
                df_clean[numeric_cols] = df_clean[numeric_cols].fillna(fill_values)
            elif numeric_fill_strategy == "zero":
                df_clean[numeric_cols] = df_clean[numeric_cols].fillna(0)

        # Fill text/object columns
        if text_fill_toggle and text_fill_value is not None:
            object_cols = df_clean.select_dtypes(include=["object"]).columns
            if len(object_cols) > 0:
                df_clean[object_cols] = df_clean[object_cols].fillna(text_fill_value)

        # Optionally add derived features on the cleaned frame
        df_clean_display = add_derived_features(df_clean) if apply_features else df_clean

        st.subheader("Cleaned dataset preview")
        st.write({
            "original_shape": (df.shape[0], df.shape[1]),
            "cleaned_shape": (df_clean_display.shape[0], df_clean_display.shape[1]),
            "dropped_columns": high_missing_cols,
        })
        st.dataframe(df_clean_display.head())

        csv_bytes = df_clean_display.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download cleaned CSV",
            data=csv_bytes,
            file_name="metadata_cleaned.csv",
            mime="text/csv",
        )

    st.subheader("Papers by publication year")
    if "publish_year" in (df_display.columns if 'df_display' in locals() else df.columns):
        working = df_display if 'df_display' in locals() else df
        year_counts = (
            working["publish_year"].dropna().astype(int).value_counts().sort_index()
        )
        st.dataframe(year_counts.rename("count").reset_index().rename(columns={"index": "publish_year"}))
        st.bar_chart(year_counts)
    else:
        st.info("No publish_year available. Enable derived features in the sidebar.")

    st.subheader("Top journals publishing COVID-19 research")
    top_n_journals = st.number_input("Show top N journals", min_value=5, max_value=50, value=15, step=1)
    if "journal" in df_display.columns:
        top_journals = (
            df_display["journal"].dropna().astype(str).str.strip()
            .replace("", pd.NA).dropna()
            .value_counts().head(int(top_n_journals))
        )
        st.dataframe(top_journals.rename("count").reset_index().rename(columns={"index": "journal"}))
        st.bar_chart(top_journals)
    else:
        st.info("Column 'journal' not found.")

    st.subheader("Most frequent words in titles")
    top_n_words = st.number_input("Show top N words", min_value=10, max_value=100, value=30, step=5)
    if "title" in df_display.columns:
        titles = df_display["title"].dropna().astype(str).str.lower()
        tokens = titles.str.findall(r"[a-z]+")
        exploded = tokens.explode()
        stopwords = set([
            "the","and","of","to","in","for","a","on","with","is","by","from","at","as","an","are","that","be","we","this","it","using","study","analysis","new","covid","covid19","sars","sarscov2","coronavirus"
        ])
        filtered = exploded[~exploded.isin(stopwords) & exploded.str.len().ge(3)]
        word_counts = filtered.value_counts().head(int(top_n_words))
        st.dataframe(word_counts.rename("count").reset_index().rename(columns={"index": "word"}))
        if WORDCLOUD_AVAILABLE:
            st.subheader("Word cloud of titles")
            wc = WordCloud(width=900, height=400, background_color="white")
            freq_dict = filtered.value_counts().to_dict()
            if len(freq_dict) > 0:
                wc_img = wc.generate_from_frequencies(freq_dict)
                fig, ax = plt.subplots(figsize=(10, 4))
                ax.imshow(wc_img, interpolation="bilinear")
                ax.axis("off")
                st.pyplot(fig)
            else:
                st.info("Not enough words to generate a word cloud.")
        else:
            st.info("Install 'wordcloud' to render a word cloud: pip install wordcloud")
    else:
        st.info("Column 'title' not found.")

    st.subheader("Publications over time")
    if "publish_time" in (df_display.columns if 'df_display' in locals() else df.columns):
        working = df_display if 'df_display' in locals() else df
        if pd.api.types.is_datetime64_any_dtype(working["publish_time"]):
            monthly = (
                working["publish_time"].dt.to_period("M").value_counts().sort_index()
            )
            monthly_index = monthly.index.to_timestamp()
            st.line_chart(pd.Series(monthly.values, index=monthly_index, name="count"))
        else:
            st.info("'publish_time' is not datetime. Enable derived features in the sidebar.")
    else:
        st.info("Column 'publish_time' not found.")

    st.subheader("Distribution by source")
    source_col: Optional[str] = None
    for candidate in ["source", "source_x", "source_y", "collection"]:
        if candidate in df_display.columns:
            source_col = candidate
            break
    if source_col is not None:
        source_counts = (
            df_display[source_col].dropna().astype(str).str.strip().replace("", pd.NA).dropna().value_counts()
        )
        st.dataframe(source_counts.rename("count").reset_index().rename(columns={"index": source_col}))
        st.bar_chart(source_counts)
    else:
        st.info("No source column found (looked for 'source', 'source_x', 'source_y', 'collection').")


if __name__ == "__main__":
    main()