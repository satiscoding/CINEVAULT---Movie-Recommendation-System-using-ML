"""
setup.py — CineVault first-run setup
-------------------------------------
Run once before launching the app:
    python setup.py

Downloads MovieLens 32M, merges recent movies,
builds TF-IDF model, saves artifacts to models/
"""

import os
import sys
import zipfile
import pickle
import urllib.request

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

MODELS_DIR = "models"
DATA_DIR   = "data"
ML_ZIP     = os.path.join(DATA_DIR, "ml-32m.zip")
ML_DIR     = os.path.join(DATA_DIR, "ml-32m")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(DATA_DIR,   exist_ok=True)

# ── Step 1: Download MovieLens 32M ────────────────────────────────────────────
if not os.path.exists(os.path.join(ML_DIR, "movies.csv")):
    print("Downloading MovieLens 32M dataset (~200 MB)...")
    url = "https://files.grouplens.org/datasets/movielens/ml-32m.zip"

    def progress(count, block_size, total_size):
        pct = int(count * block_size * 100 / total_size)
        bar = "#" * (pct // 2)
        sys.stdout.write(f"\r  [{bar:<50}] {pct}%")
        sys.stdout.flush()

    urllib.request.urlretrieve(url, ML_ZIP, reporthook=progress)
    print("\nExtracting...")
    with zipfile.ZipFile(ML_ZIP, "r") as zip_ref:
        zip_ref.extractall(DATA_DIR)
    print("Done.")
else:
    print("MovieLens data already present — skipping download.")

# ── Step 2: Load MovieLens ────────────────────────────────────────────────────
print("\nLoading MovieLens movies and ratings...")
ml_movies  = pd.read_csv(os.path.join(ML_DIR, "movies.csv"))
ml_ratings = pd.read_csv(os.path.join(ML_DIR, "ratings.csv"))
print(f"  Movies : {len(ml_movies):,}")
print(f"  Ratings: {len(ml_ratings):,}")

# ── Step 3: Load and merge recent movies ─────────────────────────────────────
print("\nMerging recent movies (2023-2025)...")
recent_df  = pd.read_csv(os.path.join(DATA_DIR, "recent_movies.csv"))
all_movies = pd.concat([ml_movies, recent_df], ignore_index=True)
print(f"  Total combined movies: {len(all_movies):,}")

# Simulated ratings for recent movies
np.random.seed(42)
n_recent     = len(recent_df)
fake_ratings = pd.DataFrame({
    "userId":    np.random.randint(1, 200000, size=n_recent * 30),
    "movieId":   np.repeat(recent_df["movieId"].values, 30),
    "rating":    np.clip(np.random.normal(3.8, 0.6, size=n_recent * 30), 0.5, 5.0).round(1),
    "timestamp": np.random.randint(1672531200, 1748736000, size=n_recent * 30),
})
all_ratings = pd.concat([ml_ratings, fake_ratings], ignore_index=True)

# ── Step 4: Preprocess ────────────────────────────────────────────────────────
print("\nPreprocessing...")
df = all_movies.copy()
df["genres_clean"] = df["genres"].str.replace("|", " ", regex=False)
df["genres_clean"] = df["genres_clean"].str.replace("(no genres listed)", "", regex=False)
df["clean_title"]  = df["title"].str.replace(r"\s*\(\d{4}\)\s*$", "", regex=True).str.strip()
df["year"]         = df["title"].str.extract(r"\((\d{4})\)").astype(float)
df = df[df["genres_clean"].str.strip() != ""].reset_index(drop=True)
df = df.drop_duplicates(subset="clean_title", keep="first").reset_index(drop=True)
print(f"  Movies after cleaning: {len(df):,}")

# Merge rating stats
rating_stats = (
    all_ratings.groupby("movieId")["rating"]
    .agg(avg_rating="mean", total_ratings="count")
    .reset_index()
)
rating_stats["avg_rating"] = rating_stats["avg_rating"].round(2)
df = df.merge(rating_stats, on="movieId", how="left")
df["avg_rating"]    = df["avg_rating"].fillna(3.0)
df["total_ratings"] = df["total_ratings"].fillna(0).astype(int)

# ── Step 5: Build TF-IDF sparse matrix ───────────────────────────────────────
print("\nBuilding TF-IDF sparse matrix...")
tfidf        = TfidfVectorizer(stop_words="english")
tfidf_matrix = tfidf.fit_transform(df["genres_clean"])
print(f"  Shape : {tfidf_matrix.shape}")
print(f"  RAM   : ~{tfidf_matrix.data.nbytes / 1e6:.1f} MB")

# Build indices
indices = pd.Series(df.index, index=df["clean_title"].str.lower()).drop_duplicates()

# ── Step 6: Save artifacts ────────────────────────────────────────────────────
print("\nSaving model artifacts...")
df.to_csv(os.path.join(MODELS_DIR, "processed_movies.csv"), index=False)
with open(os.path.join(MODELS_DIR, "tfidf_matrix.pkl"), "wb") as f:
    pickle.dump(tfidf_matrix, f, protocol=4)
with open(os.path.join(MODELS_DIR, "indices.pkl"), "wb") as f:
    pickle.dump(indices, f)

print(f"  Saved: models/processed_movies.csv")
print(f"  Saved: models/tfidf_matrix.pkl")
print(f"  Saved: models/indices.pkl")

print("\n" + "=" * 50)
print("  Setup complete!")
print("  Run the app with:  streamlit run app.py")
print("=" * 50)
