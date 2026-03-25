import os
import pickle
import random

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity as _cos_sim

# ── Paths (relative — works locally and on Streamlit Cloud) ──────────────────
MODELS_DIR = "models"
PROCESSED  = os.path.join(MODELS_DIR, "processed_movies.csv")
TFIDF_PKL  = os.path.join(MODELS_DIR, "tfidf_matrix.pkl")
INDICES_PKL= os.path.join(MODELS_DIR, "indices.pkl")

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CineVault - Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;700;800&family=DM+Sans:wght@300;400;500&display=swap');

*, *::before, *::after { box-sizing:border-box; margin:0; padding:0; }

html, body, [data-testid="stAppViewContainer"] {
    background:#0a0a1a !important;
    font-family:'DM Sans',sans-serif;
    color:#e0e0ff;
}
[data-testid="stSidebar"] {
    background:rgba(10,10,35,0.97) !important;
    border-right:1px solid rgba(102,126,234,0.3);
}
.particle-bg {
    position:fixed; top:0; left:0; width:100%; height:100%;
    pointer-events:none; z-index:0; overflow:hidden;
}
.particle-bg::before, .particle-bg::after {
    content:''; position:absolute; border-radius:50%;
    filter:blur(80px); animation:floatOrb 12s ease-in-out infinite;
}
.particle-bg::before {
    width:500px; height:500px;
    background:radial-gradient(circle,rgba(102,126,234,0.15),transparent 70%);
    top:-100px; left:-100px;
}
.particle-bg::after {
    width:400px; height:400px;
    background:radial-gradient(circle,rgba(240,147,251,0.12),transparent 70%);
    bottom:-80px; right:-80px; animation-delay:-6s;
}
@keyframes floatOrb {
    0%,100%{transform:translate(0,0) scale(1);}
    33%{transform:translate(40px,-60px) scale(1.1);}
    66%{transform:translate(-30px,40px) scale(0.95);}
}
.particles{position:fixed;top:0;left:0;width:100%;height:100%;pointer-events:none;z-index:0;}
.dot{position:absolute;border-radius:50%;background:rgba(102,126,234,0.5);animation:floatDot linear infinite;}
@keyframes floatDot{
    0%{transform:translateY(100vh) scale(0);opacity:0;}
    10%{opacity:1;}
    90%{opacity:0.5;}
    100%{transform:translateY(-20px) scale(1);opacity:0;}
}
.grad-text{
    font-family:'Syne',sans-serif;
    background:linear-gradient(135deg,#667eea,#764ba2,#f093fb);
    -webkit-background-clip:text;-webkit-text-fill-color:transparent;
    background-clip:text;letter-spacing:0.5px;
}
.movie-card{
    background:rgba(255,255,255,0.05);
    backdrop-filter:blur(12px);-webkit-backdrop-filter:blur(12px);
    border:1px solid rgba(255,255,255,0.1);border-radius:16px;
    padding:18px 22px;margin:10px 0;
    transform:perspective(1000px) rotateX(2deg);
    transition:all 0.4s cubic-bezier(0.175,0.885,0.32,1.275);
    position:relative;z-index:1;letter-spacing:0.5px;
}
.movie-card:hover{
    transform:perspective(1000px) rotateX(0deg) translateY(-8px);
    box-shadow:0 20px 60px rgba(88,101,242,0.4);
    border-color:rgba(102,126,234,0.5);
}
.movie-card.genre-browse{border-left:4px solid #f97316;}
.movie-card.new-release{box-shadow:0 0 18px rgba(67,233,123,0.25);border-color:rgba(67,233,123,0.4);}
.new-badge{
    background:linear-gradient(90deg,#43e97b,#38f9d7);
    color:#000;font-size:10px;font-weight:700;
    padding:2px 8px;border-radius:20px;margin-left:8px;
    box-shadow:0 0 8px rgba(67,233,123,0.7);vertical-align:middle;
}
.genre-tag{
    display:inline-block;background:rgba(102,126,234,0.2);
    color:#a5b4fc;font-size:11px;padding:2px 8px;
    border-radius:12px;margin:2px;border:1px solid rgba(102,126,234,0.3);
}
.sim-bar-wrap{background:rgba(255,255,255,0.07);border-radius:8px;height:8px;overflow:hidden;margin-top:6px;}
.sim-bar{
    height:8px;border-radius:8px;
    background:linear-gradient(90deg,#667eea,#f093fb);
    box-shadow:0 0 12px rgba(102,126,234,0.8);
    transition:width 0.6s ease;
}
.star{color:#fbbf24;font-size:13px;}
.rank-num{
    font-family:'Syne',sans-serif;font-size:28px;font-weight:800;
    background:linear-gradient(135deg,#667eea,#f093fb);
    -webkit-background-clip:text;-webkit-text-fill-color:transparent;
    background-clip:text;float:right;line-height:1;
}
[data-testid="stButton"]>button{
    background:linear-gradient(135deg,#667eea,#764ba2) !important;
    color:white !important;border:none !important;
    border-radius:12px !important;font-family:'Syne',sans-serif;
    letter-spacing:1px;transition:all 0.3s ease;
    box-shadow:0 4px 20px rgba(102,126,234,0.4) !important;
}
[data-testid="stButton"]>button:hover{
    transform:translateY(-2px);
    box-shadow:0 8px 30px rgba(102,126,234,0.6) !important;
}
details{background:rgba(255,255,255,0.03) !important;border-radius:12px !important;padding:4px 12px !important;}
.page-header{text-align:center;padding:30px 0 10px;position:relative;z-index:1;}
.page-header h1{font-family:'Syne',sans-serif;font-size:3rem;font-weight:800;}
.page-header p{color:rgba(200,200,255,0.6);font-size:1rem;margin-top:6px;}
.footer{
    text-align:center;padding:30px;margin-top:60px;
    border-top:2px solid transparent;
    background-image:linear-gradient(#0a0a1a,#0a0a1a),
                     linear-gradient(90deg,#667eea,#f093fb,#4facfe);
    background-origin:border-box;background-clip:padding-box,border-box;
    color:rgba(200,200,255,0.5);font-size:13px;
}
.hist-pill{
    display:inline-block;background:rgba(102,126,234,0.15);
    border:1px solid rgba(102,126,234,0.3);border-radius:20px;
    padding:3px 12px;margin:3px;font-size:12px;color:#a5b4fc;
}
.big-percent{
    font-family:'Syne',sans-serif;font-size:4rem;font-weight:800;text-align:center;
    background:linear-gradient(135deg,#667eea,#f093fb);
    -webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;
}
.setup-box{
    background:rgba(240,147,251,0.08);border:1px solid rgba(240,147,251,0.3);
    border-radius:16px;padding:24px 28px;margin:20px 0;
}
</style>
<div class="particle-bg"></div>
<div class="particles">
  <div class="dot" style="width:3px;height:3px;left:10%;animation-duration:18s;animation-delay:0s"></div>
  <div class="dot" style="width:2px;height:2px;left:25%;animation-duration:22s;animation-delay:3s"></div>
  <div class="dot" style="width:4px;height:4px;left:40%;animation-duration:15s;animation-delay:6s"></div>
  <div class="dot" style="width:2px;height:2px;left:60%;animation-duration:20s;animation-delay:1s"></div>
  <div class="dot" style="width:3px;height:3px;left:75%;animation-duration:17s;animation-delay:9s"></div>
  <div class="dot" style="width:2px;height:2px;left:88%;animation-duration:25s;animation-delay:4s"></div>
</div>
""", unsafe_allow_html=True)

# ── Movie quotes (no apostrophes) ─────────────────────────────────────────────
MOVIE_QUOTES = [
    "May the Force be with you. -- Star Wars",
    "You cannot handle the truth! -- A Few Good Men",
    "To infinity and beyond! -- Toy Story",
    "Why so serious? -- The Dark Knight",
    "There is no spoon. -- The Matrix",
    "You had me at hello. -- Jerry Maguire",
    "Just keep swimming. -- Finding Nemo",
    "With great power comes great responsibility. -- Spider-Man",
    "Life is like a box of chocolates. -- Forrest Gump",
    "The stuff that dreams are made of. -- The Maltese Falcon",
]

# ── Check model files exist ───────────────────────────────────────────────────
def models_ready():
    return all(os.path.exists(p) for p in [PROCESSED, TFIDF_PKL, INDICES_PKL])

if not models_ready():
    st.markdown("""
    <div class='page-header'>
      <h1 class='grad-text'>CineVault</h1>
      <p>AI-powered movie recommendations</p>
    </div>""", unsafe_allow_html=True)
    st.markdown("""
    <div class='setup-box'>
      <h3 style='color:#f093fb;font-family:Syne,sans-serif'>First-time setup required</h3>
      <p style='color:rgba(200,200,255,0.8);margin-top:10px'>
        Model files not found. Run the setup script once in your terminal:
      </p>
      <pre style='background:rgba(0,0,0,0.4);padding:12px;border-radius:8px;margin-top:12px;color:#43e97b'>
python setup.py</pre>
      <p style='color:rgba(200,200,255,0.5);font-size:13px;margin-top:12px'>
        This downloads MovieLens 32M (~200 MB) and builds the recommendation model.
        Takes about 3-5 minutes. Only needed once.
      </p>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# ── Load data ─────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_data():
    df = pd.read_csv(PROCESSED)
    with open(TFIDF_PKL, "rb") as f:
        tfidf_matrix = pickle.load(f)
    with open(INDICES_PKL, "rb") as f:
        indices = pickle.load(f)
    return df, tfidf_matrix, indices

with st.spinner("Loading CineVault..."):
    df, tfidf_matrix, indices = load_data()

# ── Genre list ────────────────────────────────────────────────────────────────
all_genres_set = set()
for g in df["genres"].dropna():
    for genre in g.split("|"):
        if genre not in ("(no genres listed)", ""):
            all_genres_set.add(genre)
all_genres_list = sorted(all_genres_set)

# ── Helper functions ──────────────────────────────────────────────────────────
def is_new(year):
    try:
        return int(year) >= 2023
    except Exception:
        return False

def recommend(movie_name, top_n=10):
    key = movie_name.lower().strip()
    if key not in indices.index:
        matches = [t for t in indices.index if key in t]
        if not matches:
            return pd.DataFrame(
                columns=["title", "genres", "avg_rating", "total_ratings", "year", "similarity"]
            ), None
        key = matches[0]
    idx = indices[key]
    if isinstance(idx, pd.Series):
        idx = int(idx.iloc[0])
    else:
        idx = int(idx)
    sim_arr = _cos_sim(tfidf_matrix[idx], tfidf_matrix).flatten()
    sim_arr[idx] = -1
    top_idx = np.argpartition(sim_arr, -top_n)[-top_n:]
    top_idx = top_idx[np.argsort(sim_arr[top_idx])[::-1]]
    result  = df.iloc[top_idx][["title", "genres", "avg_rating", "total_ratings", "year"]].copy()
    result["similarity"] = sim_arr[top_idx].round(4)
    return result.reset_index(drop=True), idx

def star_html(rating):
    s = "★" * min(int(round(rating)), 5) + "☆" * (5 - min(int(round(rating)), 5))
    return f"<span class='star'>{s}</span>"

def genre_tags_html(genres_str):
    return "".join(
        f"<span class='genre-tag'>{g}</span>"
        for g in str(genres_str).split("|")
        if g not in ("(no genres listed)", "")
    )

def safe_year(year):
    try:
        return int(year)
    except Exception:
        return "Unknown"

def render_card(row, rank=None, extra_class="", sim=None):
    title   = row["title"]
    genres  = row.get("genres", "")
    rating  = float(row.get("avg_rating", 3.0))
    votes   = int(row.get("total_ratings", 0))
    year    = row.get("year", "")
    sim_val = sim if sim is not None else float(row.get("similarity", 1.0))
    badge   = "<span class='new-badge'>NEW</span>" if is_new(year) else ""
    rank_h  = f"<div class='rank-num'>#{rank}</div>" if rank is not None else ""
    bar_w   = int(float(sim_val) * 100)
    yr      = safe_year(year)
    return f"""
    <div class='movie-card {extra_class}'>
      {rank_h}
      <div style='font-family:Syne,sans-serif;font-size:17px;font-weight:700;
                  color:#e0e0ff;margin-bottom:6px'>{title}{badge}</div>
      <div style='margin:4px 0'>{genre_tags_html(genres)}</div>
      <div style='color:rgba(200,200,255,0.6);font-size:13px;margin-top:6px'>
        {star_html(rating)} <b style='color:#fbbf24'>{rating:.1f}</b>
        &nbsp;·&nbsp;<span style='color:#4facfe'>👥 {votes:,} votes</span>
        &nbsp;·&nbsp;<span style='color:#a5b4fc'>📅 {yr}</span>
      </div>
      <div style='font-size:12px;color:rgba(200,200,255,0.5);margin-top:6px'>
        Similarity: <b style='color:#f093fb'>{float(sim_val):.1%}</b>
      </div>
      <div class='sim-bar-wrap'><div class='sim-bar' style='width:{bar_w}%'></div></div>
    </div>"""

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("<h2 class='grad-text' style='font-family:Syne,sans-serif;font-size:1.6rem'>🎬 CineVault</h2>",
                unsafe_allow_html=True)
    st.markdown("---")
    mode = st.radio("Mode", [
        "🔍 Search by Title",
        "🎭 Browse by Genre",
        "🆕 New Releases",
        "📊 Movie Details",
        "⚔️ Compare Movies",
        "🎲 Surprise Me",
    ])
    st.markdown("---")
    top_n      = st.slider("Results count", 5, 20, 10)
    min_rating = st.slider("Min Rating", 0.0, 5.0, 3.0, 0.1)
    st.markdown("---")
    st.markdown("**📊 Dataset Stats**")
    st.markdown(f"🎬 Movies: **{len(df):,}**")
    st.markdown("⭐ Years: **1902 – 2025**")
    st.markdown("🤖 Model: **TF-IDF + Cosine Similarity**")
    st.markdown("---")
    st.markdown(
        f"<div style='color:#a5b4fc;font-style:italic;font-size:12px'>"
        f"💬 {random.choice(MOVIE_QUOTES)}</div>",
        unsafe_allow_html=True,
    )

# ── Page header ───────────────────────────────────────────────────────────────
st.markdown("""
<div class='page-header'>
  <h1 class='grad-text'>CineVault</h1>
  <p>AI-powered movie recommendations &nbsp;·&nbsp; 87,000+ films &nbsp;·&nbsp; 1902 – 2025</p>
</div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════
# FEATURE 1 — SEARCH BY TITLE
# ══════════════════════════════════════════════════════
if mode == "🔍 Search by Title":
    st.markdown("<h3 class='grad-text'>🔍 Search by Movie Title</h3>", unsafe_allow_html=True)

    if "search_history" not in st.session_state:
        st.session_state.search_history = []

    col1, col2 = st.columns([4, 1])
    with col1:
        query = st.text_input("Enter a movie title",
                              placeholder="e.g. Oppenheimer, Dune, The Dark Knight...")
    with col2:
        st.markdown("<br>", unsafe_allow_html=True)
        search_clicked = st.button("🔍 Search")

    if st.session_state.search_history:
        hist_html = " ".join(
            f"<span class='hist-pill'>{h}</span>"
            for h in st.session_state.search_history[-5:]
        )
        st.markdown(f"**Recent:** {hist_html}", unsafe_allow_html=True)

    if (search_clicked or query) and query.strip():
        with st.spinner("Finding similar movies..."):
            recs, query_idx = recommend(query, top_n)

        if recs.empty:
            st.error(f"Movie not found: **{query}**")
            suggestions = [t for t in indices.index if query.lower() in t][:5]
            if suggestions:
                st.markdown("**Did you mean?**")
                for s in suggestions:
                    st.markdown(f"- {s.title()}")
        else:
            if query not in st.session_state.search_history:
                st.session_state.search_history.append(query)
            if query_idx is not None:
                st.markdown("**Your movie:**")
                st.markdown(render_card(df.iloc[query_idx], sim=1.0), unsafe_allow_html=True)
            st.markdown(
                f"<h4 style='color:#a5b4fc;margin-top:20px'>Top {len(recs)} similar movies:</h4>",
                unsafe_allow_html=True,
            )
            for i, row in recs.iterrows():
                st.markdown(render_card(row, rank=i + 1), unsafe_allow_html=True)
                with st.expander(f"Details — {row['title']}"):
                    q_genres = set(df.iloc[query_idx]["genres"].split("|")) if query_idx is not None else set()
                    common   = q_genres & set(str(row["genres"]).split("|"))
                    st.markdown(f"**Genres:** {str(row['genres']).replace('|', ', ')}")
                    st.markdown(f"**Year:** {safe_year(row['year'])}")
                    st.markdown(f"**Rating:** {row['avg_rating']:.2f} / 5.0")
                    st.markdown(f"**Votes:** {int(row['total_ratings']):,}")
                    st.markdown(f"**Similarity:** {row['similarity']:.2%}")
                    if common:
                        st.markdown(f"**Why this match:** Both share — *{', '.join(common)}*")

# ══════════════════════════════════════════════════════
# FEATURE 2 — BROWSE BY GENRE
# ══════════════════════════════════════════════════════
elif mode == "🎭 Browse by Genre":
    st.markdown("<h3 class='grad-text'>🎭 Browse by Genre</h3>", unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        sel_genre  = st.selectbox("Genre", all_genres_list,
                                  index=all_genres_list.index("Action") if "Action" in all_genres_list else 0)
    with col2:
        year_range = st.slider("Year range", 1902, 2025, (1990, 2025))
    with col3:
        sort_by    = st.selectbox("Sort by", ["Rating", "Votes", "Year (newest)"])

    if st.button("🎭 Browse"):
        filtered = df[
            df["genres"].str.contains(sel_genre, na=False) &
            (df["avg_rating"] >= min_rating) &
            (df["year"] >= year_range[0]) &
            (df["year"] <= year_range[1])
        ].copy()
        if sort_by == "Rating":
            filtered = filtered.nlargest(top_n, "avg_rating")
        elif sort_by == "Votes":
            filtered = filtered.nlargest(top_n, "total_ratings")
        else:
            filtered = filtered.nlargest(top_n, "year")

        st.markdown(
            f"<h4 style='color:#a5b4fc'>{len(filtered)} movies in <b>{sel_genre}</b></h4>",
            unsafe_allow_html=True,
        )
        for i, row in filtered.reset_index(drop=True).iterrows():
            st.markdown(render_card(row, rank=i + 1, extra_class="genre-browse", sim=1.0),
                        unsafe_allow_html=True)
            with st.expander(f"Details — {row['title']}"):
                st.markdown(f"**Genres:** {str(row['genres']).replace('|', ', ')}")
                st.markdown(f"**Year:** {safe_year(row['year'])}")
                st.markdown(f"**Rating:** {row['avg_rating']:.2f}  |  **Votes:** {int(row['total_ratings']):,}")

# ══════════════════════════════════════════════════════
# FEATURE 3 — NEW RELEASES
# ══════════════════════════════════════════════════════
elif mode == "🆕 New Releases":
    st.markdown("<h3 class='grad-text'>🆕 New Releases 2023 – 2025</h3>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        year_filter  = st.radio("Year", ["All", "2023", "2024", "2025"], horizontal=True)
    with col2:
        genre_filter = st.selectbox("Genre filter", ["All"] + all_genres_list)

    new_df = df[df["year"].isin([2023, 2024, 2025])].copy()
    if year_filter != "All":
        new_df = new_df[new_df["year"] == int(year_filter)]
    if genre_filter != "All":
        new_df = new_df[new_df["genres"].str.contains(genre_filter, na=False)]
    new_df = new_df[new_df["avg_rating"] >= min_rating].nlargest(top_n, "avg_rating")

    st.markdown(f"<h4 style='color:#43e97b'>🟢 {len(new_df)} new releases</h4>",
                unsafe_allow_html=True)
    for i, row in new_df.reset_index(drop=True).iterrows():
        st.markdown(render_card(row, rank=i + 1, extra_class="new-release", sim=1.0),
                    unsafe_allow_html=True)
        with st.expander(f"Details — {row['title']}"):
            st.markdown(f"**Genres:** {str(row['genres']).replace('|', ', ')}")
            st.markdown(f"**Year:** {safe_year(row['year'])}  |  **Rating:** {row['avg_rating']:.2f}  |  **Votes:** {int(row['total_ratings']):,}")

# ══════════════════════════════════════════════════════
# FEATURE 4 — MOVIE DETAILS
# ══════════════════════════════════════════════════════
elif mode == "📊 Movie Details":
    st.markdown("<h3 class='grad-text'>📊 Movie Details</h3>", unsafe_allow_html=True)
    query = st.text_input("Enter movie title", placeholder="e.g. The Godfather")

    if query.strip():
        key = query.lower().strip()
        if key not in indices.index:
            matches = [t for t in indices.index if key in t]
            if matches:
                key = matches[0]
        if key in indices.index:
            idx = indices[key]
            if isinstance(idx, pd.Series):
                idx = int(idx.iloc[0])
            else:
                idx = int(idx)
            row = df.iloc[idx]
            st.markdown(render_card(row, sim=1.0), unsafe_allow_html=True)
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("#### Full Details")
                st.markdown(f"**Title:** {row['title']}")
                st.markdown(f"**Year:** {safe_year(row['year'])}")
                st.markdown(f"**Genres:** {str(row['genres']).replace('|', ', ')}")
            with col2:
                st.markdown("#### Ratings")
                st.markdown(f"**Average Rating:** {row['avg_rating']:.2f} / 5.0")
                st.markdown(f"**Total Votes:** {int(row['total_ratings']):,}")
                pct = row["avg_rating"] / 5.0 * 100
                st.markdown(
                    f"<div class='sim-bar-wrap'><div class='sim-bar' style='width:{pct:.0f}%'></div></div>",
                    unsafe_allow_html=True,
                )
            st.markdown("#### Similar Movies")
            recs, _ = recommend(query, 8)
            for i, rec_row in recs.iterrows():
                st.markdown(render_card(rec_row, rank=i + 1, sim=rec_row["similarity"]),
                            unsafe_allow_html=True)
        else:
            st.error(f"Movie not found: {query}")

# ══════════════════════════════════════════════════════
# FEATURE 5 — COMPARE MOVIES
# ══════════════════════════════════════════════════════
elif mode == "⚔️ Compare Movies":
    st.markdown("<h3 class='grad-text'>⚔️ Compare Two Movies</h3>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        movie_a = st.text_input("Movie A", placeholder="e.g. Oppenheimer")
    with col2:
        movie_b = st.text_input("Movie B", placeholder="e.g. Interstellar")

    if st.button("⚔️ Compare"):
        def get_idx(name):
            k = name.lower().strip()
            if k not in indices.index:
                m = [t for t in indices.index if k in t]
                if m:
                    k = m[0]
                else:
                    return None
            v = indices[k]
            return int(v.iloc[0]) if isinstance(v, pd.Series) else int(v)

        idx_a = get_idx(movie_a)
        idx_b = get_idx(movie_b)

        if idx_a is None or idx_b is None:
            st.error("One or both movies not found. Please check spelling.")
        else:
            row_a = df.iloc[idx_a]
            row_b = df.iloc[idx_b]
            sim   = float(_cos_sim(tfidf_matrix[idx_a], tfidf_matrix[idx_b])[0][0])

            col1, col2 = st.columns(2)
            with col1:
                st.markdown(render_card(row_a, sim=1.0), unsafe_allow_html=True)
            with col2:
                st.markdown(render_card(row_b, sim=1.0), unsafe_allow_html=True)

            st.markdown("---")
            st.markdown(f"<div class='big-percent'>{sim:.1%}</div>", unsafe_allow_html=True)
            st.markdown(
                "<p style='text-align:center;color:rgba(200,200,255,0.6)'>Similarity Score</p>",
                unsafe_allow_html=True,
            )
            genres_a = set(str(row_a["genres"]).split("|"))
            genres_b = set(str(row_b["genres"]).split("|"))
            common   = genres_a & genres_b
            if common:
                tags = " ".join(f"<span class='genre-tag'>{g}</span>" for g in common)
                st.markdown(f"**Common genres:** {tags}", unsafe_allow_html=True)
            else:
                st.markdown("**No common genres** — these films are quite different!")

            st.markdown("#### Movies similar to both")
            sims_a   = _cos_sim(tfidf_matrix[idx_a], tfidf_matrix).flatten()
            sims_b   = _cos_sim(tfidf_matrix[idx_b], tfidf_matrix).flatten()
            combined = (sims_a + sims_b) / 2
            combined[idx_a] = 0
            combined[idx_b] = 0
            top5 = combined.argsort()[-5:][::-1]
            for rank, ti in enumerate(top5, 1):
                r = df.iloc[ti].copy()
                r["similarity"] = round(float(combined[ti]), 4)
                st.markdown(render_card(r, rank=rank, sim=combined[ti]), unsafe_allow_html=True)

# ══════════════════════════════════════════════════════
# FEATURE 6 — SURPRISE ME
# ══════════════════════════════════════════════════════
elif mode == "🎲 Surprise Me":
    st.markdown("<h3 class='grad-text'>🎲 Surprise Me!</h3>", unsafe_allow_html=True)
    st.markdown(
        "<p style='color:rgba(200,200,255,0.6)'>Feeling adventurous? Let fate pick a movie.</p>",
        unsafe_allow_html=True,
    )

    if "surprise_movie" not in st.session_state:
        st.session_state.surprise_movie = None

    if st.button("🎲 Surprise Me!", key="surprise_btn"):
        pool   = df[(df["avg_rating"] > 3.5) & (df["total_ratings"] > 50)]
        chosen = pool.sample(1).iloc[0]
        st.session_state.surprise_movie = chosen["clean_title"]

    if st.session_state.surprise_movie:
        recs, query_idx = recommend(st.session_state.surprise_movie, 10)
        if query_idx is not None:
            st.markdown("**Your surprise movie:**")
            st.markdown(render_card(df.iloc[query_idx], sim=1.0), unsafe_allow_html=True)
        if not recs.empty:
            st.markdown(
                "<h4 style='color:#a5b4fc;margin-top:20px'>Top 10 recommendations:</h4>",
                unsafe_allow_html=True,
            )
            for i, row in recs.iterrows():
                st.markdown(render_card(row, rank=i + 1), unsafe_allow_html=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="footer">
  <b style="color:#667eea;font-family:Syne,sans-serif">CineVault</b>
  &nbsp;--&nbsp; Movie Recommendation System<br>
  Python &nbsp;·&nbsp; Scikit-learn &nbsp;·&nbsp; Streamlit
  &nbsp;·&nbsp; MovieLens 32M + 2023-2025 films<br>
  <span style="font-size:11px">
    Dataset: GroupLens Research &nbsp;·&nbsp; MovieLens 32M
  </span>
</div>
""", unsafe_allow_html=True)
