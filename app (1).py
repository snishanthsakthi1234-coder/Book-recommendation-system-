from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ----------------------------------------------------------------------------
# Page setup
# ----------------------------------------------------------------------------
st.set_page_config(page_title="BookNest · Book Recommender", page_icon="📚", layout="wide")

GENRE_COLORS = {
    "Fantasy": "#8e44ad", "Science Fiction": "#2980b9", "Dystopian": "#c0392b",
    "Mystery": "#34495e", "Thriller": "#d35400", "Horror": "#7f1d1d",
    "Romance": "#e84393", "Historical Fiction": "#a0522d", "Classic": "#b8860b",
    "Literary Fiction": "#16a085", "Children's Fiction": "#f39c12",
    "Young Adult": "#00a8a8", "Adventure": "#27ae60", "Biography": "#2c7a7b",
    "Self-Help": "#e67e22", "Non-Fiction": "#5d6d7e", "Science": "#2471a3",
    "Humor": "#d4ac0d", "Philosophy": "#6c5ce7", "Short Stories": "#7f8c8d",
}

st.markdown(
    """
    <style>
    .hero {
        padding: 1.6rem 2rem; border-radius: 18px; margin-bottom: 1rem;
        background: linear-gradient(120deg, #4f46e5 0%, #7c3aed 50%, #db2777 100%);
        color: white;
    }
    .hero h1 { margin: 0; font-size: 2.2rem; color: white; }
    .hero p  { margin: .3rem 0 0 0; font-size: 1.05rem; opacity: .92; }
    .badge {
        display: inline-block; padding: 2px 10px; border-radius: 999px;
        font-size: .78rem; font-weight: 600; color: white; margin-right: 6px;
    }
    .pill {
        display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: .78rem;
        background: rgba(128,128,128,.18); margin: 0 6px 4px 0;
    }
    .why { font-size: .85rem; opacity: .8; }
    .book-title { font-size: 1.2rem; font-weight: 700; margin-bottom: 2px; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# Data + model
# ----------------------------------------------------------------------------
@st.cache_data
def load_books():
    # Looks for books.csv first, then any books*.csv (e.g. books_1.csv) next to app.py
    base = Path(__file__).parent
    candidates = [base / "books.csv"] + sorted(base.glob("books*.csv"))
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        raise FileNotFoundError("books.csv not found")
    books = pd.read_csv(path)
    for col in ["Title", "Author", "Genre", "Description", "Age_Group"]:
        if col not in books.columns:
            books[col] = ""
        books[col] = books[col].fillna("").astype(str).str.strip()
    for col, default in [("Year", 0), ("Pages", 0), ("Rating", 0.0)]:
        if col not in books.columns:
            books[col] = default
        books[col] = pd.to_numeric(books[col], errors="coerce").fillna(default)
    books["Year"] = books["Year"].astype(int)
    books["Pages"] = books["Pages"].astype(int)
    books = books.drop_duplicates("Title").reset_index(drop=True)
    # Genre is repeated so it counts more than a single word of the description.
    books["features"] = (books["Genre"] + " ") * 3 + books["Author"] + " " + books["Description"]
    return books


@st.cache_resource
def build_model(features):
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
    matrix = vectorizer.fit_transform(features)
    return vectorizer, matrix


def reading_time(pages):
    hours = pages * 2 / 60  # roughly 2 minutes per page
    return f"~{hours:.0f} hrs" if hours >= 1.5 else "< 2 hrs"


def stars(rating):
    full = int(round(rating))
    return "★" * full + "☆" * (5 - full)


def length_label(pages):
    if pages < 200: return "Short"
    if pages < 450: return "Medium"
    return "Long"


def shared_terms(vectorizer, matrix, idx_a, idx_b, n=3):
    """Words that make two books look similar (used for the 'Why' line)."""
    product = matrix[idx_a].multiply(matrix[idx_b]).toarray().ravel()
    terms = vectorizer.get_feature_names_out()
    top = product.argsort()[::-1][:n]
    return [terms[i] for i in top if product[i] > 0]


try:
    books = load_books()
except Exception:
    st.error("Could not load books.csv. Make sure it is in the same folder / GitHub repository as app.py.")
    st.stop()

vectorizer, tfidf = build_model(books["features"].tolist())

# ----------------------------------------------------------------------------
# Session state (reading list)
# ----------------------------------------------------------------------------
if "reading_list" not in st.session_state:
    st.session_state.reading_list = []


def toggle_list(title):
    rl = st.session_state.reading_list
    if title in rl:
        rl.remove(title)
    else:
        rl.append(title)


# ----------------------------------------------------------------------------
# Sidebar filters
# ----------------------------------------------------------------------------
st.sidebar.header("🎛️ Filters")
all_genres = sorted(books["Genre"].unique())
sel_genres = st.sidebar.multiselect("Genres", all_genres, placeholder="All genres")
all_ages = sorted(a for a in books["Age_Group"].unique() if a)
sel_ages = st.sidebar.multiselect("Reader age group", all_ages, placeholder="All ages")
min_year, max_year = int(books["Year"].min()), int(books["Year"].max())
year_range = st.sidebar.slider("Publication year", min_year, max_year, (min_year, max_year))
min_rating = st.sidebar.slider("Minimum rating", 0.0, 5.0, 0.0, 0.1)
max_pages = st.sidebar.slider("Maximum pages", 50, int(books["Pages"].max()), int(books["Pages"].max()), 10)
popularity = st.sidebar.slider(
    "Popularity boost", 0, 50, 15,
    help="Higher values favour highly rated books over pure similarity.",
)
st.sidebar.caption(f"💡 Reading list: {len(st.session_state.reading_list)} book(s)")


def apply_filters(df):
    mask = (
        df["Year"].between(*year_range)
        & (df["Rating"] >= min_rating)
        & (df["Pages"] <= max_pages)
    )
    if sel_genres:
        mask &= df["Genre"].isin(sel_genres)
    if sel_ages:
        mask &= df["Age_Group"].isin(sel_ages)
    return mask


filter_mask = apply_filters(books).to_numpy()

# ----------------------------------------------------------------------------
# Rendering helpers
# ----------------------------------------------------------------------------
def render_book(row, key_prefix, score=None, why=None, rank=None):
    color = GENRE_COLORS.get(row["Genre"], "#7f8c8d")
    in_list = row["Title"] in st.session_state.reading_list
    with st.container(border=True):
        left, right = st.columns([5, 1.4])
        with left:
            prefix = f"{rank}. " if rank else ""
            st.markdown(f"<div class='book-title'>{prefix}{row['Title']}</div>", unsafe_allow_html=True)
            st.markdown(
                f"<span class='badge' style='background:{color}'>{row['Genre']}</span>"
                f"<span class='pill'>👤 {row['Author']}</span>"
                f"<span class='pill'>⭐ {row['Rating']:.1f} {stars(row['Rating'])}</span>"
                f"<span class='pill'>📅 {row['Year']}</span>"
                f"<span class='pill'>📄 {row['Pages']} pages · {length_label(row['Pages'])}</span>"
                f"<span class='pill'>⏱️ {reading_time(row['Pages'])}</span>"
                f"<span class='pill'>🎯 {row['Age_Group']}</span>",
                unsafe_allow_html=True,
            )
            st.write(row["Description"])
            if why:
                st.markdown(f"<div class='why'>🔎 Why: shares <b>{', '.join(why)}</b></div>", unsafe_allow_html=True)
        with right:
            if score is not None:
                st.metric("Match", f"{score:.0%}")
                st.progress(min(max(float(score), 0.0), 1.0))
            st.button(
                "✅ In list" if in_list else "➕ Save",
                key=f"{key_prefix}_{row.name}",
                on_click=toggle_list,
                args=(row["Title"],),
                use_container_width=True,
                type="secondary" if in_list else "primary",
            )


def rank_candidates(sim_scores, exclude_idx=()):
    """Blend similarity with rating, apply sidebar filters, return sorted indices."""
    blended = (1 - popularity / 100) * sim_scores + (popularity / 100) * (books["Rating"].to_numpy() / 5)
    blended = np.where(filter_mask, blended, -1)
    for i in exclude_idx:
        blended[i] = -1
    order = np.argsort(blended)[::-1]
    return [i for i in order if blended[i] >= 0]


# ----------------------------------------------------------------------------
# Header + stats
# ----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <h1>📚 BookNest</h1>
        <p>Find your next favourite read. Pick books you love, describe a mood, or just surprise yourself.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Books", len(books))
m2.metric("Genres", books["Genre"].nunique())
m3.metric("Authors", books["Author"].nunique())
m4.metric("Average rating", f"{books['Rating'].mean():.2f} ⭐")

tab_rec, tab_mood, tab_browse, tab_discover, tab_stats, tab_list = st.tabs(
    ["🎯 Recommend", "💭 Describe a mood", "🔍 Browse & Search", "✨ Discover", "📊 Insights", f"📌 Reading list ({len(st.session_state.reading_list)})"]
)

# ----------------------------------------------------------------------------
# Tab 1: Recommend from one or more liked books
# ----------------------------------------------------------------------------
with tab_rec:
    st.subheader("Recommend books like the ones you love")
    liked = st.multiselect(
        "Select one or more books you enjoyed:",
        books["Title"].tolist(),
        default=[books["Title"].iloc[0]],
        max_selections=5,
    )
    n_rec = st.slider("Number of recommendations", 1, 15, 5, key="n_rec")

    if st.button("Recommend Books", type="primary", key="go_rec"):
        if not liked:
            st.warning("Please select at least one book.")
        else:
            idxs = [int(books.index[books["Title"] == t][0]) for t in liked]
            profile = np.asarray(tfidf[idxs].mean(axis=0))
            sims = cosine_similarity(profile, tfidf).ravel()
            order = rank_candidates(sims, exclude_idx=idxs)[:n_rec]
            st.session_state.rec_result = [(i, sims[i], idxs) for i in order]

    if st.session_state.get("rec_result") is not None:
        results = st.session_state.rec_result
        if not results:
            st.info("No books match the current filters. Try relaxing them in the sidebar.")
        else:
            st.markdown("#### Recommended for you")
            for rank, (i, score, idxs) in enumerate(results, start=1):
                why = shared_terms(vectorizer, tfidf, idxs[0], i) if len(idxs) == 1 else None
                render_book(books.iloc[i], "rec", score=score, why=why, rank=rank)

            rec_df = books.iloc[[i for i, _, _ in results]][["Title", "Author", "Genre", "Year", "Pages", "Rating"]]
            st.download_button("⬇️ Download these recommendations (CSV)", rec_df.to_csv(index=False),
                               "recommendations.csv", "text/csv")

# ----------------------------------------------------------------------------
# Tab 2: Free text / mood search
# ----------------------------------------------------------------------------
with tab_mood:
    st.subheader("Tell us what you feel like reading")
    st.caption("Example: *a magical school adventure*, *survival in the wilderness*, *detective solving murder*")
    quick = st.pills("Quick ideas", ["Magic and dragons", "Space and aliens", "Detective murder mystery",
                                      "Inspiring true story", "Friendship and growing up", "Habits and success"]) \
        if hasattr(st, "pills") else None
    query = st.text_input("Describe the book you want", value=quick or "", placeholder="e.g. a brave child on a dangerous journey")
    n_mood = st.slider("Number of results", 1, 15, 5, key="n_mood")
    if query.strip():
        q_vec = vectorizer.transform([query])
        if q_vec.nnz == 0:
            st.info("Try using different or more descriptive words.")
        else:
            sims = cosine_similarity(q_vec, tfidf).ravel()
            sims = np.where(sims > 0, sims, 0)
            order = [i for i in rank_candidates(sims) if sims[i] > 0][:n_mood]
            if not order:
                st.info("No matching books found with the current filters.")
            for rank, i in enumerate(order, start=1):
                render_book(books.iloc[i], "mood", score=sims[i], rank=rank)

# ----------------------------------------------------------------------------
# Tab 3: Browse & search
# ----------------------------------------------------------------------------
with tab_browse:
    st.subheader("Browse the catalogue")
    c1, c2 = st.columns([3, 1])
    text = c1.text_input("Search title, author or keyword", key="browse_text")
    sort_by = c2.selectbox("Sort by", ["Rating (high → low)", "Year (new → old)", "Year (old → new)",
                                       "Pages (short → long)", "Title (A–Z)"])
    view = books[filter_mask].copy()
    if text.strip():
        t = text.strip().lower()
        view = view[view[["Title", "Author", "Genre", "Description"]].apply(
            lambda col: col.str.lower().str.contains(t, regex=False)).any(axis=1)]
    sorters = {
        "Rating (high → low)": ("Rating", False), "Year (new → old)": ("Year", False),
        "Year (old → new)": ("Year", True), "Pages (short → long)": ("Pages", True),
        "Title (A–Z)": ("Title", True),
    }
    col, asc = sorters[sort_by]
    view = view.sort_values(col, ascending=asc)
    st.caption(f"Showing {len(view)} of {len(books)} books")
    st.dataframe(
        view[["Title", "Author", "Genre", "Year", "Pages", "Rating", "Age_Group", "Description"]],
        use_container_width=True, hide_index=True,
        column_config={
            "Rating": st.column_config.NumberColumn("Rating", format="%.1f ⭐"),
            "Age_Group": "Age group",
            "Description": st.column_config.TextColumn("Description", width="large"),
        },
    )
    st.download_button("⬇️ Download filtered list (CSV)", view.drop(columns=["features"]).to_csv(index=False),
                       "filtered_books.csv", "text/csv")

# ----------------------------------------------------------------------------
# Tab 4: Discover
# ----------------------------------------------------------------------------
with tab_discover:
    st.subheader("Discover something new")
    d1, d2 = st.columns(2)
    if d1.button("🎲 Surprise me!", type="primary", use_container_width=True):
        pool = books[filter_mask]
        st.session_state.surprise = int(pool.sample(1).index[0]) if len(pool) else None
    if d2.button("🔄 Clear", use_container_width=True):
        st.session_state.surprise = None
    if st.session_state.get("surprise") is not None:
        render_book(books.iloc[st.session_state.surprise], "surprise")

    st.markdown("#### 🏆 Top rated")
    top = books[filter_mask].sort_values(["Rating", "Year"], ascending=[False, True]).head(5)
    for _, row in top.iterrows():
        render_book(row, "top")

    st.markdown("#### ✍️ More from an author")
    author = st.selectbox("Pick an author", sorted(books["Author"].unique()))
    for _, row in books[books["Author"] == author].sort_values("Year").iterrows():
        render_book(row, "author")

# ----------------------------------------------------------------------------
# Tab 5: Insights
# ----------------------------------------------------------------------------
with tab_stats:
    st.subheader("Catalogue insights")
    a, b = st.columns(2)
    with a:
        st.markdown("**Books per genre**")
        st.bar_chart(books["Genre"].value_counts())
    with b:
        st.markdown("**Average rating per genre**")
        st.bar_chart(books.groupby("Genre")["Rating"].mean().sort_values(ascending=False))
    c, d = st.columns(2)
    with c:
        st.markdown("**Books by decade**")
        decades = (books["Year"] // 10 * 10).value_counts().sort_index()
        decades = decades[decades.index >= 1800]
        st.bar_chart(decades)
    with d:
        st.markdown("**Book length distribution**")
        st.bar_chart(books["Pages"].apply(length_label).value_counts().reindex(["Short", "Medium", "Long"]))
    st.markdown("**Most featured authors**")
    st.dataframe(books["Author"].value_counts().head(10).rename("Books"), use_container_width=True)

# ----------------------------------------------------------------------------
# Tab 6: Reading list
# ----------------------------------------------------------------------------
with tab_list:
    st.subheader("Your reading list")
    saved = st.session_state.reading_list
    if not saved:
        st.info("Nothing saved yet. Press ➕ Save on any book to add it here.")
    else:
        saved_df = books[books["Title"].isin(saved)]
        s1, s2, s3 = st.columns(3)
        s1.metric("Books saved", len(saved_df))
        s2.metric("Total pages", f"{saved_df['Pages'].sum():,}")
        s3.metric("Estimated reading time", reading_time(saved_df["Pages"].sum()))
        for _, row in saved_df.iterrows():
            render_book(row, "list")
        st.download_button("⬇️ Download reading list (CSV)",
                           saved_df[["Title", "Author", "Genre", "Year", "Pages", "Rating"]].to_csv(index=False),
                           "reading_list.csv", "text/csv")
        st.button("🗑️ Clear list", on_click=lambda: st.session_state.reading_list.clear())

st.caption("School project demo · Recommendations use TF-IDF similarity on genre, author and description. "
           "Ratings and page counts are approximate.")
