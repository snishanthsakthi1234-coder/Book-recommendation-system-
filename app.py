import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="Book Recommendation System",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Book Recommendation System")
st.write(
    "Discover books based on genre, author and subject information "
    "using content-based filtering."
)

# ---------------- DATA LOADING ----------------
@st.cache_data
def load_books():
    data = pd.read_csv("books.csv")

    required_columns = ["Title", "Author", "Genre"]
    missing = [col for col in required_columns if col not in data.columns]
    if missing:
        raise ValueError("Missing required columns in books.csv: " + ", ".join(missing))

    # Add optional columns if a dataset source does not provide them.
    optional_defaults = {
        "Subjects": "",
        "First Published": pd.NA,
        "Reader Age Group": "General readers",
        "Open Library Key": ""
    }
    for column, default in optional_defaults.items():
        if column not in data.columns:
            data[column] = default

    data["Title"] = data["Title"].fillna("").astype(str).str.strip()
    data["Author"] = data["Author"].fillna("Unknown").astype(str)
    data["Genre"] = data["Genre"].fillna("Other").astype(str)
    data["Subjects"] = data["Subjects"].fillna("").astype(str)
    data["Reader Age Group"] = (
        data["Reader Age Group"].fillna("General readers").astype(str)
    )
    data["First Published"] = pd.to_numeric(
        data["First Published"], errors="coerce"
    )

    data = data[data["Title"] != ""]
    data = data.drop_duplicates(subset=["Title", "Author"])
    return data.reset_index(drop=True)

try:
    df = load_books()
except FileNotFoundError:
    st.error("The file books.csv was not found.")
    st.info("First run `python create_dataset.py` to create the book dataset.")
    st.stop()
except Exception as error:
    st.error("The book dataset could not be loaded.")
    st.exception(error)
    st.stop()

if df.empty:
    st.error("The dataset is empty. Run create_dataset.py again.")
    st.stop()

# ---------------- AI MODEL ----------------
@st.cache_resource
def build_similarity(features):
    # A fallback ensures the model can still build if descriptive fields are blank.
    clean_features = [str(item).strip() or "book" for item in features]
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(clean_features)
    return cosine_similarity(matrix)

df["Features"] = (
    df["Genre"].astype(str) + " " +
    df["Subjects"].astype(str) + " " +
    df["Author"].astype(str)
)

try:
    similarity_matrix = build_similarity(tuple(df["Features"].tolist()))
except ValueError:
    # Handles an unusual dataset with no usable text.
    similarity_matrix = None

def recommend_books(selected_title, number=5):
    if similarity_matrix is None:
        return df.iloc[0:0]

    matching_rows = df.index[df["Title"] == selected_title].tolist()
    if not matching_rows:
        return df.iloc[0:0]

    selected_index = matching_rows[0]
    scores = list(enumerate(similarity_matrix[selected_index]))
    scores.sort(key=lambda item: item[1], reverse=True)

    recommended_indices = [
        index for index, score in scores if index != selected_index
    ][:number]

    return df.iloc[recommended_indices]

# ---------------- SIDEBAR FILTERS ----------------
st.sidebar.title("📚 Filters")
page = st.sidebar.radio(
    "Navigation",
    ["Home", "Browse Books", "Recommend Books", "About Project"]
)

# ---------------- HOME ----------------
if page == "Home":
    st.header("Welcome to the Book World!")
    col1, col2, col3 = st.columns(3)
    col1.metric("Books in dataset", len(df))
    col2.metric("Genres", df["Genre"].nunique())
    col3.metric("Authors", df["Author"].nunique())

    st.subheader("Available genres")
    st.write(", ".join(sorted(df["Genre"].unique())))
    st.info("Choose 'Recommend Books' to receive book suggestions.")

# ---------------- BROWSE BOOKS ----------------
elif page == "Browse Books":
    st.header("Browse the Book Collection")

    filtered = df.copy()
    genre_options = ["All genres"] + sorted(filtered["Genre"].unique().tolist())
    selected_genre = st.sidebar.selectbox("Genres", genre_options)

    age_options = ["All ages"] + sorted(
        filtered["Reader Age Group"].astype(str).unique().tolist()
    )
    selected_age = st.sidebar.selectbox("Reader age group", age_options)

    if selected_genre != "All genres":
        filtered = filtered[filtered["Genre"] == selected_genre]

    if selected_age != "All ages":
        filtered = filtered[filtered["Reader Age Group"] == selected_age]

    # Publication year filter: only create a slider when its bounds are valid.
    valid_years = pd.to_numeric(
        filtered["First Published"], errors="coerce"
    ).dropna()

    if not valid_years.empty:
        min_year = int(valid_years.min())
        max_year = int(valid_years.max())

        if min_year < max_year:
            year_range = st.sidebar.slider(
                "Publication year",
                min_value=min_year,
                max_value=max_year,
                value=(min_year, max_year),
                step=1
            )
            filtered = filtered[
                pd.to_numeric(filtered["First Published"], errors="coerce")
                .between(year_range[0], year_range[1])
            ]
        else:
            st.sidebar.caption(
                f"Only one publication year is available: {min_year}"
            )
    else:
        st.sidebar.caption("Publication year information is unavailable.")

    search_text = st.text_input("Search by book title or author")
    if search_text:
        title_match = filtered["Title"].str.contains(
            search_text, case=False, na=False, regex=False
        )
        author_match = filtered["Author"].str.contains(
            search_text, case=False, na=False, regex=False
        )
        filtered = filtered[title_match | author_match]

    st.write(f"Showing {len(filtered)} books")
    columns_to_show = [
        "Title", "Author", "Genre", "First Published",
        "Reader Age Group", "Subjects"
    ]
    st.dataframe(
        filtered[columns_to_show],
        use_container_width=True,
        hide_index=True
    )

# ---------------- RECOMMEND BOOKS ----------------
elif page == "Recommend Books":
    st.header("Get Your Book Recommendations")
    titles = sorted(df["Title"].unique().tolist())

    selected_book = st.selectbox("Choose a book you like", titles)
    number = st.slider("Number of recommendations", 1, 10, 5)

    if st.button("Recommend Books", type="primary"):
        results = recommend_books(selected_book, number)
        if results.empty:
            st.warning("No recommendations could be generated from this dataset.")
        else:
            st.subheader("Books you may enjoy")
            for _, book in results.iterrows():
                with st.container(border=True):
                    st.subheader("📖 " + book["Title"])
                    st.write("**Author:**", book["Author"])
                    st.write("**Genre:**", book["Genre"])
                    if pd.notna(book["First Published"]):
                        st.write("**First published:**", int(book["First Published"]))
                    st.write("**Reader group:**", book["Reader Age Group"])
                    if book["Subjects"]:
                        st.caption("Subjects: " + book["Subjects"])

# ---------------- ABOUT PROJECT ----------------
elif page == "About Project":
    st.header("About This Project")
    st.markdown("""
    **Project:** Book Recommendation System  
    **Class:** XII – CBSE  
    **Subject:** Artificial Intelligence  
    **Programming language:** Python  

    **Libraries used**
    - Pandas – reading and managing the dataset
    - Scikit-learn – TF-IDF and cosine similarity
    - Streamlit – interactive web application

    **AI technique:** Content-Based Filtering

    **How it works:** The system combines each book's genre, author and
    subject information. TF-IDF converts this text into numerical vectors.
    Cosine similarity compares the vectors and returns books with similar
    descriptive information.

    **Dataset:** Book catalogue records collected from Open Library.
    Publication years and subject descriptions may be missing for some records.
    Reader group is a broad catalogue-based suggestion, not an official age rating.
    """)
    st.success("Thank you for using the Book Recommendation System!")
