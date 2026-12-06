# BOOK RECOMMENDATION SYSTEM
## Class XII – CBSE Artificial Intelligence Project

### 1. Introduction
A book recommendation system is an application that helps readers discover books
based on the characteristics of a book they already like. This project uses
content-based filtering to compare book information such as genre, author and
catalogue subjects.

### 2. Problem Statement
Readers often find it difficult to choose their next book from a large collection.
The project aims to make book discovery easier by automatically suggesting books
with similar descriptive features.

### 3. Objectives
1. Build and manage a dataset containing up to 500 book records.
2. Allow users to browse and search books.
3. Filter books by genre, reader group and publication year when data is available.
4. Recommend similar books based on a selected title.
5. demonstrate a practical use of text processing and similarity measurement.

### 4. Scope
The application is intended as an educational prototype. Recommendations depend
on the catalogue metadata available in the dataset. It does not learn from user
ratings or reading history.

### 5. Tools and Technologies
- Python: programming language.
- Pandas: data loading, cleaning and filtering.
- Scikit-learn: TF-IDF vectorization and cosine similarity.
- Streamlit: user interface.
- Open Library Search API: source for book catalogue metadata.

### 6. Dataset Description
The dataset is stored in `books.csv`. Its fields are:
- Title: name of the book.
- Author: author name or names.
- Genre: broad category used during collection.
- Subjects: catalogue subject terms.
- First Published: earliest publication year available in the search result.
- Reader Age Group: broad indicative group inferred from catalogue metadata.
- Open Library Key: catalogue record key.

The dataset creation script attempts to collect up to 500 unique title-author records.
The final count depends on API availability and returned records. Some fields may
be blank or unavailable.

### 7. AI Methodology
This project uses content-based filtering.

**Step 1 – Data preparation:** Book genre, author and subject terms are combined
into a text feature for each book.

**Step 2 – TF-IDF:** Term Frequency–Inverse Document Frequency converts the text
features into numerical vectors. Terms that help distinguish a book's metadata
receive useful weights.

**Step 3 – Cosine similarity:** The cosine similarity measure compares two vectors.
A higher similarity score indicates that the book descriptions point in a more
similar direction.

**Step 4 – Recommendation:** The application ranks books by similarity to the
selected title and displays the top requested number, excluding the selected book.

### 8. Algorithm
1. Start the application.
2. Load `books.csv`.
3. Validate required columns and handle missing optional fields.
4. Combine genre, author and subject information.
5. Convert text features using TF-IDF.
6. Calculate cosine similarity between book vectors.
7. Ask the reader to select a book.
8. Sort other books by similarity score.
9. Display the top recommendations.
10. Stop.

### 9. Testing
Test the application with:
- A valid dataset containing multiple publication years.
- A dataset where all available books have the same publication year.
- A dataset with missing publication years.
- A dataset with no publication-year information.
- A valid selected book title.
- A dataset with missing subject or author metadata.

Expected behaviour: the app should not create a year slider when year bounds
are equal or unavailable. It should still allow browsing and recommendations
when the required title, author and genre columns are present.

### 10. Limitations
- Recommendations rely on catalogue metadata, not a reader's personal taste.
- Missing or incorrect metadata can affect recommendation quality.
- Similarity does not mean that two books have identical themes or quality.
- Reader age group is only an indicative catalogue-based grouping, not an official rating.
- The public catalogue API may return fewer than 500 unique records at a given time.

### 11. Future Enhancements
- Add user ratings and reviews.
- Add collaborative filtering using multiple users' preferences.
- Include book covers and descriptions.
- Add language and reading-level filters.
- Allow users to save favourite books.

### 12. Conclusion
The Book Recommendation System demonstrates how AI and text-processing techniques
can be used to assist book discovery. TF-IDF and cosine similarity help compare
book metadata and produce content-based recommendations through an interactive
Streamlit application.

### 13. References
- Python: https://www.python.org/
- Streamlit documentation: https://docs.streamlit.io/
- Scikit-learn documentation: https://scikit-learn.org/stable/
- Pandas documentation: https://pandas.pydata.org/docs/
- Open Library Search API: https://openlibrary.org/developers/api
