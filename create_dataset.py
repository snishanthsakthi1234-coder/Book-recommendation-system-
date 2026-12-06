"""
Create a book dataset of up to 500 unique books using the Open Library Search API.
Run: python create_dataset.py
Internet connection required.
"""
import time
import requests
import pandas as pd

TARGET_BOOKS = 500
API_URL = "https://openlibrary.org/search.json"
HEADERS = {"User-Agent": "CBSE-Class12-Book-Recommendation-Project/1.0"}

SUBJECTS = {
    "Fiction": "fiction",
    "Fantasy": "fantasy",
    "Science Fiction": "science_fiction",
    "Mystery": "mystery",
    "Romance": "romance",
    "Adventure": "adventure",
    "Horror": "horror",
    "Historical Fiction": "historical_fiction",
    "Biography": "biography",
    "History": "history",
    "Science": "science",
    "Self Help": "self_help",
    "Business": "business",
    "Philosophy": "philosophy",
    "Poetry": "poetry",
    "Children": "juvenile_fiction",
    "Indian Literature": "india",
    "Technology": "technology",
    "Education": "education",
}

def get_reader_group(genre, subjects):
    """A broad, indicative category based on catalogue subjects; not an age rating."""
    text = (str(genre) + " " + " ".join(subjects or [])).lower()
    if genre == "Children" or any(x in text for x in ["juvenile", "children's fiction", "picture books"]):
        return "Children"
    if any(x in text for x in ["young adult", "teenage", "adolescent"]):
        return "Teens"
    return "General readers"

def main():
    books = {}
    session = requests.Session()
    session.headers.update(HEADERS)

    for genre, subject in SUBJECTS.items():
        print(f"Searching {genre}...")
        # Page through results in batches to increase the chance of reaching 500.
        for page in range(1, 4):
            try:
                response = session.get(
                    API_URL,
                    params={
                        "q": f"subject:{subject}",
                        "page": page,
                        "limit": 100,
                        "fields": "title,author_name,first_publish_year,subject,key"
                    },
                    timeout=30
                )
                response.raise_for_status()
                docs = response.json().get("docs", [])
            except (requests.RequestException, ValueError) as exc:
                print(f"  Could not retrieve {genre}, page {page}: {exc}")
                break

            if not docs:
                break

            for item in docs:
                title = str(item.get("title") or "").strip()
                authors = item.get("author_name") or []
                author = ", ".join(str(a) for a in authors[:3]) if authors else "Unknown"
                if not title:
                    continue

                key = (title.casefold(), author.casefold())
                if key in books:
                    continue

                raw_subjects = item.get("subject") or []
                year = item.get("first_publish_year", "")
                try:
                    year = int(year) if year else ""
                except (TypeError, ValueError):
                    year = ""

                books[key] = {
                    "Title": title,
                    "Author": author,
                    "Genre": genre,
                    "Subjects": ", ".join(str(s) for s in raw_subjects[:10]),
                    "First Published": year,
                    "Reader Age Group": get_reader_group(genre, raw_subjects),
                    "Open Library Key": item.get("key", "")
                }

                if len(books) >= TARGET_BOOKS:
                    break

            if len(books) >= TARGET_BOOKS:
                break
            time.sleep(0.2)

        if len(books) >= TARGET_BOOKS:
            break

    df = pd.DataFrame(list(books.values())).head(TARGET_BOOKS)
    if df.empty:
        raise SystemExit(
            "No books were downloaded. Check your internet connection and run again."
        )

    df.to_csv("books.csv", index=False, encoding="utf-8-sig")
    print(f"\nSaved {len(df)} unique books to books.csv.")
    if len(df) < TARGET_BOOKS:
        print(
            "The catalogue returned fewer than 500 unique records. "
            "Run the script again later or add more subject searches."
        )
    print(df[["Title", "Author", "Genre", "First Published"]].head(10).to_string(index=False))

if __name__ == "__main__":
    main()
