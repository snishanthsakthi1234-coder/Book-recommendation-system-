# Class 12 CBSE Artificial Intelligence Project
## Book Recommendation System

### Project objective
To develop a Python application that recommends books with content similar to a book selected by the reader.

### Files
- `app.py` — Streamlit application (includes the corrected publication-year filter).
- `create_dataset.py` — Downloads up to 500 unique book catalogue records from Open Library.
- `requirements.txt` — Python dependencies.
- `Project_Report.md` — Project write-up for the practical file.
- `Viva_Questions.md` — Sample viva questions and answers.

### Software requirements
- Python 3.9 or later
- Internet connection for the first dataset download
- VS Code / IDLE / any Python editor
- Streamlit

### Installation and execution
Open a terminal in this folder and run:

```bash
pip install -r requirements.txt
python create_dataset.py
streamlit run app.py
```

The first command installs the required packages. The second creates `books.csv`.
The third starts the Streamlit web application.

### Important dataset note
The script requests up to 500 unique records from Open Library. The exact count depends
on API availability and the number of unique catalogue results returned. Check the
terminal output after running `create_dataset.py`. If fewer than 500 are returned,
run it again later or add further subject categories.

### Error correction
The previous `StreamlitInvalidMinMaxError` occurred because the publication-year
slider received an invalid range, commonly when minimum and maximum years were equal
or year data was missing. The corrected app checks for valid years and creates the
slider only when `min_year < max_year`. It handles one-year and no-year datasets
without creating an invalid slider.

### GitHub / Streamlit Cloud deployment
Upload `app.py`, `create_dataset.py`, and `requirements.txt` to the same GitHub
repository and branch selected in Streamlit Cloud. Generate `books.csv` locally
and upload it to the repository too, or configure a deployment step to create it.
For a simple school project, committing the generated `books.csv` is easiest.
In Streamlit Cloud, choose the correct repository, branch and `app.py` as the main
file, then reboot the app after committing changes.
