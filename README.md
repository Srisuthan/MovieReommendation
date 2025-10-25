# Movie Recommendation System (Streamlit)

A small content-based movie recommender built with Streamlit.

## Features
- Load TMDB 5000 Movies dataset
- Create a combined text feature (overview + genres + keywords)
- TF-IDF vectorization + cosine similarity
- Streamlit UI: search a movie and get similar recommendations

## Setup
1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Download the dataset from Kaggle (you need a Kaggle account and the Kaggle CLI configured):

```bash
pip install kaggle
kaggle datasets download -d tmdb/tmdb-movie-metadata
unzip tmdb-movie-metadata.zip -d data
```

3. Run the app:

```bash
streamlit run app.py
```
