import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
import ast

st.set_page_config(page_title="Movie Recommender", page_icon="🎬")

@st.cache_data
def load_data(path='data/tmdb_5000_movies.csv'):
    df = pd.read_csv(path)
    return df

@st.cache_data
def preprocess(df):
    df = df[['title','overview','genres','keywords','id']].copy()
    df['overview'] = df['overview'].fillna('')
    def parse_names(text):
        try:
            parsed = ast.literal_eval(text)
            names = [d['name'] for d in parsed]
            return ' '.join(names)
        except Exception:
            return ''
    df['genres'] = df['genres'].fillna('').apply(parse_names)
    df['keywords'] = df['keywords'].fillna('').apply(parse_names)
    df['combined'] = df['overview'] + ' ' + df['genres'] + ' ' + df['keywords']
    return df

@st.cache_data
def build_tfidf_matrix(texts):
    tfidf = TfidfVectorizer(stop_words='english', max_features=10000)
    tfidf_matrix = tfidf.fit_transform(texts)
    return tfidf, tfidf_matrix

@st.cache_data
def build_similarity_matrix(tfidf_matrix):
    cosine_sim = linear_kernel(tfidf_matrix, tfidf_matrix)
    return cosine_sim

st.title('🎬 Movie Recommendation System (Content-based)')

with st.spinner('Loading data...'):
    df = load_data()
    df = preprocess(df)

with st.spinner('Building model...'):
    tfidf, tfidf_matrix = build_tfidf_matrix(df['combined'])
    cosine_sim = build_similarity_matrix(tfidf_matrix)

indices = pd.Series(df.index, index=df['title'].str.lower())

st.sidebar.header('Search')
query = st.sidebar.text_input('Movie title:')
num_rec = st.sidebar.slider('Recommendations:', 1, 20, 10)

if st.sidebar.button('Recommend'):
    if not query:
        st.sidebar.error('Enter a movie title!')
    else:
        q = query.strip().lower()
        matches = df[df['title'].str.lower().str.contains(q)]
        if matches.shape[0] == 0:
            st.sidebar.error('No movie found. Try different title.')
        else:
            chosen_idx = matches.index[0]
            chosen_title = df.loc[chosen_idx, 'title']
            st.write(f"### Recommendations for: {chosen_title}")
            sim_scores = list(enumerate(cosine_sim[chosen_idx]))
            sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
            sim_scores = sim_scores[1:num_rec+1]
            rec_indices = [i[0] for i in sim_scores]
            recs = df.iloc[rec_indices][['title','genres']]
            for idx, row in recs.iterrows():
                st.write(f"**{row['title']}** — {row['genres']}")

st.write('---')
if st.checkbox('Show sample data'):
    st.dataframe(df[['title','overview','genres']].head(50))
