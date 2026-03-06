import streamlit as st
import pickle
import pandas as pd

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Movie Recommender",
    page_icon="🎬",
    layout="wide"
)

# ---------------- LOAD DATA ----------------
movies_dict = pickle.load(open("Final_Movies.pkl", "rb"))
movies = pd.DataFrame(movies_dict)

similarity = pickle.load(open("similarity.pkl", "rb"))

# ---------------- RECOMMENDER FUNCTION ----------------
def recommend(movie):
    if movie not in movies["title"].values:
        return []

    movie_index = movies[movies["title"] == movie].index[0]
    distances = similarity[movie_index]
    movies_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )[1:6]

    recommended_movies = []
    for i in movies_list:
        recommended_movies.append(movies.iloc[i[0]].title)

    return recommended_movies


# ---------------- CUSTOM CSS ----------------
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(to bottom, #0f0f0f, #1a1a1a);
        color: white;
    }

    .main-title {
        text-align: center;
        font-size: 3rem;
        font-weight: 800;
        color: #ffffff;
        margin-bottom: 0.3rem;
    }

    .sub-title {
        text-align: center;
        font-size: 1.1rem;
        color: #b3b3b3;
        margin-bottom: 2rem;
    }

    .section-title {
        font-size: 1.6rem;
        font-weight: 700;
        color: #ffffff;
        margin-top: 1rem;
        margin-bottom: 1rem;
    }

    .movie-card {
        background-color: #1f1f1f;
        border-radius: 18px;
        padding: 20px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.35);
        text-align: center;
        height: 140px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.05rem;
        font-weight: 600;
        color: white;
        border: 1px solid rgba(255,255,255,0.08);
    }

    .selected-box {
        background-color: #181818;
        border-radius: 18px;
        padding: 18px;
        margin-top: 1rem;
        margin-bottom: 1rem;
        border: 1px solid rgba(255,255,255,0.08);
    }

    div.stButton > button {
        width: 100%;
        border-radius: 12px;
        height: 3rem;
        font-size: 1rem;
        font-weight: 700;
        border: none;
        background: linear-gradient(90deg, #e50914, #b20710);
        color: white;
        transition: 0.3s ease-in-out;
    }

    div.stButton > button:hover {
        transform: scale(1.02);
        opacity: 0.95;
    }

    div[data-baseweb="select"] > div {
        background-color: #1f1f1f !important;
        border-radius: 12px !important;
        color: white !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ---------------- HEADER ----------------
st.markdown('<div class="main-title">🎬 Movie Recommender System</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">Discover movies similar to your favorites using content-based machine learning</div>',
    unsafe_allow_html=True
)

# ---------------- TOP LAYOUT ----------------
left_col, right_col = st.columns([1.2, 1])

with left_col:
    st.markdown('<div class="section-title">Search for a Movie</div>', unsafe_allow_html=True)

    selected_movie_name = st.selectbox(
        "Choose a movie",
        movies["title"].values,
        label_visibility="collapsed"
    )

    st.markdown(
        f"""
        <div class="selected-box">
            <h4 style="margin-bottom: 0.5rem; color: white;">Selected Movie</h4>
            <p style="font-size: 1.1rem; color: #d9d9d9; margin: 0;">{selected_movie_name}</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    recommend_button = st.button("Get Recommendations")

with right_col:
    st.markdown('<div class="section-title">About This App</div>', unsafe_allow_html=True)
    st.info(
        "This app uses a content-based recommendation model built with NLP, "
        "CountVectorizer, and cosine similarity to suggest movies similar to the one you select."
    )

# ---------------- RESULTS ----------------
if recommend_button:
    recommendations = recommend(selected_movie_name)

    st.markdown('<div class="section-title">Recommended Movies For You</div>', unsafe_allow_html=True)

    if recommendations:
        cols = st.columns(5)

        for idx, movie in enumerate(recommendations):
            with cols[idx]:
                st.markdown(
                    f'<div class="movie-card">{movie}</div>',
                    unsafe_allow_html=True
                )
    else:
        st.warning("No recommendations found.")