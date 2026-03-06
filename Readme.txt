***Recommendation System***
mainly 3 types
1. content based recommendations(based on tags)
2. collaboration filtering(based on the similarity what users generally likes )
3. hybrid


***Project Flow***
1. data Preprocessing
2. modeling
3. website
4. deployment
# 🎬 Movie Recommendation System

A **Content-Based Movie Recommendation System** built using the **TMDB 5000 Movies Dataset**.
The system analyzes movie metadata such as **genres, keywords, overview, cast, and crew** to recommend movies that are similar to the one searched by the user.

This project demonstrates **Natural Language Processing (NLP), feature engineering, and similarity-based machine learning techniques** to build a recommender system similar to those used by platforms like Netflix and Amazon.

---

# 📌 Project Overview

Recommendation systems are widely used in modern applications to help users discover relevant content.
This project implements a **content-based filtering approach** that recommends movies based on their metadata similarity.

The model converts movie information into numerical vectors and calculates **cosine similarity** between movies to identify the most similar ones.

For example, if a user searches for **Avatar**, the system returns movies with similar themes, genres, or storyline.

---

# 🚀 Features

* Search any movie from the dataset
* Get **Top 5 similar movie recommendations**
* Uses **Natural Language Processing (NLP)** techniques
* Content-based filtering using **cosine similarity**
* Metadata feature engineering (genres, keywords, cast, overview)
* Efficient similarity computation
* Scalable architecture that can be integrated into a web application

---

# 🧠 Machine Learning Approach

This project uses a **Content-Based Recommendation System**.

Instead of predicting ratings, the model recommends movies by comparing the **content and metadata** of movies.

### Workflow

1. Data preprocessing
2. Feature extraction from metadata
3. Text vectorization using **CountVectorizer**
4. Similarity calculation using **Cosine Similarity**
5. Ranking movies based on similarity score

---

# ⚙️ Technologies Used

* **Python**
* **Pandas**
* **NumPy**
* **Scikit-learn**
* **Natural Language Processing (NLP)**
* **CountVectorizer**
* **Cosine Similarity**
* **Jupyter Notebook**

---

# 📊 Dataset

The dataset used is the **TMDB 5000 Movies Dataset**, which contains approximately **4800 movies** with various metadata features.

Important dataset features include:

* Movie Title
* Genres
* Keywords
* Overview
* Cast
* Crew
* Popularity
* Vote Average
* Release Date

Dataset size: **~5000 movies**

---

# 🔧 Feature Engineering

The following metadata features are combined to create a **movie tag vector**:

* Overview
* Genres
* Keywords
* Cast (Top 3 actors)
* Director

Example tag representation:

```
overview + genres + keywords + cast + crew
```

This combined text is then converted into numerical vectors using **CountVectorizer**.

---

# 📐 Similarity Calculation

To determine how similar two movies are, the system uses:

**Cosine Similarity**

Cosine similarity measures the angle between two vectors in multi-dimensional space.

Similarity score range:

```
1 → Highly Similar
0 → Completely Different
```

Movies with the highest similarity scores are recommended.

---

# 🖥️ How the Recommendation Works

1. User enters a movie name.
2. The system finds the movie in the dataset.
3. Cosine similarity scores are calculated between that movie and all others.
4. Movies are sorted by similarity score.
5. The **top 5 most similar movies** are returned.

---

# 📂 Project Structure

```
movie-recommender-system/

│
├── tmdb_5000_movies.csv
├── tmdb_5000_credits.csv
│
├── movie_recommender_system.ipynb
│
├── similarity.pkl
├── movies.pkl
│
└── README.md
```

---

# ▶️ How to Run the Project

### 1. Clone the repository

```
git clone https://github.com/yourusername/movie-recommender-system.git
```

### 2. Install dependencies

```
pip install pandas numpy scikit-learn
```

### 3. Run the notebook

Open the notebook:

```
movie_recommender_system.ipynb
```

Run all cells to generate the recommendation model.

---

# 📈 Example Recommendation

Input Movie:

**Avatar**

Example Output:

* Independence Day
* Ender's Game
* Titan A.E.
* Similar science fiction movies from the dataset

---

# 🌐 Future Improvements

Possible enhancements for the project:

* Build a **full web application (Frontend + Backend)**
* Add **movie posters using TMDB API**
* Deploy using **Streamlit or Flask**
* Implement **Hybrid Recommendation System**
* Add **user ratings and collaborative filtering**
* Expand dataset for better recommendations

---

# 📌 Use Cases

Recommendation systems are widely used in:

* Netflix
* Amazon
* Spotify
* YouTube
* E-commerce platforms

This project demonstrates the **core concept behind modern recommendation engines**.

---

# 👨‍💻 Author

**Vatsal Solanki**

Master of Engineering (Internetworking)
Dalhousie University

---

# ⭐ If you like this project

Give this repository a ⭐ on GitHub.
