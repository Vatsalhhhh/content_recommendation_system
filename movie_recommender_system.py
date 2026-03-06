# %%
#importing all the necessary libraries

import pandas as pd
import numpy as np
import ast
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.stem.porter import PorterStemmer
import pickle


#also reading or importing all the dataset that we are using in this project
credits = pd.read_csv('/Users/vatsal/Documents/recommender_system/archive/tmdb_5000_credits.csv')
movies = pd.read_csv('/Users/vatsal/Documents/recommender_system/archive/tmdb_5000_movies.csv')


# %%
movies.head(1)
# %%
credits.head(1)
# %%
#merging the two datasets on the basis of title
movies =movies.merge(credits, on = 'title')     
# %%
# the columns that i am keeping for the recommendation system and dropping the rest of the not required columns
#genres
#id
#keywords
#title
#overview
#cast
#crew 
movies = movies[['genres','keywords','overview','title','movie_id','cast','crew']]
movies.info()


# %%
#now converting the whole data frame which already 7 columns I am going to make a just three columns movie_id,title and tags
#for that we will merge it , format it and preprocess every required columns

movies.dropna(inplace = True)
movies.isnull().sum()
# %%
movies.duplicated().sum()
# %%
# converted the genres, keywords,  column from the weird format to the list format with the helper function and using ast module 
def convert(obj):
    L = []
    for i in ast.literal_eval(obj):
        L.append(i['name'])
    return L
        
# %%
movies['genres'] = movies['genres'].apply(convert)
movies.head(5)


# %%
movies['keywords'] =movies['keywords'].apply(convert)
movies.head(3)
# %%
# for the cast and we only need top three cast members

def cast_convert(obj):
    L = []
    counter = 0
    for i in ast.literal_eval(obj):
        if counter != 3:
            L.append(i['name'])
            counter +=1
        else:
            break
    return L
            
            
# %%
movies['cast'] = movies['cast'].apply(cast_convert)
movies.head(3)

# %%
# for the crew we are only getting the directors name

def get_director(obj):
    L = []
    for i in ast.literal_eval(obj):
        if i['job'] == 'Director':
            L.append(i['name'])
            break
    return L
# %%
movies['crew'] = movies['crew'].apply(get_director)
movies.head(3)


# %%
# so my overview column consists of the full string and i want to convert it into the list of words so i used the lambda function and split it 
movies['overview'] = movies['overview'].apply(lambda x: x.split())
# %%
# now removing the spaces between the names in the cast, crew, genres and keywords column because if we have space then it will consider it as two different words and it will not give us the correct recommendation
movies['genres'] = movies['genres'].apply(lambda x : [i.replace(" ","") for i in x])
movies['keywords'] = movies['keywords'].apply(lambda x: [i.replace(" ","") for i in x])
movies['cast'] = movies['cast'].apply(lambda x :[i.replace(" ","") for i in x])
movies['crew'] = movies['crew'].apply(lambda x :[i.replace(" ","") for i in x])

# %%
movies.head(5)
# %%
#concat all the required columns into a single column called tags and then we will convert it into a string and then we will use it for the recommendation system
movies['tags'] = movies['overview'] + movies['genres'] + movies['keywords'] + movies['cast'] + movies['crew']
movies.head(5)

# %%
final_movies = movies[['movie_id','title','tags']]
# %%
final_movies.to_csv('Final_Movies.csv', index=False)
# %%
#now making the whole tag column into a string because we want to use it for the recommendation system and for that we will use the lambda function and join it with space
final_movies['tags'] = final_movies['tags'].apply(lambda x: " ".join(x))
# %%
#now we will convert all in tags in lower case
final_movies['tags'] = final_movies['tags'].apply(lambda x: x.lower())
# %%
#transforming all the tags into vectors with help of sklearn and we are setting 5000 most frequent word from the tags
cv = CountVectorizer(max_features = 5000, stop_words = 'english')
vectors = cv.fit_transform(final_movies['tags']).toarray()
# %%
#will remove or get rid of the same meaning words like actor and actors with the help of nltk using steaming

ps = PorterStemmer()

def stem(text):
    y = []
    for i in text.split():
        y.append(ps.stem(i))
    return " ".join(y)

# %%
final_movies['tags'] = final_movies['tags'].apply(stem)
# %%
#we are aligning the vectors on the basis of similarity rather than the distance since we have big multidimensional array
similarity = cosine_similarity(vectors)
# %%
#making the final function that fetches the indexing then calculating the distance and giving the first 5 top similar movies
def recommendation(movie):
    movie_index = final_movies[final_movies['title']==movie].index[0]
    distance = similarity[movie_index]
    movies_list = sorted(list(enumerate(distance)),reverse = True, key = lambda x:x [1])[1:6]
    for i in movies_list:
        print(final_movies.iloc[i[0]].title)

# %%
recommendation('Spider-Man')
# %%
pickle.dump(final_movies.to_dict(), open('Final_Movies.pkl', 'wb'))
pickle.dump(similarity.to_dict(),open('Similarity.pkl', 'wb'))

# %%
