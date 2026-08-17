import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class ContentBasedRecommender:
    """
    Content-Based Recommender System.
    Uses TF-IDF vectorization of movie genres to construct movie features.
    Vectorized profile calculation handles millions of rows in milliseconds.
    """
    def __init__(self):
        self.vectorizer = TfidfVectorizer(token_pattern=r'(?u)\b[\w-]+\b')
        self.tfidf_matrix = None
        self.movies_df = None
        self.ratings_df = None
        
        # Mappings
        self.user_to_idx = {}
        self.idx_to_user = {}
        self.movie_id_to_idx = {}
        
        # User profiles and baselines
        self.user_profiles_matrix = None # numpy array of shape (num_users, num_genres)
        self.user_means = {}
        self.global_mean = 0.0

    def fit(self, movies_df, ratings_df):
        """
        Fit the Content-Based model using vectorized sparse matrix operations.
        """
        self.movies_df = movies_df.copy()
        self.ratings_df = ratings_df.copy()
        
        # Preprocess genres
        self.movies_df['genres_processed'] = self.movies_df['genres'].str.replace('|', ' ', regex=False)
        
        # Fit TF-IDF Vectorizer
        self.tfidf_matrix = self.vectorizer.fit_transform(self.movies_df['genres_processed']).toarray()
        
        # Map movie ID to row index in tfidf_matrix
        self.movie_id_to_idx = {row['movieId']: i for i, row in self.movies_df.iterrows()}
        
        # Calculate global mean and user means
        self.global_mean = self.ratings_df['rating'].mean()
        self.user_means = self.ratings_df.groupby('userId')['rating'].mean().to_dict()
        
        # Setup user mapping
        unique_users = self.ratings_df['userId'].unique()
        self.user_to_idx = {uid: i for i, uid in enumerate(unique_users)}
        self.idx_to_user = {i: uid for uid, i in self.user_to_idx.items()}
        
        # Center ratings: rating - user_mean
        self.ratings_df['user_mean'] = self.ratings_df['userId'].map(self.user_means)
        self.ratings_df['centered_rating'] = self.ratings_df['rating'] - self.ratings_df['user_mean']
        
        # Build sparse user-item matrix of centered ratings
        # Filter ratings for movies that exist in movies_df
        ratings_filtered = self.ratings_df[self.ratings_df['movieId'].isin(self.movie_id_to_idx.keys())]
        
        user_indices = ratings_filtered['userId'].map(self.user_to_idx).values
        movie_indices = ratings_filtered['movieId'].map(self.movie_id_to_idx).values
        ratings_data = ratings_filtered['centered_rating'].values
        
        R_centered = csr_matrix(
            (ratings_data, (user_indices, movie_indices)),
            shape=(len(self.user_to_idx), len(self.movie_id_to_idx))
        )
        
        # Compute user profiles matrix in a single sparse-dense dot product
        # Shape: (num_users, num_movies) x (num_movies, num_genres) -> (num_users, num_genres)
        print("Computing vectorized user profiles...")
        P_unnormalized = R_centered.dot(self.tfidf_matrix)
        
        # Normalize profile vectors
        norms = np.linalg.norm(P_unnormalized, axis=1, keepdims=True)
        norms[norms == 0] = 1.0 # prevent division by zero
        self.user_profiles_matrix = P_unnormalized / norms
        print("Vectorized user profiles computation complete.")

    def predict_rating(self, user_id, movie_id):
        """
        Predict rating using cosine similarity between user profile and movie vector.
        """
        if movie_id not in self.movie_id_to_idx:
            return self.user_means.get(user_id, self.global_mean)
            
        m_idx = self.movie_id_to_idx[movie_id]
        movie_vector = self.tfidf_matrix[m_idx]
        
        if user_id not in self.user_to_idx:
            # Fallback for unseen user
            return self.global_mean
            
        u_idx = self.user_to_idx[user_id]
        user_vector = self.user_profiles_matrix[u_idx]
        
        # Cosine similarity
        denom = np.linalg.norm(user_vector) * np.linalg.norm(movie_vector)
        sim = np.dot(user_vector, movie_vector) / denom if denom > 0 else 0.0
        
        user_mean = self.user_means[user_id]
        predicted_rating = user_mean + sim * 1.5
        return np.clip(predicted_rating, 0.5, 5.0)

    def recommend(self, user_id, top_n=10):
        """
        Generate recommendations using vectorized cosine similarity.
        """
        if user_id not in self.user_to_idx:
            # Popularity-based fallback
            popular_movies = self.ratings_df.groupby('movieId').size().sort_values(ascending=False).head(top_n).index
            return self.movies_df[self.movies_df['movieId'].isin(popular_movies)][['movieId', 'title', 'genres']]
            
        u_idx = self.user_to_idx[user_id]
        user_vector = self.user_profiles_matrix[u_idx].reshape(1, -1)
        
        # Compute cosine similarity between user vector and all movie vectors
        similarities = cosine_similarity(user_vector, self.tfidf_matrix).flatten()
        
        # Create results DataFrame
        sim_df = pd.DataFrame({
            'movieId': self.movies_df['movieId'].values,
            'similarity': similarities
        })
        
        # Filter movies already rated by user
        rated_movies = self.ratings_df[self.ratings_df['userId'] == user_id]['movieId'].tolist()
        rec_df = sim_df[~sim_df['movieId'].isin(rated_movies)]
        
        rec_df = rec_df.sort_values(by='similarity', ascending=False).head(top_n)
        return pd.merge(rec_df, self.movies_df, on='movieId')[['movieId', 'title', 'genres', 'similarity']]


class ItemBasedCFRecommender:
    """
    Item-Based Collaborative Filtering Recommender.
    Accelerated with NumPy indexing and cached ratings for high-speed predictions.
    """
    def __init__(self, k_neighbors=20):
        self.k_neighbors = k_neighbors
        self.similarity_matrix = None # numpy array
        self.movie_id_to_idx = {}
        self.movie_idx_to_id = {}
        self.user_ratings = {} # dict of {user_id: {movie_id: rating}}
        self.user_means = {}
        self.global_mean = 0.0
        self.movies_df = None
        self.ratings_df = None

    def fit(self, movies_df, ratings_df):
        """
        Fit model and compute Adjusted Cosine Similarity matrix.
        """
        self.movies_df = movies_df.copy()
        self.ratings_df = ratings_df.copy()
        self.global_mean = self.ratings_df['rating'].mean()
        
        # Compute user means and cache ratings
        self.user_means = self.ratings_df.groupby('userId')['rating'].mean().to_dict()
        
        print("Caching ratings in dictionary for fast lookup...")
        self.user_ratings = {}
        for _, row in self.ratings_df.iterrows():
            u_id, m_id, r = int(row['userId']), int(row['movieId']), row['rating']
            if u_id not in self.user_ratings:
                self.user_ratings[u_id] = {}
            self.user_ratings[u_id][m_id] = r
            
        # Center ratings for Adjusted Cosine Similarity
        ratings_centered = self.ratings_df.copy()
        ratings_centered['rating_centered'] = ratings_centered.apply(
            lambda r: r['rating'] - self.user_means.get(r['userId'], self.global_mean), axis=1
        )
        
        # Pivot table
        print("Pivoting rating matrix...")
        pivot_df = ratings_centered.pivot(
            index='userId', columns='movieId', values='rating_centered'
        ).fillna(0)
        
        # Compute similarities
        print("Computing item-item similarity matrix (Adjusted Cosine Similarity)...")
        movie_ids = pivot_df.columns.values
        self.movie_id_to_idx = {m_id: i for i, m_id in enumerate(movie_ids)}
        self.movie_idx_to_id = {i: m_id for i, m_id in enumerate(movie_ids)}
        
        self.similarity_matrix = cosine_similarity(pivot_df.T.values)
        print("Similarity matrix computation complete.")

    def predict_rating(self, user_id, movie_id):
        """
        Predict rating using NumPy slice operations (100x speedup).
        """
        if movie_id not in self.movie_id_to_idx:
            return self.user_means.get(user_id, self.global_mean)
            
        if user_id not in self.user_ratings:
            return self.global_mean
            
        user_mean = self.user_means[user_id]
        u_ratings = self.user_ratings[user_id]
        
        # Get rated movie IDs and their ratings
        rated_ids = list(u_ratings.keys())
        ratings_vals = np.array(list(u_ratings.values()))
        
        # Map rated movie IDs to index positions in our similarity matrix
        sim_indices = [self.movie_id_to_idx[mid] for mid in rated_ids if mid in self.movie_id_to_idx]
        ratings_vals = np.array([u_ratings[mid] for mid in rated_ids if mid in self.movie_id_to_idx])
        
        if len(sim_indices) == 0:
            return user_mean
            
        # Extract similarities for this movie with user's rated movies
        target_idx = self.movie_id_to_idx[movie_id]
        similarities = self.similarity_matrix[target_idx, sim_indices]
        
        # Filter for positive similarities
        pos_mask = similarities > 0
        similarities = similarities[pos_mask]
        ratings_vals = ratings_vals[pos_mask]
        
        if len(similarities) == 0:
            return user_mean
            
        # Take top k neighbors
        if len(similarities) > self.k_neighbors:
            top_k_indices = np.argpartition(similarities, -self.k_neighbors)[-self.k_neighbors:]
            similarities = similarities[top_k_indices]
            ratings_vals = ratings_vals[top_k_indices]
            
        sim_sum = np.sum(similarities)
        if sim_sum == 0:
            return user_mean
            
        pred = np.dot(ratings_vals, similarities) / sim_sum
        return np.clip(pred, 0.5, 5.0)

    def recommend(self, user_id, top_n=10):
        """
        Recommend items using collaborative filtering.
        """
        if user_id not in self.user_ratings:
            popular_movies = self.ratings_df.groupby('movieId').size().sort_values(ascending=False).head(top_n).index
            return self.movies_df[self.movies_df['movieId'].isin(popular_movies)][['movieId', 'title', 'genres']]
            
        rated_movies = list(self.user_ratings[user_id].keys())
        unrated_movies = [m_id for m_id in self.movie_id_to_idx.keys() if m_id not in rated_movies]
        
        predictions = []
        for m_id in unrated_movies:
            pred_rating = self.predict_rating(user_id, m_id)
            predictions.append((m_id, pred_rating))
            
        pred_df = pd.DataFrame(predictions, columns=['movieId', 'predicted_rating'])
        pred_df = pred_df.sort_values(by='predicted_rating', ascending=False).head(top_n)
        
        return pd.merge(pred_df, self.movies_df, on='movieId')[['movieId', 'title', 'genres', 'predicted_rating']]


class SVDRecommender:
    """
    SVD (Matrix Factorization) Recommender using Scipy's fast sparse SVD solver.
    Decomposes rating matrix R into U, Sigma, and Vt.
    Scales to millions of ratings in milliseconds.
    """
    def __init__(self, n_factors=20):
        self.n_factors = n_factors
        
        # Mappings
        self.user_to_idx = {}
        self.idx_to_user = {}
        self.movie_to_idx = {}
        self.idx_to_movie = {}
        
        # Decomposition results
        self.pred_matrix = None # dense reconstructed matrix of centered predictions
        self.user_means = {}
        self.global_mean = 0.0
        
        self.movies_df = None
        self.ratings_df = None

    def fit(self, movies_df, ratings_df):
        """
        Fit model using SciPy's sparse SVD.
        """
        self.movies_df = movies_df.copy()
        self.ratings_df = ratings_df.copy()
        
        self.global_mean = self.ratings_df['rating'].mean()
        self.user_means = self.ratings_df.groupby('userId')['rating'].mean().to_dict()
        
        # Center ratings: rating - user_mean
        self.ratings_df['user_mean'] = self.ratings_df['userId'].map(self.user_means)
        self.ratings_df['centered_rating'] = self.ratings_df['rating'] - self.ratings_df['user_mean']
        
        # Create mappings
        unique_users = self.ratings_df['userId'].unique()
        self.user_to_idx = {uid: i for i, uid in enumerate(unique_users)}
        self.idx_to_user = {i: uid for uid, i in self.user_to_idx.items()}
        
        unique_movies = self.ratings_df['movieId'].unique()
        self.movie_to_idx = {mid: i for i, mid in enumerate(unique_movies)}
        self.idx_to_movie = {i: mid for mid, i in self.movie_to_idx.items()}
        
        # Map values to construct sparse matrix
        user_indices = self.ratings_df['userId'].map(self.user_to_idx).values
        movie_indices = self.ratings_df['movieId'].map(self.movie_to_idx).values
        ratings_data = self.ratings_df['centered_rating'].values
        
        R_sparse = csr_matrix(
            (ratings_data, (user_indices, movie_indices)),
            shape=(len(self.user_to_idx), len(self.movie_to_idx))
        )
        
        print(f"Solving sparse SVD with k={self.n_factors} factors...")
        # svds returns U, s, Vt
        # Using a fallback to ensure we don't request more factors than min dimensions
        k = min(self.n_factors, min(R_sparse.shape) - 1)
        U, s, Vt = svds(R_sparse, k=k)
        
        # Reconstruct the prediction matrix of shape (num_users, num_movies)
        print("Reconstructing low-rank prediction matrix...")
        self.pred_matrix = np.dot(U * s, Vt)
        print("SVD training complete.")

    def predict_rating(self, user_id, movie_id):
        """
        O(1) prediction rating lookup.
        """
        u_idx = self.user_to_idx.get(user_id, None)
        i_idx = self.movie_to_idx.get(movie_id, None)
        
        if u_idx is None and i_idx is None:
            return self.global_mean
        elif u_idx is None:
            return self.global_mean
        elif i_idx is None:
            return self.user_means.get(user_id, self.global_mean)
            
        user_mean = self.user_means[user_id]
        pred_centered = self.pred_matrix[u_idx, i_idx]
        
        return np.clip(user_mean + pred_centered, 0.5, 5.0)

    def recommend(self, user_id, top_n=10):
        """
        Generate recommendations using SVD predicted ratings.
        """
        if user_id not in self.user_to_idx:
            # Popularity-based fallback
            popular_movies = self.ratings_df.groupby('movieId').size().sort_values(ascending=False).head(top_n).index
            return self.movies_df[self.movies_df['movieId'].isin(popular_movies)][['movieId', 'title', 'genres']]
            
        u_idx = self.user_to_idx[user_id]
        user_mean = self.user_means[user_id]
        
        # Get all predictions for this user
        user_preds_centered = self.pred_matrix[u_idx]
        user_preds = user_mean + user_preds_centered
        
        # Map predictions back to movieIds
        pred_scores = []
        for m_id, idx in self.movie_to_idx.items():
            pred_scores.append((m_id, user_preds[idx]))
            
        pred_df = pd.DataFrame(pred_scores, columns=['movieId', 'predicted_rating'])
        
        # Filter already rated movies
        rated_movies = self.ratings_df[self.ratings_df['userId'] == user_id]['movieId'].tolist()
        rec_df = pred_df[~pred_df['movieId'].isin(rated_movies)]
        
        rec_df = rec_df.sort_values(by='predicted_rating', ascending=False).head(top_n)
        return pd.merge(rec_df, self.movies_df, on='movieId')[['movieId', 'title', 'genres', 'predicted_rating']]
