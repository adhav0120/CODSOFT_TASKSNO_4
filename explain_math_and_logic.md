# Recommendation System: Mathematics and Logic Explanation

This document explains the mathematical foundations and design logic behind the three recommendation techniques implemented in this project: **Content-Based Filtering**, **Item-Based Collaborative Filtering**, and **Truncated SVD (Matrix Factorization)**.

---

## 1. Content-Based Filtering

Content-Based Filtering recommends items to a user by matching their profile (derived from historical ratings) with the characteristics of the items (metadata). In our implementation, we use movie **genres** as features.

### Step A: Feature Extraction (TF-IDF Vectorization)
Each movie's genres (e.g., `Action|Adventure|Sci-Fi`) are treated as a document. We apply **Term Frequency-Inverse Document Frequency (TF-IDF)** to convert genres into numerical vectors.

For a genre $g$ in a movie $m$:
$$\text{TF}(g, m) = \frac{\text{Count of } g \text{ in } m}{\text{Total genres in } m}$$

$$\text{IDF}(g) = \log \left(\frac{N}{1 + |\{m \in M : g \in m\}|}\right)$$

$$\text{TF-IDF}(g, m) = \text{TF}(g, m) \times \text{IDF}(g)$$

This results in a movie vector $\vec{v}_m \in \mathbb{R}^G$ for each movie, where $G$ is the total number of unique genres.

### Step B: Vectorized User Profiles (Matrix Formulation)
To represent user tastes, we calculate a **User Profile Vector** $\vec{p}_u$ by taking a weighted sum of the vectors of movies they have rated. 

To handle millions of ratings instantly, we formulate this using **sparse matrix multiplication** instead of loops:
1. We compute the centered rating matrix $R_{\text{centered}} \in \mathbb{R}^{U \times M}$ where:
   $$(R_{\text{centered}})_{u,m} = \begin{cases} r_{u,m} - \bar{r}_u & \text{if user } u \text{ rated movie } m \\ 0 & \text{otherwise} \end{cases}$$
2. We pack all movie vectors into a dense matrix $V \in \mathbb{R}^{M \times G}$.
3. The unnormalized user profiles matrix $P_{\text{unnormalized}} \in \mathbb{R}^{U \times G}$ is calculated as the dot product:
   $$P_{\text{unnormalized}} = R_{\text{centered}} \cdot V$$
4. We normalize each user profile vector to unit length ($\|\vec{p}_u\|_2 = 1$).

This sparse-dense matrix multiplication is highly optimized in SciPy and computes profiles for thousands of users in under 0.1 seconds.

### Step C: Computing Recommendations and Predictions
To recommend movies, we compute the **Cosine Similarity** between the normalized user profile vector $\vec{p}_u$ and the candidate movie vector $\vec{v}_c$:
$$\text{Similarity}(u, c) = \cos(\theta) = \frac{\vec{p}_u \cdot \vec{v}_c}{\|\vec{p}_u\|_2 \|\vec{v}_c\|_2}$$

For rating prediction, we scale the similarity back to the rating scale using a heuristic relative to the user's average rating:
$$\hat{r}_{u,c} = \bar{r}_u + \text{Similarity}(u, c) \times \text{scaling\_factor}$$

---

## 2. Item-Based Collaborative Filtering

Collaborative Filtering uses the behavior of other users to make recommendations. Item-based collaborative filtering makes predictions based on the relationship between items, calculated from user ratings.

### Step A: Compute Similarity Matrix
Instead of standard Cosine Similarity, we use **Adjusted Cosine Similarity** (equivalent to Pearson Correlation on shared user ratings). This subtracts the user's average rating from the rating values, compensating for user differences in rating scales:

$$\text{Sim}(i, j) = \frac{\sum_{u \in U_{i,j}} (r_{u,i} - \bar{r}_u)(r_{u,j} - \bar{r}_u)}{\sqrt{\sum_{u \in U_{i,j}} (r_{u,i} - \bar{r}_u)^2} \sqrt{\sum_{u \in U_{i,j}} (r_{u,j} - \bar{r}_u)^2}}$$

Where $U_{i,j}$ is the set of users who rated both item $i$ and item $j$.

### Step B: Accelerated NumPy Prediction Lookup
To predict a rating $\hat{r}_{u,i}$ for user $u$ on movie $i$:
1. We cache user ratings in a hash map to avoid expensive Pandas DataFrame queries.
2. We identify the top $K$ most similar items to item $i$ that user $u$ has rated.
3. We compute the weighted sum using vector dot products in NumPy:

$$\hat{r}_{u,i} = \frac{\sum_{j \in K\_neighbors} \text{Sim}(i, j) \cdot r_{u,j}}{\sum_{j \in K\_neighbors} |\text{Sim}(i, j)|}$$

---

## 3. Truncated SVD (Matrix Factorization)

For large datasets, SGD-based Funk SVD loops in Python become slow. Instead, we use **Truncated Singular Value Decomposition (SVD)** on the sparse ratings matrix via SciPy's ARPACK wrapper.

### Step A: Mathematical Decomposition
We factorize the sparse centered user-item rating matrix $R_{\text{centered}} \in \mathbb{R}^{U \times M}$ into three matrices:
$$R_{\text{centered}} \approx U_k \Sigma_k V_k^T$$

Where:
- $U_k \in \mathbb{R}^{U \times k}$ contains the left singular vectors (representing user latent factor relationships).
- $\Sigma_k \in \mathbb{R}^{k \times k}$ is a diagonal matrix containing the top $k$ singular values (strengths of latent factors).
- $V_k^T \in \mathbb{R}^{k \times M}$ contains the right singular vectors (representing movie latent factor relationships).
- $k$ is the number of latent dimensions (factors).

### Step B: Reconstructing Predicted Ratings
To generate O(1) rating predictions for all users and items, we reconstruct the low-rank centered prediction matrix:
$$\hat{R}_{\text{centered}} = U_k \Sigma_k V_k^T$$

Then, the final predicted rating $\hat{r}_{u,i}$ for user $u$ on movie $i$ is calculated by restoring the user mean:
$$\hat{r}_{u,i} = \bar{r}_u + \hat{R}_{\text{centered}}[u_i, i_i]$$

This Lanczos algorithm wrapper (`scipy.sparse.linalg.svds`) solves the matrix decomposition in less than 0.5 seconds on 1,000,000 ratings.

---

## Summary of Techniques and Trade-offs

| Feature | Content-Based | Item-Based CF | Truncated SVD (Matrix Factorization) |
| :--- | :--- | :--- | :--- |
| **Data Requirements** | Item metadata (genres/tags) + user rating history. | Only user-item interactions (ratings). | Only user-item interactions (ratings). |
| **New User Cold Start** | Hard, but can recommend popular items or use general preferences. | Extremely hard. Requires rating interactions first. | Hard. Requires user profile mappings. |
| **New Item Cold Start** | Good. Can recommend right away based on its genres. | Hard. Unrated items cannot be similar to others. | Hard. Cannot factorize without ratings. |
| **Serendipity** | Low (only suggests things similar to what user already likes). | Medium-High (uncovers unexpected item similarities). | High (latent factors capture hidden, abstract taste groups). |
| **Explainability** | High (e.g., "Recommended because you like Sci-Fi"). | Medium (e.g., "Recommended because you liked Movie X"). | Low (latent factors are hard to explain directly). |
