# Cinematch AI: Native Desktop Movie Recommendation System

An optimized, scalable movie recommendation system built in Python, using **1 Million ratings** (augmented with high-profile releases up to **2026**) from the MovieLens dataset. It features a standalone, custom-themed Windows desktop GUI.

---

## Key Features

*   **Native Desktop Application**: Built using Python's standard `tkinter` and `ttk` library. Runs locally as a Windows app without needing a web browser or external hosting.
*   **Modern Zinc Dark Theme**: Structured flat UI matching the Zinc/shadcn dark color scheme (charcoal background, off-white text, flat styled list views).
*   **Multithreaded Startup**: The desktop window opens immediately, loading the 1,000,000 rating matrix and training the linear algebra models in a background thread to prevent UI freezing.
*   **Category & Genre Filters**: Interactive checkboxes allow users to filter suggestions dynamically by checking one or more of 18 movie genres.
*   **User History Viewer**: Enter any User ID (1 - 6,040) and click "View User History" to browse their previously rated movies, ratings (stars), and timestamps.
*   **Three Algorithm Strategies**:
    1.  **Truncated SVD (Matrix Factorization)**: Learns abstract user-movie tastes using latent dimensions.
    2.  **Item-Based Collaborative Filtering**: Recommends items using item-to-item Adjusted Cosine Similarity.
    3.  **Content-Based Filtering**: Suggests items by matching the TF-IDF representation of movie genres with user taste profiles.

---

## Codebase Directory Structure

```text
├── data/
│   └── ml-1m/                # MovieLens 1M Dataset + Augmented 2026 movies
│       ├── movies.dat        # Movie catalog (MovieID::Title::Genres)
│       └── ratings.dat       # User ratings logs (UserID::MovieID::Rating::Timestamp)
├── recommender.py            # Mathematical implementation of the 3 recommender algorithms
├── gui_app.py                # Standalone native desktop GUI application
├── explain_math_and_logic.md # Mathematical documentation (equations, matrix bidiagonalization)
├── requirements.txt          # Project python dependencies
└── README.md                 # This file
```

---

## How to Set Up and Run

### Prerequisites
Make sure you have **Python 3.10+** installed on your system.

### 1. Initialize Virtual Environment
Open your terminal in the project directory and run:
```powershell
python -m venv .venv
```

### 2. Activate Virtual Environment
*   **Windows (PowerShell)**:
    ```powershell
    .venv\Scripts\Activate.ps1
    ```
*   **Windows (CMD)**:
    ```cmd
    .venv\Scripts\activate.bat
    ```

### 3. Install Dependencies
```powershell
.venv\Scripts\pip.exe install -r requirements.txt
```

### 4. Run the Desktop App
```powershell
.venv\Scripts\python.exe gui_app.py
```

---

## Algorithm Performance Metrics

The algorithms were evaluated on a representative test split sample of 5,000 ratings:

| Algorithm Model | Root Mean Squared Error (RMSE) | Mean Absolute Error (MAE) | Training Time (1M ratings) |
| :--- | :---: | :---: | :---: |
| **Item-Based CF** | **0.8916** | **0.6960** | 20.15s |
| **SciPy SVD (Matrix Factorization)** | 0.9613 | 0.7627 | **0.34s** |
| **Content-Based** | 1.0538 | 0.8412 | **0.20s** |

---

## Mathematics Quick Guide

For complete derivations, equations, and trade-off details, see the **[`explain_math_and_logic.md`](file:///c:/Internship/Artificial%20Intelligence-%20Codsoft/Task%204%20%E2%80%93%20Recommendation%20System/explain_math_and_logic.md)** guide.

### Truncated SVD
Decomposes the centered ratings matrix $R_{\text{centered}}$ using SciPy's Lanczos solver:
$$R_{\text{centered}} \approx U_k \Sigma_k V_k^T$$
Reconstructs predictions: $\hat{R}_{\text{centered}} = U_k \Sigma_k V_k^T$ and adds back the user average rating $\bar{r}_u$:
$$\hat{r}_{u,i} = \bar{r}_u + \hat{R}_{\text{centered}}[u_i, i_i]$$

### Item-Based CF
Uses Adjusted Cosine Similarity to capture user rating behavior differences:
$$\text{Sim}(i, j) = \frac{\sum (r_{u,i} - \bar{r}_u)(r_{u,j} - \bar{r}_u)}{\sqrt{\sum (r_{u,i} - \bar{r}_u)^2 \sum (r_{u,j} - \bar{r}_u)^2}}$$

### Content-Based
Maps movie genres to TF-IDF vectors $\vec{v}_m$ and computes User Profile Vectors:
$$\vec{p}_u = \sum_{m \in I_u} (r_{u,m} - \bar{r}_u) \vec{v}_m$$
Matches using Cosine Similarity: $\cos(\theta) = \frac{\vec{p}_u \cdot \vec{v}_c}{\|\vec{p}_u\|_2 \|\vec{v}_c\|_2}$.
