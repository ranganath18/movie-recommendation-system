# Movie Recommendation System (Collaborative Filtering)

A modular movie recommendation engine built with Python, Pandas, SciPy, scikit-learn and Streamlit, using the MovieLens Latest Small dataset.

## 1. Overview

The system learns from historical user ratings, computes cosine similarities between movies and between users, predicts ratings for unrated movies, falls back to a Bayesian popularity score for cold-start users, and serves recommendations through a Streamlit app.

**Key points**

- **Modular code:** data loading, preprocessing, similarity, recommendation, evaluation, model serving and UI are separate modules.
- **Sparse matrices:** the user-item matrix (about 98.3% sparse) is stored with `scipy.sparse.csr_matrix`.
- **No data leakage:** test ratings are never used when computing similarities or fitting the model.
- **Two collaborative filtering methods:**
  - Item-based CF: movie-to-movie cosine similarity.
  - User-based CF: user-to-user similarity with a peer neighborhood.
- **Cold-start fallback:** an IMDb-style Bayesian weighted rating, computed on training data only.
- **Evaluation:** RMSE, MAE, Precision@10, Recall@10 and catalog coverage.
- **Web app:** Streamlit interface for movie search and personalized recommendations.

## 2. Project Structure

```text
movie-recommendation-system/
|-- dataset/                  # MovieLens CSVs and train/test splits
|-- notebooks/                # Step-by-step Jupyter notebooks (01-05)
|-- src/
|   |-- data_loader.py        # Data loading and summary statistics
|   |-- preprocessing.py      # Cleaning, filtering, sparse matrix, splitting
|   |-- similarity.py         # Item and user cosine similarity
|   |-- recommender.py        # MovieRecommender (item-based, user-based, cold-start)
|   |-- evaluation.py         # RMSE, MAE, Precision@K, Recall@K, coverage
|   |-- model_training.py     # Training pipeline and model serialization
|   `-- visualizations.py     # Matplotlib / Seaborn charts
|-- models/                   # Serialized model (recommender_model.joblib)
|-- visualizations/           # Generated charts
|-- app/streamlit_app.py      # Streamlit dashboard
|-- tests/test_recommender.py # 15 unit tests
|-- requirements.txt
|-- main.py                   # End-to-end runner
`-- README.md
```

## 3. Technology Stack

| Area | Tools |
|---|---|
| Language | Python 3.10+ |
| Data | Pandas, NumPy |
| Sparse computation | SciPy |
| Machine learning | scikit-learn (cosine similarity) |
| Visualization | Matplotlib, Seaborn |
| Model serialization | Joblib |
| Testing | Pytest |
| Web interface | Streamlit |

## 4. Setup

1. Clone the repository and open its folder:

   ```bash
   git clone https://github.com/ranganath18/movie-recommendation-system.git
   cd movie-recommendation-system
   ```

2. (Optional) Create and activate a virtual environment:

   ```bash
   python -m venv venv
   # Windows PowerShell
   .\venv\Scripts\Activate.ps1
   # macOS / Linux
   source venv/bin/activate
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Run the full pipeline:

   ```bash
   python main.py
   ```

   This loads the data, cleans and splits it (80% train, 20% test), fits both models, evaluates them on the held-out data, saves the model to `models/recommender_model.joblib`, generates the charts and prints example recommendations, including a cold-start user.

5. Run the tests:

   ```bash
   python -m pytest -v
   ```

6. Launch the app:

   ```bash
   streamlit run app/streamlit_app.py
   ```

   Open http://localhost:8501 in your browser.

## 5. Method

**Matrix sparsity**

```text
Sparsity = (1 - total_ratings / (unique_users x unique_movies)) x 100
```

**Item-to-item cosine similarity**

```text
cos(r_i, r_j) = (r_i . r_j) / (||r_i|| x ||r_j||)
```

**Item-based prediction** for user u on movie i:

```text
r_hat(u,i) = sum_j( s(i,j) x r(u,j) ) / sum_j( |s(i,j)| )
```

where j ranges over the movies rated by u and s(i,j) is the cosine similarity between movies i and j.

**User-based prediction** using the neighbors N_i(u), the users similar to u who rated movie i:

```text
r_hat(u,i) = mean_r(u) + sum_v( s(u,v) x (r(v,i) - mean_r(v)) ) / sum_v( |s(u,v)| )
```

**Cold-start Bayesian weighted rating** (computed from training data only):

```text
WR = (v / (v + m)) x R + (m / (v + m)) x C
```

- v: number of ratings for the movie
- m: minimum-ratings threshold (75th percentile of rating counts)
- R: the movie's average rating
- C: mean rating across the training catalog (about 3.53)

## 6. Evaluation

Evaluated on 16,223 held-out test ratings (20% split). A movie counts as relevant when its rating is 3.5 or higher.

| Model | RMSE | MAE | Precision@10 | Recall@10 | Catalog coverage |
|---|---|---|---|---|---|
| Item-based CF | 0.9193 | 0.7021 | 0.63% | 0.29% | 11.86% |
| User-based CF | 1.1666 | 0.9820 | 1.87% | 1.15% | 20.10% |

**Observations**

- Item-based CF predicts ratings more accurately (lower RMSE and MAE).
- User-based CF recommends a wider range of movies (higher catalog coverage) and has higher Precision@10 and Recall@10.
- Precision@10 and Recall@10 are low for both methods. This is expected for a sparse dataset with a simple similarity-based approach and a strict relevance threshold, and it leaves room for improvement (see below).

## 7. Tests

The suite has 15 Pytest tests covering data loading, cleaning, filtering, train/test isolation, the sparse matrix, similarity properties, item-based and user-based recommendations, exclusion of already-rated movies, cold-start handling, evaluation metrics, catalog coverage and model save/load.

## 8. Limitations and Future Work

- Built on the small MovieLens dataset (about 100k ratings), so results may not transfer to larger or different data.
- Ranking metrics (Precision@10, Recall@10) are low. Possible improvements: matrix factorization (SVD/ALS), a hybrid model using movie genres and tags, and tuning neighborhood sizes.
- No online or real-user evaluation.

## 9. Author and Credits

**Ranganath Rangam**

- GitHub: [ranganath18](https://github.com/ranganath18)
- Repository: [movie-recommendation-system](https://github.com/ranganath18/movie-recommendation-system)

Dataset: MovieLens, provided by GroupLens Research, University of Minnesota. Licensed under the MIT License.
