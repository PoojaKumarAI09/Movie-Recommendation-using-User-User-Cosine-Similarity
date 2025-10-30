import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# -----------------------------
# Config
# -----------------------------
DATA_RATINGS_PATH = "../data/ratings.csv"          # full MovieLens file (if present)
FALLBACK_RATINGS_PATH = "../data/ratings_sample.csv"  # tiny sample for quick test
DATA_MOVIES_PATH = "../data/movies.csv"            # optional (MovieLens titles)
RESULTS_DIR = "../results"

TOP_N = 5         # how many items to recommend
TOP_K = 10        # how many nearest neighbors to use
CLAMP_MIN = 0.5   # MovieLens typical bounds (0.5–5.0)
CLAMP_MAX = 5.0

# -----------------------------
# Utilities
# -----------------------------
def ensure_results():
    os.makedirs(RESULTS_DIR, exist_ok=True)

def load_ratings_and_movies():
    """
    Load ratings (required) and movies (optional).
    Returns:
        ratings_df (userId, movieId, rating)
        movies_df or None  (movieId, title)
        used_file (str)     which ratings file was used
    """
    ratings_path = DATA_RATINGS_PATH if os.path.exists(DATA_RATINGS_PATH) else FALLBACK_RATINGS_PATH
    if not os.path.exists(ratings_path):
        raise FileNotFoundError(
            f"Could not find ratings at {DATA_RATINGS_PATH} or fallback {FALLBACK_RATINGS_PATH}."
        )

    ratings = pd.read_csv(ratings_path)
    needed = {"userId", "movieId", "rating"}
    if not needed.issubset(ratings.columns):
        raise ValueError(f"Ratings file must contain columns {needed}, got {ratings.columns.tolist()}.")

    ratings = ratings[["userId", "movieId", "rating"]].copy()
    ratings["userId"] = ratings["userId"].astype(int)
    ratings["movieId"] = ratings["movieId"].astype(int)
    ratings["rating"]  = ratings["rating"].astype(float)

    movies = None
    if os.path.exists(DATA_MOVIES_PATH):
        m = pd.read_csv(DATA_MOVIES_PATH)
        if {"movieId", "title"}.issubset(m.columns):
            movies = m[["movieId", "title"]].copy()
            movies["movieId"] = movies["movieId"].astype(int)

    return ratings, movies, os.path.basename(ratings_path)

def build_user_item_matrix(ratings: pd.DataFrame) -> pd.DataFrame:
    """
    Build dense user×movie matrix with zeros for missing ratings.
    Index = userId, Columns = movieId
    """
    mat = ratings.pivot(index="userId", columns="movieId", values="rating").fillna(0.0)
    return mat

def mean_center_rows(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Mean-center each row over NON-ZERO ratings only.
    Returns:
      centered: same shape as mat (float)
      row_means: shape (n_rows,)
    """
    # counts and sums per row for non-zero entries
    counts = (mat != 0).sum(axis=1)                    # (n_rows,)
    sums   = mat.sum(axis=1)                           # (n_rows,)

    # safe division: if count==0 => mean = 0
    row_means = np.divide(
        sums.astype(float),
        counts,
        out=np.zeros_like(sums, dtype=float),
        where=counts != 0
    )                                                   # (n_rows,)

    centered = mat.astype(float) - row_means[:, None]   # broadcast
    # keep zeros where original had no rating
    centered[mat == 0] = 0.0
    return centered, row_means

def cosine_similarity_rows(centered: np.ndarray) -> np.ndarray:
    """
    Cosine similarity across rows. Handles zero-norm rows.
    """
    norms = np.linalg.norm(centered, axis=1)            # (n_rows,)
    norms = np.where(norms == 0, 1e-12, norms)          # avoid /0
    sim = centered @ centered.T / (norms[:, None] * norms[None, :])
    return np.clip(sim, -1.0, 1.0)

def topk_neighbors(sim_row: np.ndarray, user_index: int, k: int) -> np.ndarray:
    """
    Indices of top-k most similar rows to user_index (exclude self).
    """
    sims = sim_row.copy()
    sims[user_index] = -np.inf
    k = min(k, len(sims) - 1) if len(sims) > 1 else 0
    if k <= 0:
        return np.array([], dtype=int)
    idx = np.argpartition(-sims, kth=k-1)[:k]
    idx = idx[np.argsort(-sims[idx])]
    return idx

def predict_ratings_for_user(u_idx: int,
                             R: np.ndarray,
                             centered: np.ndarray,
                             row_means: np.ndarray,
                             sim: np.ndarray,
                             k_neighbors: int,
                             min_neighbors: int = 2) -> np.ndarray:
    """
    Predict ratings for all items for user u_idx using top-K neighbor weighted deviations.
    Only predicts for items the user hasn't rated (R[u_idx, m] == 0).
    """
    neighbors = topk_neighbors(sim[u_idx], u_idx, k_neighbors)
    preds = R[u_idx].astype(float).copy()

    for m in range(R.shape[1]):
        if R[u_idx, m] != 0:
            continue

        num, den, used = 0.0, 0.0, 0
        for v in neighbors:
            rv = R[v, m]
            if rv == 0:
                continue
            num += sim[u_idx, v] * (rv - row_means[v])
            den += abs(sim[u_idx, v])
            used += 1

        if used >= min_neighbors and den > 1e-12:
            preds[m] = row_means[u_idx] + num / den
        else:
            # fallback: user mean
            preds[m] = row_means[u_idx]

    return np.clip(preds, CLAMP_MIN, CLAMP_MAX)

def recommend_top_n(u_id: int,
                    mat: pd.DataFrame,
                    sim: np.ndarray,
                    centered: np.ndarray,
                    row_means: np.ndarray,
                    n_rec: int,
                    k_neighbors: int,
                    movies_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    Recommend top-N unseen items for a given userId in mat.index.
    Returns DataFrame with movieId, predicted_rating, (optional) title.
    """
    if u_id not in mat.index:
        raise ValueError(f"userId {u_id} not found.")
    u_idx = mat.index.get_loc(u_id)
    R = mat.values
    preds = predict_ratings_for_user(u_idx, R, centered, row_means, sim, k_neighbors)

    # mask already-rated
    rated_mask = R[u_idx] != 0
    preds[rated_mask] = -np.inf

    n = min(n_rec, preds.size - rated_mask.sum())
    if n <= 0:
        return pd.DataFrame(columns=["movieId", "predicted_rating", "title"] if movies_df is not None else ["movieId", "predicted_rating"])

    top_idx = np.argpartition(-preds, kth=n-1)[:n]
    top_idx = top_idx[np.argsort(-preds[top_idx])]

    movie_ids = mat.columns.values[top_idx]
    scores = preds[top_idx]

    out = pd.DataFrame({"movieId": movie_ids, "predicted_rating": scores})
    if movies_df is not None:
        out = out.merge(movies_df, on="movieId", how="left")
        # reorder cols nicely
        out = out[["movieId", "title", "predicted_rating"]]
    return out

def save_similarity(sim: np.ndarray, user_index: pd.Index, out_csv: str, out_png: str):
    # CSV with userId index/columns
    sim_df = pd.DataFrame(sim, index=user_index, columns=user_index)
    sim_df.to_csv(out_csv, index=True)

    # Heatmap
    plt.figure(figsize=(6, 5))
    plt.imshow(sim, cmap="viridis", aspect="auto")
    plt.colorbar(label="User–User Cosine Similarity")
    plt.title("User Similarity Heatmap")
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()

# -----------------------------
# Main
# -----------------------------
if __name__ == "__main__":
    ensure_results()

    ratings, movies, used_file = load_ratings_and_movies()
    print(f"Loaded ratings: {used_file}  rows={len(ratings)}  "
          f"users={ratings.userId.nunique()}  movies={ratings.movieId.nunique()}")

    # Build matrix
    mat = build_user_item_matrix(ratings)
    R = mat.values

    # Center & similarity
    centered, row_means = mean_center_rows(R)
    sim = cosine_similarity_rows(centered)

    # Save similarity artifacts
    save_similarity(sim,
                    user_index=mat.index,
                    out_csv=f"{RESULTS_DIR}/user_similarity.csv",
                    out_png=f"{RESULTS_DIR}/similarity_heatmap.png")

    # Demo recommendations for the first user in index
    demo_user = int(mat.index[0])
    recs = recommend_top_n(demo_user, mat, sim, centered, row_means,
                           n_rec=TOP_N, k_neighbors=TOP_K, movies_df=movies)
    out_path = f"{RESULTS_DIR}/topk_recs_user_{demo_user}.csv"
    recs.to_csv(out_path, index=False)

    print("Saved:")
    print(f" - {RESULTS_DIR}/user_similarity.csv")
    print(f" - {RESULTS_DIR}/similarity_heatmap.png")
    print(f" - {out_path}")
