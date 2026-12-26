import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def gauc(users, y, scores):
    """Per-user AUC weighted by impressions; users with a single class are skipped."""
    df = pd.DataFrame({"u": np.asarray(users), "y": np.asarray(y), "s": np.asarray(scores)})
    df["rank"] = df.groupby("u")["s"].rank()  # average ranks handle ties
    df["pos_rank"] = df["rank"] * df["y"]
    g = df.groupby("u").agg(n=("y", "size"), pos=("y", "sum"), rank_sum=("pos_rank", "sum"))
    neg = g["n"] - g["pos"]
    ok = (g["pos"] > 0) & (neg > 0)
    if not ok.any():
        return float("nan")
    g, neg = g[ok], neg[ok]
    auc = (g["rank_sum"] - g["pos"] * (g["pos"] + 1) / 2) / (g["pos"] * neg)
    return float(np.average(auc, weights=g["n"]))


def ndcg_at_k(users, y, scores, k=10, seed=0):
    """Mean NDCG@k over users with at least one positive. Ties are broken at random."""
    df = pd.DataFrame({"u": np.asarray(users), "y": np.asarray(y), "s": np.asarray(scores)})
    df = df.sample(frac=1, random_state=seed).sort_values("s", ascending=False, kind="stable")
    pos = df.groupby("u").cumcount().to_numpy()
    df["dcg"] = np.where(pos < k, df["y"] / np.log2(pos + 2), 0.0)
    g = df.groupby("u").agg(dcg=("dcg", "sum"), n_pos=("y", "sum"))
    g = g[g["n_pos"] > 0]
    ideal = np.concatenate([[0], np.cumsum(1 / np.log2(np.arange(k) + 2))])
    return float((g["dcg"] / ideal[np.minimum(g["n_pos"], k)]).mean())


def ranking_metrics(df, scores):
    u, y = df["user_id"], df["is_effective"]
    return {"AUC": roc_auc_score(y, scores), "GAUC": gauc(u, y, scores), "NDCG@10": ndcg_at_k(u, y, scores)}


def recall_per_user(candidates, truth, k):
    """candidates: user_id, item_id, rank (0-based). truth: relevant user_id, item_id pairs."""
    truth = truth[["user_id", "item_id"]].drop_duplicates()
    hits = truth.merge(candidates[candidates["rank"] < k], on=["user_id", "item_id"])
    n_rel = truth.groupby("user_id").size()
    n_hit = hits.groupby("user_id").size().reindex(n_rel.index, fill_value=0)
    return n_hit / n_rel


def recall_and_hit_at_k(candidates, truth, k):
    recall = recall_per_user(candidates, truth, k)
    return float(recall.mean()), float((recall > 0).mean())


def paired_bootstrap_ci(a, b, n=2000, seed=0):
    """95% interval for mean(a - b), resampling users."""
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    means = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n)]
    return tuple(np.percentile(means, [2.5, 97.5]))
