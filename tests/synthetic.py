"""Small KuaiSAR-shaped dataset with a known user-category taste signal. For tests only."""
import os

import numpy as np
import pandas as pd


def write_dataset(path, n_users=300, n_items=600, n_rows=30000, seed=0):
    r = np.random.default_rng(seed)
    pd.DataFrame({
        "user_id": range(n_users),
        "onehot_feat1": r.integers(0, 3, n_users), "onehot_feat2": r.integers(0, 8, n_users),
        "search_active_level": r.integers(0, 5, n_users), "rec_active_level": r.integers(0, 5, n_users),
    }).to_csv(os.path.join(path, "user_features.csv"), index=False)
    category = r.integers(1, 9, n_items)
    # Two caption words tied to the category, one random word.
    caption = [f"[{c * 10 + r.integers(3)}, {c * 10 + r.integers(3)}, {r.integers(100, 200)}]" for c in category]
    pd.DataFrame({
        "item_id": range(n_items), "author_id": r.integers(1, 100, n_items), "first_level_category_id": category,
        "second_level_category_id": category * 10, "caption": caption,
    }).to_csv(os.path.join(path, "item_features.csv"), index=False)

    u, i = r.integers(0, n_users, n_rows), r.integers(0, n_items, n_rows)
    duration = r.integers(5000, 120000, n_items)[i].astype(float)
    liked = u % 8 + 1 == category[i]
    completion = r.beta(1, 1, n_rows) * np.where(liked, 2.0, 0.9) * (40000 / duration) ** 0.3
    pd.DataFrame({
        "user_id": u, "item_id": i, "timestamp": 1.68e12 + r.integers(0, 5000, n_rows) * 1000.0,
        "playing_time": completion * duration, "duration_ms": duration,
        "like": (r.random(n_rows) < 0.02).astype(int), "follow": 0, "forward": 0,
    }).to_csv(os.path.join(path, "rec_inter.csv"), index=False)
