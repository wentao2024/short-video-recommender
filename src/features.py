from src.config import Config

LABEL = Config.LABEL_COL
STATS = {
    "item": ["item_id"],
    "author": ["author_id"],
    "user": ["user_id"],
    "user_category": ["user_id", "category_id"],
    "user_author": ["user_id", "author_id"],
}

CONTEXT_FEATURES = Config.USER_FEAT_COLS + ["duration_ms"]
ITEM_FEATURES = ["category_id", "item_cnt", "item_rate", "author_cnt", "author_rate"]
CROSS_FEATURES = [
    "user_cnt", "user_rate", "user_category_cnt", "user_category_rate",
    "user_author_cnt", "user_author_rate", "cf_score",
]
ALL_FEATURES = CONTEXT_FEATURES + ITEM_FEATURES + CROSS_FEATURES


class FeatureSnapshot:
    """Impression counts and smoothed effective-view rates, frozen at a point in time.

    Fit it only on interactions that happened before the rows passed to `transform`.
    Because no row ever contributes to its own features, labels cannot leak.
    """

    def __init__(self, recall, tower=None):
        self.recall, self.tower = recall, tower  # both fitted on the same history

    def fit(self, history):
        prior = history[LABEL].mean()
        self.prior = prior
        self.tables = {}
        for name, keys in STATS.items():
            g = history.groupby(keys)[LABEL].agg(["size", "sum"])
            g[f"{name}_cnt"] = g["size"]
            g[f"{name}_rate"] = (g["sum"] + Config.SMOOTHING * prior) / (g["size"] + Config.SMOOTHING)
            self.tables[name] = g[[f"{name}_cnt", f"{name}_rate"]].reset_index()
        return self

    def transform(self, df):
        out = df[["user_id", "item_id"] + Config.USER_FEAT_COLS + Config.ITEM_FEAT_COLS]
        for name, keys in STATS.items():
            out = out.merge(self.tables[name], on=keys, how="left")
            out[f"{name}_cnt"] = out[f"{name}_cnt"].fillna(0)
            out[f"{name}_rate"] = out[f"{name}_rate"].fillna(self.prior)
        out["cf_score"] = self.recall.score_pairs(out["user_id"], out["item_id"])
        columns = list(ALL_FEATURES)
        if self.tower:
            out["tt_score"] = self.tower.score_pairs(out["user_id"], out["item_id"])
            columns.append("tt_score")
        return out[columns].set_axis(df.index)
