import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import Config
from src.features import FeatureSnapshot
from src.two_tower import TwoTowerRecall

LABEL = Config.LABEL_COL


def _top_k_per_row(m, k):
    """Keep the k largest entries in each row of a CSR matrix, ordered by value."""
    m = m.tocsr()
    rows = np.repeat(np.arange(m.shape[0]), np.diff(m.indptr))
    order = np.lexsort((-m.data, rows))
    rows, cols, vals = rows[order], m.indices[order], m.data[order]
    rank = np.arange(len(rows)) - m.indptr[rows]
    keep = rank < k
    return rows[keep], cols[keep], vals[keep]


class RecallModel:
    """ItemCF with shrunk cosine similarity, topped up with popular items."""

    def __init__(self, min_item_count=Config.CF_MIN_ITEM_COUNT, shrinkage=Config.CF_SHRINKAGE):
        self.min_item_count = min_item_count
        self.shrinkage = shrinkage

    def fit(self, df):
        self.seen = df[["user_id", "item_id"]].drop_duplicates()
        pos = df[df[LABEL] == 1].drop_duplicates(["user_id", "item_id"], keep="last")
        counts = pos["item_id"].value_counts()
        self.popular_items = counts.index.to_numpy()

        self.users = pd.Index(df["user_id"].unique())
        self.items = pd.Index(counts.index[counts >= self.min_item_count])
        pos = pos[pos["item_id"].isin(self.items)]

        x = self._matrix(pos.groupby("user_id").tail(Config.CF_MAX_HISTORY))
        self.sim = self._neighbours(x)

        # scores[u, i] = sum of sim(j, i) over the user's recent positives j
        query = self._matrix(pos.groupby("user_id").tail(Config.CF_QUERY_HISTORY))
        self.scores = (query @ self.sim).tocsr()
        return self

    def _matrix(self, pos):
        rows, cols = self.users.get_indexer(pos["user_id"]), self.items.get_indexer(pos["item_id"])
        return sp.csr_matrix((np.ones(len(pos)), (rows, cols)), shape=(len(self.users), len(self.items)))

    def _neighbours(self, x, chunk=20000):
        """sim(i, j) = c / sqrt(n_i * n_j) * c / (c + shrinkage), where c = co-occurrence count.

        The cosine removes popularity bias; the shrinkage discounts pairs with little evidence.
        """
        n = np.maximum(np.asarray(x.sum(axis=0)).ravel(), 1)
        xt, parts = x.T.tocsr(), []
        for start in range(0, len(self.items), chunk):
            block = (xt[start:start + chunk] @ x).tocoo()
            off_diag = block.row + start != block.col
            row, col, c = block.row[off_diag], block.col[off_diag], block.data[off_diag]
            sim = c / np.sqrt(n[row + start] * n[col]) * c / (c + self.shrinkage)
            block = sp.csr_matrix((sim, (row, col)), shape=block.shape)
            r, c, v = _top_k_per_row(block, Config.CF_NEIGHBORS)
            parts.append(sp.csr_matrix((v, (r, c)), shape=block.shape))
        return sp.vstack(parts, format="csr") if parts else sp.csr_matrix((0, 0))

    def score_pairs(self, user_ids, item_ids):
        u, i = self.users.get_indexer(user_ids), self.items.get_indexer(item_ids)
        out, ok = np.zeros(len(u)), (u >= 0) & (i >= 0)
        if ok.any():
            out[ok] = np.asarray(self.scores[u[ok], i[ok]]).ravel()
        return out

    def retrieve(self, user_ids, n=Config.RECALL_CANDIDATES_NUM, use_cf=True):
        """Top-n unseen items per user, as a frame of user_id, item_id, rank."""
        user_ids = pd.unique(np.asarray(user_ids))
        seen = self.seen[self.seen["user_id"].isin(user_ids)]
        max_seen = int(seen.groupby("user_id").size().max()) if len(seen) else 0
        parts = []
        if use_cf:
            known = user_ids[self.users.get_indexer(user_ids) >= 0]
            rows, cols, _ = _top_k_per_row(self.scores[self.users.get_indexer(known)], n + max_seen)
            parts.append(pd.DataFrame({"user_id": known[rows], "item_id": self.items.to_numpy()[cols]}))
        seen_by_user = seen.groupby("user_id")["item_id"].agg(set).to_dict()
        cf_by_user = parts[0].groupby("user_id")["item_id"].agg(list).to_dict() if parts else {}

        out_u, out_i, out_r = [], [], []
        for u in user_ids:
            used, picked = set(seen_by_user.get(u, ())), []
            for source in (cf_by_user.get(u, ()), self.popular_items):
                for item in source:
                    if len(picked) == n:
                        break
                    if item not in used:
                        used.add(item)
                        picked.append(item)
            out_u += [u] * len(picked)
            out_i += picked
            out_r += range(len(picked))
        return pd.DataFrame({"user_id": out_u, "item_id": out_i, "rank": out_r})


def interleave(first, second, n=Config.RECALL_CANDIDATES_NUM):
    """Alternate between two ranked candidate lists, dropping duplicates."""
    both = pd.concat([first.assign(slot=2 * first["rank"]), second.assign(slot=2 * second["rank"] + 1)])
    both = both.sort_values(["user_id", "slot"]).drop_duplicates(["user_id", "item_id"])
    both["rank"] = both.groupby("user_id").cumcount()
    return both.loc[both["rank"] < n, ["user_id", "item_id", "rank"]].reset_index(drop=True)


class RoughRanker:
    """Cheap linear model on a few features; only has to keep good items in the running."""

    FEATURES = ["duration_ms", "item_cnt", "item_rate", "author_rate", "user_category_rate", "cf_score"]

    def __init__(self):
        self.model = make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(max_iter=500))

    def _x(self, x):
        x = x[self.FEATURES + [c for c in ("tt_score",) if c in x]].copy()
        x[["duration_ms", "item_cnt"]] = np.log1p(x[["duration_ms", "item_cnt"]])
        return x

    def fit(self, x, y):
        self.model.fit(self._x(x), y)
        return self

    def predict(self, x):
        return self.model.predict_proba(self._x(x))[:, 1]


class FineRanker:
    CATEGORICAL = ["onehot_feat1", "onehot_feat2", "category_id"]

    def __init__(self, features=None):
        self.features = features  # None = every column of the training frame
        self.model = lgb.LGBMClassifier(
            n_estimators=200, learning_rate=0.05, num_leaves=31, min_child_samples=50,
            random_state=Config.SEED, verbose=-1)

    def fit(self, x, y):
        self.features = list(self.features or x.columns)
        cats = [c for c in self.CATEGORICAL if c in self.features]
        self.model.fit(x[self.features], y, categorical_feature=cats)
        return self

    def predict(self, x):
        return self.model.predict_proba(x[self.features])[:, 1]


class FullPipeline:
    def __init__(self, items=None, tower_args=None):
        """Pass `items` (from load_item_content) to add the two-tower recall channel."""
        self.items, self.tower_args = items, tower_args or {}
        self.tower = None

    def train(self, history, ranker_train):
        # Training rows always come after the history behind their features.
        self._fit_snapshot(history)
        self.impressions = self.features.transform(ranker_train), ranker_train[LABEL]
        # The funnel ranks recalled videos, so its rankers train on recalled videos.
        # Training them on impressions instead causes sample selection bias.
        cands = self.label_candidates(ranker_train)
        self.rough, self.fine = self.fit_rankers(self._candidate_features(cands), cands[LABEL])
        # For serving, refresh recall and features with everything known before the test period.
        self._fit_snapshot(pd.concat([history, ranker_train]))
        return self

    def _fit_snapshot(self, df):
        self.recall = RecallModel().fit(df)
        if self.items is not None:
            self.tower = TwoTowerRecall(self.items, **self.tower_args).fit(df)
        self.features = FeatureSnapshot(self.recall, self.tower).fit(df)
        self.user_table = df[["user_id"] + Config.USER_FEAT_COLS].drop_duplicates("user_id")
        self.item_table = df[["item_id"] + Config.ITEM_FEAT_COLS].drop_duplicates("item_id", keep="last")

    def retrieve(self, user_ids):
        cands = self.recall.retrieve(user_ids)
        return interleave(cands, self.tower.retrieve(user_ids)) if self.tower else cands

    @staticmethod
    def fit_rankers(x, y):
        return RoughRanker().fit(x, y), FineRanker().fit(x, y)

    def label_candidates(self, future):
        """Recall for known users active in `future`; 1 = effectively viewed there, else 0.

        Most zeros were never shown, so they are weak negatives, not proven dislikes.
        """
        users = future["user_id"].unique()
        cands = self.retrieve(users[self.recall.users.get_indexer(users) >= 0])
        positives = future.loc[future[LABEL] == 1, ["user_id", "item_id"]].drop_duplicates()
        cands = cands.merge(positives.assign(**{LABEL: 1}), on=["user_id", "item_id"], how="left")
        cands[LABEL] = cands[LABEL].fillna(0).astype(int)
        return cands

    def _candidate_features(self, cands):
        df = cands[["user_id", "item_id"]].merge(self.user_table, on="user_id", how="left")
        df = df.merge(self.item_table, on="item_id", how="left")
        if self.tower:  # videos with no history: content is known, duration stays missing
            pos = pd.Index(self.items["item_id"]).get_indexer(df["item_id"])
            df["author_id"] = self.items["author_id"][pos]
            df["category_id"] = self.items["category"][pos, 0]
        return self.features.transform(df)

    def score_candidates(self, cands, rankers=None):
        """Attach both rankers' scores to the output of `retrieve`."""
        rough, fine = rankers or (self.rough, self.fine)
        x = self._candidate_features(cands)
        return cands.assign(rough=rough.predict(x), fine=fine.predict(x))

    @staticmethod
    def top_k(cands, score_col, k):
        out = cands.sort_values(["user_id", score_col], ascending=[True, False], kind="stable")
        out = out.groupby("user_id").head(k).copy()
        out["rank"] = out.groupby("user_id").cumcount()
        return out

    def funnel(self, cands):
        return self.top_k(self.top_k(cands, "rough", Config.ROUGH_RANK_NUM), "fine", Config.FINE_RANK_NUM)

    def predict(self, user_ids):
        """Recall -> rough rank -> fine rank. Returns user_id, item_id, rank, score."""
        top = self.funnel(self.score_candidates(self.retrieve(user_ids))).rename(columns={"fine": "score"})
        return top[["user_id", "item_id", "rank", "score"]].reset_index(drop=True)
