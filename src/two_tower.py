import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from src.config import Config

LABEL = Config.LABEL_COL
UNKNOWN, PAD = 1, 0


def _device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


class ItemTower(nn.Module):
    """Content only, with no item ID, so a video that was never shown still gets a useful vector."""

    def __init__(self, sizes, dim):
        super().__init__()
        self.token = nn.Embedding(sizes["token"], dim, padding_idx=PAD)
        self.author = nn.Embedding(sizes["author"], dim)
        self.category = nn.ModuleList([nn.Embedding(n, dim) for n in sizes["category"]])
        self.mlp = nn.Sequential(nn.Linear(dim * (2 + len(self.category)), 2 * dim), nn.ReLU(), nn.Linear(2 * dim, dim))
        for emb in (self.token, self.author, *self.category):
            nn.init.normal_(emb.weight, std=0.05)
        with torch.no_grad():
            self.token.weight[PAD] = 0

    def forward(self, tokens, author, category):
        n_tokens = (tokens != PAD).sum(-1, keepdim=True).clamp(min=1)
        parts = [self.token(tokens).sum(-2) / n_tokens, self.author(author)]
        parts += [emb(category[..., k]) for k, emb in enumerate(self.category)]
        return F.normalize(self.mlp(torch.cat(parts, -1)), dim=-1)


class UserTower(nn.Module):
    """User attributes plus the mean vector of recently enjoyed videos."""

    def __init__(self, sizes, dim):
        super().__init__()
        self.attrs = nn.ModuleList([nn.Embedding(n, 16) for n in sizes["user"]])
        self.mlp = nn.Sequential(nn.Linear(dim + 16 * len(self.attrs), 2 * dim), nn.ReLU(), nn.Linear(2 * dim, dim))

    def forward(self, attrs, history, mask):
        mean = (history * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        x = torch.cat([mean] + [emb(attrs[:, k]) for k, emb in enumerate(self.attrs)], -1)
        return F.normalize(mean + self.mlp(x), dim=-1)


class TwoTowerRecall:
    def __init__(self, items, dim=64, epochs=Config.TT_EPOCHS, batch_size=2048, lr=2e-3,
                 temperature=Config.TT_TEMPERATURE, logq=Config.TT_LOGQ, history_len=20, device=None):
        self.items = items  # output of load_item_content: the catalogue to retrieve from
        self.dim, self.epochs, self.batch_size, self.lr = dim, epochs, batch_size, lr
        self.temperature, self.logq, self.history_len = temperature, logq, history_len
        self.device = device or _device()

    def fit(self, df):
        torch.manual_seed(Config.SEED)
        rng = np.random.default_rng(Config.SEED)
        self._build_inputs(df)
        user, target, start, end = self._training_examples(df)

        freq = np.bincount(target, minlength=len(self.item_index)) / len(target)
        log_q = torch.log(torch.tensor(freq[target], dtype=torch.float32))
        self.item_tower = ItemTower(self.sizes, self.dim).to(self.device)
        self.user_tower = UserTower(self.sizes, self.dim).to(self.device)
        params = [*self.item_tower.parameters(), *self.user_tower.parameters()]
        opt = torch.optim.Adam(params, lr=self.lr)

        self.losses = []
        for _ in range(self.epochs):
            total, batches = 0.0, 0
            order = rng.permutation(len(target))
            for s in range(0, len(order) - self.batch_size + 1, self.batch_size) or [0]:
                b = order[s:s + self.batch_size]
                u = self._encode_users(user[b], start[b], end[b])
                v = self._encode_items(target[b])
                logits = u @ v.T / self.temperature
                if self.logq:  # popular videos are sampled as negatives more often; undo that
                    logits = logits - log_q[b].to(self.device)
                # Other videos this user enjoyed, or copies of the target, are not negatives.
                ub, tb = torch.tensor(user[b]), torch.tensor(target[b])
                same = (ub[:, None] == ub[None]) | (tb[:, None] == tb[None])
                same.fill_diagonal_(False)
                logits = logits.masked_fill(same.to(self.device), -1e9)
                loss = F.cross_entropy(logits, torch.arange(len(b), device=self.device))
                opt.zero_grad()
                loss.backward()
                opt.step()
                total, batches = total + loss.detach(), batches + 1
            self.losses.append(float(total) / batches)
        self._index_catalogue()
        return self

    def _build_inputs(self, df):
        """Vocabularies come from training videos only; anything else maps to UNKNOWN."""
        self.item_index = pd.Index(self.items["item_id"])
        trained = np.unique(self.item_index.get_indexer(df["item_id"].unique()))
        trained = trained[trained >= 0]

        tokens = self.items["tokens"]
        self.sizes = {"category": []}
        flat = tokens[trained].ravel()
        self.tokens, self.sizes["token"] = self._encode(tokens, flat[flat > 0], min_count=5)
        self.tokens[tokens == 0] = PAD
        author = self.items["author_id"]
        self.author, self.sizes["author"] = self._encode(author, author[trained], min_count=2)
        cats = []
        for col in self.items["category"].T:
            codes, size = self._encode(col, col[trained], min_count=1)
            cats.append(codes)
            self.sizes["category"].append(size)
        self.category = np.stack(cats, 1)

        users = df.drop_duplicates("user_id")
        self.user_index = pd.Index(users["user_id"])
        attrs = [pd.factorize(users[c])[0] for c in Config.USER_FEAT_COLS]
        self.user_attrs = np.stack(attrs, 1)
        self.sizes["user"] = [a.max() + 1 for a in attrs]
        self.seen_u = self.user_index.get_indexer(df["user_id"])
        self.seen_i = self.item_index.get_indexer(df["item_id"])

    @staticmethod
    def _encode(values, train_values, min_count):
        vocab, counts = np.unique(train_values, return_counts=True)
        vocab = vocab[counts >= min_count]
        if not len(vocab):
            return np.full(values.shape, UNKNOWN, dtype=np.int32), 2
        pos = np.searchsorted(vocab, values).clip(max=len(vocab) - 1)
        return np.where(vocab[pos] == values, pos + 2, UNKNOWN).astype(np.int32), len(vocab) + 2

    def _training_examples(self, df):
        """One example per effective view, using only the views that came strictly before it."""
        pos = df[df[LABEL] == 1].sort_values(["user_id", "timestamp"], kind="stable")
        self.hist_items = self.item_index.get_indexer(pos["item_id"])
        user = self.user_index.get_indexer(pos["user_id"])
        row = pd.Series(np.arange(len(pos)))
        # Videos sent in one request share a timestamp, so none may be in another's history.
        end = row.groupby([user, pos["timestamp"].to_numpy()]).transform("min").to_numpy()
        first = row.groupby(user).transform("min").to_numpy()
        self.user_hist = np.zeros((len(self.user_index), 2), dtype=np.int64)
        g = row.groupby(user).agg(["min", "max"])
        self.user_hist[g.index] = np.stack([g["min"], g["max"] + 1], 1)
        return user, self.hist_items, first, end

    def _encode_items(self, idx):
        to = lambda a: torch.from_numpy(a).to(self.device)
        return self.item_tower(to(self.tokens[idx]), to(self.author[idx]), to(self.category[idx]))

    def _encode_users(self, user, start, end):
        slots = end[:, None] - 1 - np.arange(self.history_len)[None]
        mask = slots >= start[:, None]
        # Encode each distinct history video once per batch.
        uniq, inv = np.unique(self.hist_items[slots[mask]], return_inverse=True)
        hist = torch.zeros(*mask.shape, self.dim, device=self.device)
        m = torch.from_numpy(mask).to(self.device)
        if len(uniq):
            vecs = self._encode_items(uniq)
            lookup = np.zeros(mask.shape, dtype=np.int64)
            lookup[mask] = inv
            hist = vecs[torch.from_numpy(lookup).to(self.device)]
        attrs = torch.from_numpy(self.user_attrs[user]).to(self.device)
        return self.user_tower(attrs, hist, m.float())

    @torch.no_grad()
    def _index_catalogue(self, chunk=65536):
        n = len(self.item_index)
        parts = [self._encode_items(np.arange(s, min(s + chunk, n))).cpu() for s in range(0, n, chunk)]
        self.item_vecs = torch.cat(parts)
        users = np.arange(len(self.user_index))
        parts = [self._encode_users(b, *self.user_hist[b].T).cpu() for b in np.array_split(users, len(users) // 2048 + 1)]
        self.user_vecs = torch.cat(parts)

    @torch.no_grad()
    def retrieve(self, user_ids, n=Config.RECALL_CANDIDATES_NUM, batch=128):
        """Exact top-n search over the whole catalogue, skipping videos already shown to the user."""
        user_ids = pd.unique(np.asarray(user_ids))
        known = user_ids[self.user_index.get_indexer(user_ids) >= 0]
        idx = self.user_index.get_indexer(known)
        order = np.argsort(self.seen_u, kind="stable")
        seen_u, seen_i = self.seen_u[order], self.seen_i[order]
        lo, hi = np.searchsorted(seen_u, idx), np.searchsorted(seen_u, idx, side="right")
        n = min(n, len(self.item_index))
        found = []
        for s in range(0, len(idx), batch):
            b = idx[s:s + batch]
            rows = np.repeat(np.arange(len(b)), (hi - lo)[s:s + batch])
            cols = np.concatenate([seen_i[l:h] for l, h in zip(lo[s:s + batch], hi[s:s + batch])])
            found.append(self._search(self.user_vecs[b], rows, cols, n).numpy())
        found = np.concatenate(found) if found else np.zeros((0, n), dtype=int)
        return pd.DataFrame({
            "user_id": np.repeat(known, n), "item_id": self.item_index.to_numpy()[found.ravel()],
            "rank": np.tile(np.arange(n), len(known)),
        })

    def score_pairs(self, user_ids, item_ids, chunk=262144):
        """Cosine similarity per pair; NaN for unknown users or videos."""
        u, i = self.user_index.get_indexer(user_ids), self.item_index.get_indexer(item_ids)
        out, ok = np.full(len(u), np.nan, dtype=np.float32), np.flatnonzero((u >= 0) & (i >= 0))
        for s in range(0, len(ok), chunk):
            b = ok[s:s + chunk]
            out[b] = (self.user_vecs[u[b]] * self.item_vecs[i[b]]).sum(1).numpy()
        return out

    def _search(self, vecs, seen_rows, seen_cols, n, chunk=262144):
        """Exact search in catalogue chunks: one top-k over 4M columns is about 60x slower on MPS."""
        best_v = torch.empty(len(vecs), 0)
        best_i = torch.empty(len(vecs), 0, dtype=torch.long)
        for c in range(0, len(self.item_vecs), chunk):
            scores = vecs @ self.item_vecs[c:c + chunk].T
            here = (seen_cols >= c) & (seen_cols < c + chunk)
            scores[seen_rows[here], seen_cols[here] - c] = -2.0  # below any cosine
            v, i = scores.topk(min(n, scores.shape[1]), dim=1)
            best_v, best_i = torch.cat([best_v, v], 1), torch.cat([best_i, i + c], 1)
            best_v, order = best_v.topk(min(n, best_v.shape[1]), dim=1)
            best_i = best_i.gather(1, order)
        return best_i
