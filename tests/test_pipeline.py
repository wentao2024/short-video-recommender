import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from src.data_loader import load_and_clean, load_item_content, split_by_time
from src.metrics import gauc, ndcg_at_k, paired_bootstrap_ci, recall_and_hit_at_k
from src.recommender_pipeline import FineRanker, FullPipeline, RecallModel, interleave
from src.two_tower import TwoTowerRecall
from tests.synthetic import write_dataset


TOWER_ARGS = dict(dim=16, epochs=8, batch_size=256, device="cpu")


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("data")
    write_dataset(path)
    return path


@pytest.fixture(scope="module")
def data(data_dir):
    return split_by_time(load_and_clean(data_dir))


@pytest.fixture(scope="module")
def items(data_dir):
    return load_item_content(data_dir)


@pytest.fixture(scope="module")
def tower(data, items):
    """Trained without the last 100 videos, which stay in the catalogue as new videos."""
    history = data[0]
    return TwoTowerRecall(items, **TOWER_ARGS).fit(history[history["item_id"] < 500])


@pytest.fixture(scope="module")
def pipe(data):
    return FullPipeline().train(*data[:2])


def test_split_is_ordered_and_never_cuts_a_timestamp(data):
    history, train, test = data
    assert history["timestamp"].max() < train["timestamp"].min()
    assert train["timestamp"].max() < test["timestamp"].min()


def test_features_ignore_labels_of_the_scored_rows(data, pipe):
    test = data[2]
    flipped = test.assign(is_effective=1 - test["is_effective"])
    pd.testing.assert_frame_equal(pipe.features.transform(test), pipe.features.transform(flipped))


def test_ranker_is_personalised(data, pipe):
    """Regression: scores used to depend only on the user and the video's duration."""
    test = data[2]
    fine = FineRanker().fit(*pipe.impressions)
    score = lambda d: fine.predict(pipe.features.transform(d))
    r = np.random.default_rng(0)
    other = test.assign(user_id=r.permutation(test["user_id"].to_numpy()))
    y, u = test["is_effective"], test["user_id"]
    assert gauc(u, y, score(test)) > gauc(u, y, score(other)) + 0.02


def test_predict_runs_the_whole_funnel(data, pipe):
    users = data[0]["user_id"].unique()[:50]
    recs = pipe.predict(users)
    assert (recs.groupby("user_id").size() == 10).all() and recs["user_id"].nunique() == 50
    assert not recs.duplicated(["user_id", "item_id"]).any()
    assert recs.merge(pipe.recall.seen, on=["user_id", "item_id"]).empty
    assert recs.groupby("user_id")["score"].apply(lambda s: s.is_monotonic_decreasing).all()


def test_candidate_labels_match_the_future_log(data):
    history, future, _ = data
    p = FullPipeline()
    p._fit_snapshot(history)
    cands = p.label_candidates(future)
    pairs = lambda d: set(zip(d["user_id"], d["item_id"]))
    liked = pairs(future[future["is_effective"] == 1])
    assert 0 < cands["is_effective"].mean() < 1
    assert pairs(cands[cands["is_effective"] == 1]) == pairs(cands) & liked
    assert not pairs(cands) & pairs(history)


def test_unknown_user_gets_popular_items(pipe):
    recs = pipe.recall.retrieve([10**9], n=5)
    assert recs["item_id"].tolist() == pipe.recall.popular_items[:5].tolist()


def test_itemcf_similarity_by_hand():
    # item 1: users a,b,c   item 2: users a,b   item 3: users c,d
    pairs = [(0, 1), (0, 2), (1, 1), (1, 2), (2, 1), (2, 3), (3, 3)]
    df = pd.DataFrame(pairs, columns=["user_id", "item_id"]).assign(is_effective=1)
    m = RecallModel(min_item_count=2, shrinkage=3).fit(df)
    sim = lambda a, b: m.sim[m.items.get_loc(a), m.items.get_loc(b)]
    assert sim(1, 2) == pytest.approx(2 / np.sqrt(3 * 2) * 2 / (2 + 3))
    assert sim(1, 3) == pytest.approx(1 / np.sqrt(3 * 2) * 1 / (1 + 3))
    assert sim(1, 1) == 0


def test_metrics():
    r = np.random.default_rng(0)
    u, y, s = r.integers(0, 20, 500), r.integers(0, 2, 500), r.integers(0, 10, 500)
    expected = np.average([roc_auc_score(y[u == k], s[u == k]) for k in range(20)], weights=np.bincount(u))
    assert gauc(u, y, s) == pytest.approx(expected)

    assert ndcg_at_k([1, 1, 1], [1, 0, 0], [3, 2, 1]) == pytest.approx(1)
    assert ndcg_at_k([1, 1, 1], [0, 1, 0], [3, 2, 1]) == pytest.approx(1 / np.log2(3))

    cands = pd.DataFrame({"user_id": [1, 1, 2], "item_id": [7, 8, 9], "rank": [0, 1, 0]})
    truth = pd.DataFrame({"user_id": [1, 1, 2], "item_id": [8, 5, 6]})
    assert recall_and_hit_at_k(cands, truth, 2) == (0.25, 0.5)
    assert recall_and_hit_at_k(cands, truth, 1) == (0.0, 0.0)

    assert paired_bootstrap_ci([1, 1, 1], [0, 0, 0]) == (1, 1)


def test_itemcf_beats_popularity_when_tastes_cluster():
    r = np.random.default_rng(0)
    u = r.integers(0, 200, 8000)
    i = (u % 10) * 50 + r.integers(0, 50, 8000)  # each user group watches its own 50 items
    df = pd.DataFrame({"user_id": u, "item_id": i, "is_effective": 1}).drop_duplicates(["user_id", "item_id"])
    train, test = df.iloc[:4000], df.iloc[4000:]
    m = RecallModel(min_item_count=2).fit(train)
    users = test["user_id"].unique()
    cf = recall_and_hit_at_k(m.retrieve(users, 20), test, 20)[0]
    popular = recall_and_hit_at_k(m.retrieve(users, 20, use_cf=False), test, 20)[0]
    assert cf > 0.5 and cf > 5 * popular


def test_caption_parsing(tmp_path):
    pd.DataFrame({
        "item_id": [1, 2, 3], "caption": ["[7, 8]", "[]", str(list(range(1, 31)))], "author_id": 1,
        "first_level_category_id": 1, "second_level_category_id": 2,
    }).to_csv(tmp_path / "item_features.csv", index=False)
    tokens = load_item_content(tmp_path)["tokens"]
    assert tokens[0, :3].tolist() == [7, 8, 0]
    assert tokens[1].sum() == 0
    assert tokens[2].tolist() == list(range(1, 17))


def test_tower_history_is_strictly_earlier(data, tower):
    df = data[0][data[0]["item_id"] < 500]
    pos = df[df["is_effective"] == 1].sort_values(["user_id", "timestamp"], kind="stable")
    ts, uid = pos["timestamp"].to_numpy(), pos["user_id"].to_numpy()
    _, _, start, end = tower._training_examples(df)
    for k in range(0, len(pos), 7):
        earlier = np.flatnonzero((uid == uid[k]) & (ts < ts[k]))
        assert np.arange(start[k], end[k]).tolist() == earlier.tolist()


def test_tower_search_is_exact_and_skips_seen(tower):
    recs = tower.retrieve([3], n=5)
    u = tower.user_index.get_loc(3)
    scores = (tower.item_vecs @ tower.user_vecs[u]).numpy()
    scores[tower.seen_i[tower.seen_u == u]] = -2
    assert recs["item_id"].tolist() == tower.item_index[np.argsort(-scores)[:5]].tolist()


def test_tower_recalls_new_videos_that_match_taste(items, tower):
    category = pd.Series(items["category"][:, 0], index=items["item_id"])
    recs = tower.retrieve(np.arange(300), n=20)
    new = recs[recs["item_id"] >= 500]
    assert len(new) > 0
    match = category[new["item_id"]].to_numpy() == new["user_id"].to_numpy() % 8 + 1
    assert match.mean() > 0.3  # 1/8 by chance


def test_interleave():
    f = lambda i: pd.DataFrame({"user_id": 1, "item_id": i, "rank": range(len(i))})
    assert interleave(f([1, 2, 3]), f([2, 4, 5]), n=4)["item_id"].tolist() == [1, 2, 4, 3]


def test_pipeline_with_tower(data, items):
    p = FullPipeline(items, TOWER_ARGS).train(*data[:2])
    recs = p.predict(data[0]["user_id"].unique()[:20])
    assert (recs.groupby("user_id").size() == 10).all()
    assert recs.merge(p.recall.seen, on=["user_id", "item_id"]).empty
    assert "tt_score" in p.fine.features
