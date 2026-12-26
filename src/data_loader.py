import os

import numpy as np
import pandas as pd

from src.config import Config

INTER_COLS = ["user_id", "item_id", "timestamp", "playing_time", "duration_ms", "like", "follow", "forward"]


def load_and_clean(data_dir=Config.DATA_DIR, sample_users=None):
    """Load KuaiSAR CSVs, build the label and join user / item attributes.

    `sample_users` samples whole users, so each kept user retains a full history.
    """
    users = pd.read_csv(os.path.join(data_dir, "user_features.csv"))
    # The published schema says rec_active_level; accept the other spelling too.
    users = users.rename(columns={"reco_active_level": "rec_active_level"})
    if sample_users and sample_users < len(users):
        users = users.sample(sample_users, random_state=Config.SEED)

    inter = pd.read_csv(os.path.join(data_dir, "rec_inter.csv"), usecols=INTER_COLS)
    inter = inter[(inter["duration_ms"] > 0) & inter["user_id"].isin(users["user_id"])]

    completed = inter["playing_time"] / inter["duration_ms"] >= Config.PLAY_COMPLETION_THRESHOLD
    interacted = (inter[["like", "follow", "forward"]] == 1).any(axis=1)
    inter[Config.LABEL_COL] = (completed | interacted).astype(int)
    # Drop post-view signals so they can never be used as features.
    inter = inter.drop(columns=["playing_time", "like", "follow", "forward"])

    items = pd.read_csv(
        os.path.join(data_dir, "item_features.csv"),
        usecols=["item_id", "author_id", "first_level_category_id"],
    ).rename(columns={"first_level_category_id": "category_id"}).drop_duplicates("item_id")

    df = inter.merge(users[["user_id"] + Config.USER_FEAT_COLS], on="user_id", how="inner")
    df = df.merge(items, on="item_id", how="left")
    df[["author_id", "category_id"]] = df[["author_id", "category_id"]].fillna(0).astype("int64")
    return df.sort_values(Config.TIMESTAMP_COL, kind="stable").reset_index(drop=True)


def load_item_content(data_dir=Config.DATA_DIR):
    """Content of every video in item_features.csv, as aligned arrays.

    Duration is left out on purpose: it only exists in the recommendation log, so for a new
    video its mere presence would reveal that the video gets shown later.
    """
    df = pd.read_csv(
        os.path.join(data_dir, "item_features.csv"),
        usecols=["item_id", "caption", "author_id", "first_level_category_id", "second_level_category_id"],
    ).drop_duplicates("item_id")
    words = df["caption"].fillna("[]").str.strip("[]")
    words = words.where(words != "", "0")
    n = words.str.count(",").to_numpy() + 1
    flat = np.array(",".join(words).split(","), dtype=np.int64)
    row = np.repeat(np.arange(len(df)), n)
    col = np.arange(len(flat)) - np.repeat(np.cumsum(n) - n, n)
    keep = col < Config.TT_MAX_TOKENS
    tokens = np.zeros((len(df), Config.TT_MAX_TOKENS), dtype=np.int32)
    tokens[row[keep], col[keep]] = flat[keep]
    return {
        "item_id": df["item_id"].to_numpy(), "tokens": tokens, "author_id": df["author_id"].to_numpy(),
        "category": df[["first_level_category_id", "second_level_category_id"]].to_numpy(),
    }


def split_by_time(df):
    """Return (history, ranker_train, test), in time order.

    Items sent to a user in one request share a timestamp, so we cut on timestamp
    values rather than row positions to keep each request in a single split.
    """
    ts = df[Config.TIMESTAMP_COL]
    t1, t2 = np.quantile(ts, [Config.RANKER_TRAIN_START, Config.TEST_START])
    return df[ts < t1], df[(ts >= t1) & (ts < t2)], df[ts >= t2]
