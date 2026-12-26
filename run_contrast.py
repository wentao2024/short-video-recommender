import argparse

import pandas as pd

from src.baseline import DurationModel, PopularityModel
from src.config import Config
from src.data_loader import load_and_clean, load_item_content, split_by_time
from src.features import CONTEXT_FEATURES, CROSS_FEATURES, ITEM_FEATURES
from src.metrics import paired_bootstrap_ci, ranking_metrics, recall_and_hit_at_k, recall_per_user
from src.recommender_pipeline import FineRanker, FullPipeline, interleave


def evaluate_ranking(pipe, impression_rankers, seen_df, test):
    """How well does each model order the videos users were actually shown?

    These rankers train on impressions, unlike the funnel's, which train on recalled videos.
    """
    x, (tx, ty) = pipe.features.transform(test), pipe.impressions
    rough, fine = impression_rankers
    scores = {
        "Popularity": PopularityModel().fit(seen_df).predict(test),
        "Duration only (shorter first)": DurationModel().predict(test),
        "Rough ranker (LR)": rough.predict(x),
        "GBDT: user + duration": FineRanker(CONTEXT_FEATURES).fit(tx, ty).predict(x),
        "GBDT: + item / author stats": FineRanker(CONTEXT_FEATURES + ITEM_FEATURES).fit(tx, ty).predict(x),
        "GBDT: + user history (all features)": fine.predict(x),
        "GBDT: all features except duration": FineRanker(
            [f for f in CONTEXT_FEATURES + ITEM_FEATURES + CROSS_FEATURES if f != "duration_ms"]
        ).fit(tx, ty).predict(x),
    }
    return pd.DataFrame({name: ranking_metrics(test, s) for name, s in scores.items()}).T


def evaluate_funnel(pipe, impression_rankers, seen_df, test, tower_pipe=None):
    """Can the pipeline find, among all items, unseen videos the user went on to enjoy?"""
    truth = test[(test[Config.LABEL_COL] == 1) & test["user_id"].isin(seen_df["user_id"])]
    truth = truth[["user_id", "item_id"]].drop_duplicates().merge(
        pipe.recall.seen.assign(seen=1), on=["user_id", "item_id"], how="left")
    truth = truth[truth["seen"].isna()]
    new_truth = truth[~truth["item_id"].isin(seen_df["item_id"])]  # videos nobody had been shown
    users = truth["user_id"].unique()
    print(f"{len(users):,} users; {len(new_truth) / len(truth):.0%} of their enjoyed videos are new to the log")

    cf = pipe.retrieve(users)
    recalled = {"Popularity": pipe.recall.retrieve(users, use_cf=False), "ItemCF": cf}
    top10 = {
        "ItemCF, rankers trained on impressions": pipe.funnel(pipe.score_candidates(cf, impression_rankers)),
        "ItemCF, rankers trained on recall": pipe.funnel(pipe.score_candidates(cf)),
    }
    if tower_pipe:
        recalled["Two-tower"] = tower_pipe.tower.retrieve(users)
        recalled["ItemCF + two-tower"] = interleave(cf, recalled["Two-tower"])
        top10["ItemCF + two-tower, rankers trained on recall"] = tower_pipe.funnel(
            tower_pipe.score_candidates(recalled["ItemCF + two-tower"]))

    print("\nRecall stage")
    print(pd.DataFrame({name: {
        "Recall@50": recall_per_user(c, truth, 50).mean(),
        "Recall@100": recall_per_user(c, truth, 100).mean(),
        "Recall@100 new videos": recall_per_user(c, new_truth, 100).mean(),
        "HitRate@10": recall_and_hit_at_k(c, truth, 10)[1],
    } for name, c in recalled.items()}).T.round(4).to_string())

    # Logs can only confirm videos that were shown, so report how often each top 10 was.
    shown = test[["user_id", "item_id"]].drop_duplicates()
    rows = {}
    for name, c in top10.items():
        n_shown = len(c.merge(shown, on=["user_id", "item_id"]))
        rows[name] = {
            "HitRate@10": recall_and_hit_at_k(c, truth, 10)[1],
            "shown in test": n_shown / len(c),
            "effective if shown": len(c.merge(truth, on=["user_id", "item_id"])) / max(n_shown, 1),
        }
    print("\nFull pipeline")
    print(pd.DataFrame(rows).T.round(4).to_string())

    hit = {name: recall_per_user(c, truth, 10) > 0 for name, c in {**recalled, **top10}.items()}
    pairs = [("ItemCF, rankers trained on recall", "ItemCF, rankers trained on impressions"),
             ("ItemCF, rankers trained on recall", "ItemCF")]
    if tower_pipe:
        pairs += [("ItemCF + two-tower, rankers trained on recall", "ItemCF, rankers trained on recall"),
                  ("ItemCF + two-tower, rankers trained on recall", "ItemCF")]
    print("\n95% bootstrap intervals over users")
    for a, b in pairs:
        lo, hi = paired_bootstrap_ci(hit[a], hit[b])
        print(f"  HitRate@10: [{a}] - [{b}]: {lo:+.4f} to {hi:+.4f}")
    if tower_pipe:
        lo, hi = paired_bootstrap_ci(*(recall_per_user(recalled[k], truth, 100) for k in ("ItemCF + two-tower", "ItemCF")))
        print(f"  Recall@100: [ItemCF + two-tower] - [ItemCF]: {lo:+.4f} to {hi:+.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=Config.DATA_DIR)
    parser.add_argument("--sample-users", type=int, default=None, help="random subset of users, for quick runs")
    parser.add_argument("--two-tower", action="store_true", help="also train and evaluate two-tower recall (slower)")
    args = parser.parse_args()

    df = load_and_clean(args.data_dir, args.sample_users)
    history, ranker_train, test = split_by_time(df)
    print(f"{len(df):,} impressions, {df['user_id'].nunique():,} users, {df['item_id'].nunique():,} items, "
          f"effective-view rate {df[Config.LABEL_COL].mean():.1%}")
    print(f"history {len(history):,} | ranker train {len(ranker_train):,} | test {len(test):,}")

    seen_df = pd.concat([history, ranker_train])
    pipe = FullPipeline().train(history, ranker_train)
    impression_rankers = pipe.fit_rankers(*pipe.impressions)
    tower_pipe = None
    if args.two_tower:
        tower_pipe = FullPipeline(load_item_content(args.data_dir)).train(history, ranker_train)

    print("\n=== Ranking on test impressions ===")
    table = evaluate_ranking(pipe, impression_rankers, seen_df, test)
    if tower_pipe:
        _, fine = tower_pipe.fit_rankers(*tower_pipe.impressions)
        table.loc["GBDT: all features + two-tower score"] = ranking_metrics(
            test, fine.predict(tower_pipe.features.transform(test)))
    print(table.round(4).to_string(), flush=True)

    print("\n=== Retrieval from the full catalogue ===")
    evaluate_funnel(pipe, impression_rankers, seen_df, test, tower_pipe)

    user = seen_df["user_id"].iloc[-1]
    print(f"\n=== Example: top {Config.FINE_RANK_NUM} for user {user} ===")
    print((tower_pipe or pipe).predict([user]).to_string(index=False))


if __name__ == "__main__":
    main()
