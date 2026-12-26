class Config:
    DATA_DIR = "./data"

    USER_ID_COL = "user_id"
    ITEM_ID_COL = "item_id"
    TIMESTAMP_COL = "timestamp"
    LABEL_COL = "is_effective"

    USER_FEAT_COLS = ["onehot_feat1", "onehot_feat2", "search_active_level", "rec_active_level"]
    ITEM_FEAT_COLS = ["duration_ms", "author_id", "category_id"]

    # Effective view: playing_time / duration_ms >= threshold OR like / follow / forward
    PLAY_COMPLETION_THRESHOLD = 0.8

    # Time split: [history | ranker training | test]
    RANKER_TRAIN_START = 0.6
    TEST_START = 0.8

    # Funnel sizes
    RECALL_CANDIDATES_NUM = 100
    ROUGH_RANK_NUM = 50
    FINE_RANK_NUM = 10

    # ItemCF
    CF_MAX_HISTORY = 100     # most recent positives per user used for co-occurrence
    CF_QUERY_HISTORY = 50    # most recent positives used to score candidates
    CF_NEIGHBORS = 20
    # Chosen by Recall@100 on the ranker-training period, never on the test period.
    CF_MIN_ITEM_COUNT = 20   # rare items get inflated cosine scores from chance co-views
    CF_SHRINKAGE = 10        # scales similarity by c / (c + shrinkage), c = co-occurrence count

    # Two-tower recall
    TT_EPOCHS = 3            # validation recall stops improving after this
    TT_TEMPERATURE = 0.07
    TT_LOGQ = True
    TT_MAX_TOKENS = 16

    SMOOTHING = 10           # pseudo-count pulling sparse rates towards the global rate
    SEED = 42
