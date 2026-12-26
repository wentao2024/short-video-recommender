from src.config import Config


class PopularityModel:
    """Score = number of effective views in the training period."""

    def fit(self, train_df):
        self.counts = train_df.groupby(Config.ITEM_ID_COL)[Config.LABEL_COL].sum()
        return self

    def predict(self, df):
        return df[Config.ITEM_ID_COL].map(self.counts).fillna(0).to_numpy()


class DurationModel:
    """Shorter is better. The label is based on completion rate, so this is a strong
    baseline, and any ranker that fails to beat it has learned little about taste."""

    def fit(self, train_df):
        return self

    def predict(self, df):
        return -df["duration_ms"].to_numpy()
