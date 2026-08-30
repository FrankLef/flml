import polars as pl
from sklearn.base import BaseEstimator, TransformerMixin
# from sklearn.compose import ColumnTransformer


class CatsCumulativeRowsCountEncoder(BaseEstimator, TransformerMixin):
    def __init__(
        self, cols: list[str], tail_cutoff: float = 0.05, fill_value: str = "Other"
    ):
        """
        Groups rare categories whose total collective (cumulative) frequency
        falls into the bottom tail-end percentage.

        Parameters:
        - cols: List of column names to transform.
        - tail_cutoff: The collective proportion of the data to group (e.g., 0.05 for the bottom 5%).
        - fill_value: The label given to the tail-end categories.
        """
        self.cols = cols
        self.tail_cutoff = tail_cutoff
        self.fill_value = fill_value
        self.frequent_categories_: dict[str, list[str]] = {}

    def fit(self, X: pl.DataFrame, y=None):
        if not isinstance(X, pl.DataFrame):
            X = pl.DataFrame(X)

        # The top categories must account for (1 - tail_cutoff) of the data
        keep_threshold = 1.0 - self.tail_cutoff

        for col in self.cols:
            # 1. Count occurrences and sort descending
            counts = (
                X.group_by(col)
                .agg(pl.len().alias("count"))
                .sort("count", descending=True)
            )

            # 2. Compute relative and cumulative percentages
            counts = counts.with_columns(
                pct=pl.col("count") / pl.col("count").sum()
            ).with_columns(cum_pct=pl.col("pct").cum_sum())

            # 3. Keep categories whose cumulative inclusion begins before the threshold
            # (Ensures we don't accidentally drop a massive category that crosses the line)
            # This is brilliant! I would have never though of that!
            frequent = counts.filter(
                (pl.col("cum_pct") - pl.col("pct")) < keep_threshold
            )

            self.frequent_categories_[col] = frequent[col].to_list()

        return self

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        if not isinstance(X, pl.DataFrame):
            X = pl.DataFrame(X)

        X_trans = X.clone()

        for col in self.cols:
            freq_cats = self.frequent_categories_[col]

            # Replace anything not in our frequent list with the fill_value
            X_trans = X_trans.with_columns(
                pl.when(pl.col(col).is_in(freq_cats))
                .then(pl.col(col))
                .otherwise(pl.lit(self.fill_value))
                .alias(col)
            )

        return X_trans


# ==========================================
# Example Demonstration
# ==========================================

# Dummy data where:
# - NY: 40% | Paris: 30%  <-- Top 70%
# - Tokyo: 10% | London: 10% | Berlin: 5% | Rome: 5% <-- The bottom 30% tail
# data = pl.DataFrame({
#     "city": ["NY", "NY", "NY", "NY", "Paris", "Paris", "Paris", "Tokyo", "London", "Berlin", "Rome"],
#     "age": [25, 30, 45, 35, 22, 28, 34, 40, 29, 31, 26]
# })

# cat_cols = ["city"]

# # Cut off the bottom 25% cumulative tail (Tokyo, London, Berlin, and Rome will become "Rare")
# preprocessor = ColumnTransformer(
#     transformers=[
#         ("cumulative_tail", CatsCumulativeCountTailEncoder(cols=cat_cols, tail_cutoff=0.25, fill_value="Rare"), cat_cols)
#     ],
#     remainder="passthrough"
# )

# # Run the pipeline
# transformed_array = preprocessor.fit_transform(data)

# # Reconstruct Polars DataFrame
# columns_order = cat_cols + [col for col in data.columns if col not in cat_cols]
# transformed_df = pl.DataFrame(transformed_array, schema=columns_order)

# print(transformed_df)
