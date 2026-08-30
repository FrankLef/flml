import numpy as np
import polars as pl
from sklearn.base import BaseEstimator, TransformerMixin
# from sklearn.compose import ColumnTransformer


class CatsTargetTailEncoder(BaseEstimator, TransformerMixin):
    def __init__(
        self, cols: list[str], cutoff: float = 0.05, fill_value: str = "Other"
    ):
        """
        Groups rare categories whose collective contribution to a target's sum
        falls into the bottom tail-end percentage, utilizing standard fit(X, y).

        Parameters:
        - cols: List of category column names to transform.
        - tail_cutoff: The collective proportion of the target volume to group (e.g., 0.05 for bottom 5%).
        - fill_value: The label given to the tail-end categories.
        """
        self.cols = cols
        self.cutoff = cutoff
        self.threshold = 1 - self.cutoff
        self.fill_value = fill_value
        self.frequent_categories_: dict[str, list[str]] = {}

    def fit(self, X: pl.DataFrame, y=None):
        # 1. Handle cases where y is completely missing
        if y is None:
            msg: str = "Target array 'y' is required in the fit method."
            raise ValueError(msg)

        # 2. Safely convert X to a Polars DataFrame if it isn't one
        if not isinstance(X, pl.DataFrame):
            X = pl.DataFrame(X)

        # 3. Standardize y into a Polars Series and align it with X
        if isinstance(y, pl.DataFrame):
            y_series = y.to_series(0)
        elif isinstance(y, pl.Series):
            y_series = y
        else:
            # Safely converts NumPy arrays, Pandas Series, or Python lists
            y_series = pl.Series("_target", np.asarray(y))

        # Temporary name for our target column during grouping
        target_name = y_series.name if y_series.name else "_target"

        # 4. Horizontally stack X and y together for native Polars grouping
        fit_df = X.with_columns(y_series.alias(target_name))

        for col in self.cols:
            # Aggregate by the target sum and sort descending
            volume_df = (
                fit_df.group_by(col)
                .agg(pl.col(target_name).sum().alias("total_volume"))
                .sort("total_volume", descending=True)
            )

            # Compute relative contribution and cumulative share
            volume_df = volume_df.with_columns(
                share=pl.col("total_volume") / pl.col("total_volume").sum()
            ).with_columns(cum_share=pl.col("share").cum_sum())

            # Filter out categories that start past our keep_threshold
            frequent = volume_df.filter(
                (pl.col("cum_share") - pl.col("share")) < self.threshold
            )

            self.frequent_categories_[col] = frequent[col].to_list()

        return self

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        if not isinstance(X, pl.DataFrame):
            X = pl.DataFrame(X)

        X_trans = X.clone()

        for col in self.cols:
            freq_cats = self.frequent_categories_[col]

            # Replace tail-end volume contributors with fill_value
            X_trans = X_trans.with_columns(
                pl.when(pl.col(col).is_in(freq_cats))
                .then(pl.col(col))
                .otherwise(pl.lit(self.fill_value))
                .alias(col)
            )

        return X_trans


# ==========================================
# Example Demonstration with fit(X, y)
# ==========================================

# X contains features only
# X_data = pl.DataFrame(
#     {
#         "category": ["Laptops", "Phones", "Shoes", "Hats", "Socks", "Gloves"],
#         "store_id": [101, 102, 101, 103, 102, 101],
#     }
# )

# # y contains the standalone target variable (Total sum = 10,000)
# y_data = np.array([5000, 4000, 500, 300, 150, 50])

# cat_cols = ["category"]

# # Group categories that collectively make up the bottom 10% of target value ($1,000 or less)
# # Laptops (5k) + Phones (4k) = 90%. Anything else drops into the 10% tail.
# transformer = CatsTargetTailEncoder(
#     cols=cat_cols, tail_cutoff=0.10, fill_value="Low Target Value"
# )

# preprocessor = ColumnTransformer(
#     transformers=[("volume_tail", transformer, cat_cols)], remainder="passthrough"
# )

# # Pass both X and y separately like a standard Scikit-Learn setup
# transformed_array = preprocessor.fit_transform(X_data, y_data)

# # Reconstruct Polars DataFrame
# columns_order = cat_cols + [col for col in X_data.columns if col not in cat_cols]
# transformed_df = pl.DataFrame(transformed_array, schema=columns_order)

# print("Transformed Feature Matrix:")
# print(transformed_df)
