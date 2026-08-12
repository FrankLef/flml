import polars as pl
import polars.selectors as cs
from typing import Final, Any

from great_tables import GT, loc, style

from .base import Screener


class CatsScreener(Screener):
    def __init__(self, name: str, data: pl.DataFrame, target_var: str) -> None:
        super().__init__(name=name)
        self.data = data
        self.target_var = target_var
        self.cols_sel = self.select_cols()
        self.data_sel = self.select_data()
        self.summ = pl.DataFrame()
        self.target_tol = 0.90

    def __repr__(self) -> str:
        # !r to use the repr() version of the variable (adds quotes)
        msg: str = f"CatsScreener(data={self.data.shape})"
        return msg

    @property
    def tabl(self) -> GT:
        tabl = self.create_tabl()
        return tabl

    @property
    def screened_cols(self) -> dict[str, list[str]]:
        return self._main_cats

    def select_cols(self) -> list[str]:
        cols = self.data.select(cs.string() | cs.categorical()).columns
        if not cols:
            raise ValueError("No string/categorical columns found in data.")
        return cols

    def select_data(self) -> pl.DataFrame:
        cols = self.cols_sel + [self.target_var]
        data_sel = self.data.select(cols)
        if data_sel.is_empty():
            raise ValueError("The data is empty.")
        return data_sel

    def execute(self) -> None:
        self.summ = self.create_summary()

    def create_summary(self) -> pl.DataFrame:
        data = self.data_sel
        main_cats: dict[str, list[Any]] = {}
        metrics = []
        for col in self.cols_sel:
            a_col = data.get_column(col)
            cat_metrics = self.cat_metrics(cat_var=col)
            metrics.append(
                {
                    "variable": col,
                    "null_nb": a_col.null_count(),
                    "uniq_nb": a_col.n_unique(),
                    "ncats": cat_metrics["ncats"],
                    "ncats_pct": round(
                        100 * cat_metrics["ncats"] / a_col.n_unique(), 1
                    ),
                    "nrows": cat_metrics["nrows"],
                    "nrows_pct": cat_metrics["nrows_pct"],
                    "target_mean": cat_metrics["target_mean"],
                    "target_pct": cat_metrics["target_pct"],
                }
            )
            main_cats[col] = cat_metrics["main_cats"]
        summ_df = pl.DataFrame(metrics)
        self._main_cats = main_cats
        return summ_df

    def cat_metrics(self, cat_var: str) -> dict[str, Any]:
        NCATS: Final[str] = "ncats"
        NROWS: Final[str] = "nrows"
        NROWS_PCT: Final[str] = "nrows_pct"
        TARGET_AMT: Final[str] = "target_amt"
        TARGET_MEAN: Final[str] = "target_mean"
        TARGET_PCT: Final[str] = "target_pct"
        target_var = self.target_var
        target_tol = self.target_tol
        # raw_data = data.select([cat_var, target_var]).drop_nulls()
        raw_data = self.data_sel.drop_nulls()
        grouped_df = (
            raw_data.group_by(cat_var)
            .agg(
                pl.col(cat_var).len().alias(NROWS),
                pl.col(target_var).sum().alias(TARGET_AMT),
                pl.col(target_var).mean().alias(TARGET_MEAN),
            )
            .sort(TARGET_AMT, descending=True)
            .with_columns(
                [
                    # Calculate running NROWS percentiles
                    (pl.col(NROWS).cum_sum() / pl.col(NROWS).sum()).alias(NROWS_PCT),
                    # Calculate running TARGET_AMT percentiles
                    (pl.col(TARGET_AMT).cum_sum() / pl.col(TARGET_AMT).sum()).alias(
                        TARGET_PCT
                    ),
                ]
            )
            .filter(pl.col(TARGET_PCT).le(target_tol))
        )

        nrows = grouped_df[NROWS].sum()
        nrows_pct = round(100 * nrows / raw_data.height, 1)
        target_sum = float(grouped_df[TARGET_AMT].sum())
        target_pct = round(
            100 * target_sum / float(raw_data[target_var].sum()),
            1,
        )
        target_mean = round(target_sum / float(grouped_df[NROWS].sum()), 2)
        main_cats = grouped_df.get_column(cat_var).to_list()

        metrics = {
            NCATS: grouped_df.height,
            NROWS: nrows,
            TARGET_MEAN: target_mean,
            NROWS_PCT: nrows_pct,
            TARGET_PCT: target_pct,
            "main_cats": main_cats,
        }
        return metrics

    def create_tabl(self) -> GT:
        summ = self.summ
        subtitle = f"{summ.height} columns analysed"
        tabl = (
            GT(summ)
            .tab_header(title=self.title, subtitle=subtitle)
            .tab_stub(rowname_col="variable")
            .tab_spanner(label="Null/Uniq", columns=["null_nb", "uniq_nb"])
            .tab_spanner(label="Categories", columns=["ncats", "ncats_pct"])
            .tab_spanner(label="Rows", columns=["nrows", "nrows_pct"])
            .tab_spanner(label="Target", columns=["target_mean", "target_pct"])
            .tab_style(
                style=style.text(weight="bold"),
                locations=loc.body(columns=["ncats_pct", "nrows_pct", "target_pct"]),
            )
            .tab_style(
                style=style.borders(
                    sides="right", color="purple", style="double", weight="1px"
                ),
                locations=loc.body(columns=["uniq_nb", "ncats_pct", "nrows_pct"]),
            )
            .opt_stylize(style=2, color="pink")
        )

        return tabl
