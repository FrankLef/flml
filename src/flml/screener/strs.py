import polars as pl
import polars.selectors as cs
from typing import Any

from great_tables import GT, loc as gt_loc, style as gt_style
# from great_tables import GT, loc as gt_loc
# from rich import print as rprint
# from rich.pretty import pprint as rpprint

from .base import Screener


class StrsScreener(Screener):
    def __init__(self, name: str, data: pl.DataFrame) -> None:
        super().__init__(name=name)
        self.data = data
        self.cols_sel = self.select_cols()
        self.data_sel = self.select_data()
        self.summ = pl.DataFrame()
        self.freq_tol = 95 / 5
        self.uniq_tol = 0.05

    def __repr__(self) -> str:
        # !r to use the repr() version of the variable (adds quotes)
        msg: str = f"StrsScreener(data={self.data.shape})"
        return msg

    @property
    def tabl(self) -> GT:
        tabl = self.create_tabl()
        return tabl

    @property
    def screened_cols(self) -> list[str]:
        cols = self.summ.filter(pl.col("OOT")).get_column("variable").to_list()
        return cols

    def select_cols(self) -> list[str]:
        cols = self.data.select(cs.string() | cs.categorical()).columns
        if not cols:
            raise ValueError("No string/categorical columns found in data.")
        return cols

    def select_data(self) -> pl.DataFrame:
        data_sel = self.data.select(self.cols_sel)
        if data_sel.is_empty():
            raise ValueError("The data is empty.")
        return data_sel

    def execute(self) -> None:
        self.summ = self.create_summary()
        self.summ = self.out_of_tolerance()

    def create_summary(self) -> pl.DataFrame:
        # STAT: Final[str] = "stat"
        data = self.data_sel

        def get_top_freq(col: str):
            top_freq = (
                data.select(pl.col(col).value_counts(sort=True))
                .head(2)
                .unnest(col)
                .get_column("count")
            )
            out = {}
            if len(top_freq) == 2:
                out["most_freq"] = top_freq[0]
                out["second_freq"] = top_freq[1]
            elif len(top_freq) == 1:
                out["most_freq"] = top_freq[0]
                out["second_freq"] = float("NaN")
            else:
                out["most_freq"] = float("NaN")
                out["second_freq"] = float("NaN")
            return out

        vals: list[dict[str, Any]] = []
        for col in data.columns:
            top_freq = get_top_freq(col)
            val = {
                "variable": col,
                "most_freq": top_freq["most_freq"],
                "second_freq": top_freq["second_freq"],
                "nuniq": data[col].drop_nulls().n_unique(),
                "nvalid": data[col].drop_nulls().len(),
            }
            vals.append(val)
        summ = pl.from_dicts(vals)
        summ = summ.with_columns(
            pl.when(pl.col("second_freq").ge(0.0001))
            .then((pl.col("most_freq") / pl.col("second_freq")).round(1))
            .otherwise(pl.lit(0))
            .alias("freq_ratio")
        )

        summ = summ.with_columns(
            pl.when(pl.col("nvalid").ge(0.0001))
            .then((pl.col("nuniq") / pl.col("nvalid")).round(2))
            .otherwise(pl.lit(0))
            .alias("uniq_pct")
        )
        return summ

    def out_of_tolerance(self) -> pl.DataFrame:
        summ = self.summ
        freq_tol = self.freq_tol
        uniq_tol = self.uniq_tol
        summ = summ.with_columns(
            (pl.col("freq_ratio").ge(freq_tol) & pl.col("uniq_pct").le(uniq_tol)).alias(
                "OOT"
            )
        )
        return summ

    def create_tabl(self) -> GT:
        summ = self.summ
        stats_cols = summ.select(cs.numeric()).columns
        subtitle = f"{summ.height} columns analysed"
        tabl = (
            GT(summ)
            .tab_header(title=self.title, subtitle=subtitle)
            .tab_stub(rowname_col="variable")
            .tab_spanner(label="Statistics", columns=stats_cols)
            .tab_footnote(
                footnote=f"Out Of Tolerance: freq_ratio >= {self.freq_tol} & uniq_pct <= {self.uniq_tol}",
                locations=gt_loc.column_labels(columns="OOT"),
            )
            .tab_footnote(
                footnote="Excluding null values.",
                locations=gt_loc.column_labels(columns=["nvalid", "nuniq"]),
            )
            .tab_style(
                style=gt_style.fill(color="mistyrose"),
                locations=gt_loc.body(
                    columns="freq_ratio", rows=pl.col("freq_ratio").ge(self.freq_tol)
                ),
            )
            .tab_style(
                # Define the visual style (red background color)
                style=gt_style.fill(color="mistyrose"),
                # Target specific cells matching the condition
                locations=gt_loc.body(
                    columns="uniq_pct", rows=pl.col("uniq_pct").le(self.uniq_tol)
                ),
            )
            .opt_stylize(style=2, color="cyan")
        )

        return tabl
