import polars as pl
import polars.selectors as cs
from typing import Final
from rich import print as rprint
from rich.pretty import pprint as rpprint

from .base import Screener


class NumsScreener(Screener):
    def __init__(self, data: pl.DataFrame) -> None:
        self.data = data
        self.nums = data.select(cs.numeric()).columns
        self.data_sel = self.data.select(self.nums)
        self.summ = pl.DataFrame()
        self.title = "Screen summary for numeric columns."
        self.nzv_tol = 0.05

    def __repr__(self) -> str:
        # !r to use the repr() version of the variable (adds quotes)
        msg: str = f"NumsScreener(data={self.data.shape})"
        return msg

    def execute(self) -> None:
        STAT: Final[str] = "stat"
        df = self.data_sel
        mean_df = df.select(pl.all().mean().round(3)).with_columns(
            pl.lit("mean").alias(STAT)
        )
        std_df = df.select(pl.all().std().round(3)).with_columns(
            stat=pl.lit("std").alias(STAT)
        )
        median_df = df.select(pl.all().median().round(3)).with_columns(
            pl.lit("median").alias(STAT)
        )

        mad_df = df.select(
            (pl.all() - pl.all().median()).abs().median().round(3)
        ).with_columns(pl.lit("mad").alias(STAT))

        all_dfs = pl.concat([mean_df, median_df, std_df, mad_df], how="vertical")

        summ_df = all_dfs.unpivot(
            on=None, index=STAT, variable_name="variable", value_name="value"
        ).pivot(
            on=STAT,
            values="value",
            index="variable",
        )

        summ_df = summ_df.with_columns(
            [
                (pl.col("std") / pl.col("mean")).round(2).alias("cv"),
                (pl.col("mad") / pl.col("median")).round(2).alias("rcv"),
            ]
        )
        self.summ = summ_df

    def print(self) -> None:
        with pl.Config(tbl_rows=-1, tbl_cols=-1):
            rprint(self.title)
            rpprint(self.summ)
