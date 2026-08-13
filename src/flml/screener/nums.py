import polars as pl
import polars.selectors as cs
from typing import Final
from great_tables import GT, loc as gt_loc, style as gt_style

from .base import Screener

VARIABLE: Final[str] = "variable"
OOT: Final[str] = "OOT"
MEAN: Final[str] = "mean"
STD: Final[str] = "std"
CV: Final[str] = "cv"


class NumsScreener(Screener):
    def __init__(self, name: str, data: pl.DataFrame, nzv_tol: float = 0.05) -> None:
        super().__init__(name=name)
        self.data = data
        self.nzv_tol = nzv_tol
        self.cols_sel = self.select_cols()
        self.data_sel = self.select_data()
        self.summ = pl.DataFrame()

    def __repr__(self) -> str:
        # !r to use the repr() version of the variable (adds quotes)
        msg: str = f"NumsScreener(data={self.data.shape}, nzv_tol={self.nzv_tol})"
        return msg

    @property
    def tabl(self) -> GT:
        tabl = self.create_tabl()
        return tabl

    @property
    def screened_cols(self) -> list[str]:
        cols = self.summ.filter(pl.col(OOT)).get_column(VARIABLE).to_list()
        return cols

    def select_cols(self) -> list[str]:
        cols = self.data.select(cs.numeric()).columns
        if not cols:
            raise ValueError("No numeric columns found in data.")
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
        STAT: Final[str] = "stat"
        data = self.data_sel

        specs = {
            MEAN: pl.all().mean().round(3),
            STD: pl.all().std().round(3),
            # "median": pl.all().median().round(3),
            # "mad": (pl.all() - pl.all().median()).abs().median().round(3),
        }
        dfs = []
        for name, expr in specs.items():
            df = data.select(expr).with_columns(pl.lit(name).alias(STAT))
            dfs.append(df)
        stacked_dfs = pl.concat(dfs, how="vertical")

        summ_df = stacked_dfs.unpivot(
            on=None, index=STAT, variable_name=VARIABLE, value_name="value"
        ).pivot(
            on=STAT,
            values="value",
            index=VARIABLE,
        )

        summ_df = summ_df.with_columns(
            [
                (pl.col(STD) / pl.col(MEAN)).round(2).alias(CV),
                # (pl.col("mad") / pl.col("median")).round(2).alias("rcv"),
            ]
        )
        return summ_df

    def out_of_tolerance(self) -> pl.DataFrame:
        summ = self.summ
        tol = self.nzv_tol
        summ = summ.with_columns(
            pl.when(pl.col(CV).is_not_nan())
            .then(pl.col(CV).le(tol))
            .otherwise(pl.col(STD).le(tol))
            .alias(OOT)
        )
        return summ

    def create_tabl(self) -> GT:
        summ = self.summ
        stats_cols = summ.select(cs.numeric()).columns
        fill_color = "pink"
        subtitle = f"{summ.height} columns analysed"
        tabl = (
            GT(summ)
            .tab_header(title=self.title, subtitle=subtitle)
            .tab_stub(rowname_col=VARIABLE)
            .tab_spanner(label="Statistics", columns=stats_cols)
            .tab_footnote(
                footnote=f"Out Of Tolerance: cv <= {self.nzv_tol}",
                locations=gt_loc.column_labels(columns=OOT),
            )
            .sub_values(columns=OOT, values=False, replacement="-")
            .tab_style(
                # Define the visual style (red background color)
                style=gt_style.fill(color=fill_color),
                # Target specific cells matching the condition
                locations=gt_loc.body(columns=CV, rows=pl.col(CV).le(self.nzv_tol)),
            )
            .tab_style(
                style=gt_style.fill(color=fill_color),
                locations=gt_loc.body(columns=OOT, rows=pl.col(OOT).eq(True)),
            )
            .opt_stylize(style=2, color="green")
        )

        return tabl
