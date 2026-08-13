import polars as pl
import polars.selectors as cs
from typing import Final
from great_tables import GT, loc as loc, style as style

from .base import Surveyor

MISS: Final[str] = "missing"
MEDIAN: Final[str] = "median"
MAD: Final[str] = "mad"
RCV: Final[str] = "rcv"
VARIABLE: Final[str] = "variable"
SCALE_FACTOR: Final[float] = 1.4826


class AmtsSurveyor(Surveyor):
    def __init__(self, name: str, data: pl.DataFrame) -> None:
        super().__init__(name=name)
        self.data = data
        self.cols_sel = self.select_cols()
        self.data_sel = self.select_data()

    def __repr__(self) -> str:
        # !r to use the repr() version of the variable (adds quotes)
        msg: str = f"AmtsSurveyor(name={self.name!r}, data={self.data.shape})"
        return msg

    @property
    def summ(self) -> pl.DataFrame:
        return super()._summ

    @property
    def tabl(self) -> GT:
        tabl = self.create_tabl()
        return tabl

    def select_cols(self) -> list[str]:
        cols = self.data.select(cs.numeric().name.keep()).columns
        if not cols:
            raise ValueError("No numeric columns found in data.")
        return cols

    def select_data(self) -> pl.DataFrame:
        data_sel = self.data.select(self.cols_sel)
        if data_sel.is_empty():
            raise ValueError("The data is empty.")
        return data_sel

    def execute(self) -> None:
        self._summ = self.create_summary()

    def create_summary(self) -> pl.DataFrame:
        STAT: Final[str] = "stat_"
        VALUE: Final[str] = "value_"

        # NOTE: Must cast to float to avoid error messsage when integer
        data = self.data_sel.with_columns(pl.all().cast(pl.Float64))

        specs = {
            MISS: (pl.all().is_null() | pl.all().is_nan()).sum().cast(pl.Float64),
            # MEAN: pl.all().mean().round(3),
            # STD: pl.all().std().round(3),
            MEDIAN: pl.all().median().round(3),
            MAD: (SCALE_FACTOR * (pl.all() - pl.all().median()))
            .abs()
            .median()
            .round(3),
        }
        dfs = []
        for name, expr in specs.items():
            df = data.select(expr.name.keep()).with_columns(pl.lit(name).alias(STAT))
            dfs.append(df)
        stacked_dfs = pl.concat(dfs, how="vertical")

        summ_df = stacked_dfs.unpivot(
            on=None, index=STAT, variable_name=VARIABLE, value_name=VALUE
        ).pivot(
            on=STAT,
            values=VALUE,
            index=VARIABLE,
        )

        summ_df = summ_df.with_columns(
            [
                # (pl.col(STD) / pl.col(MEAN)).round(2).alias(CV),
                (SCALE_FACTOR * pl.col(MAD) / pl.col(MEDIAN)).round(2).alias(RCV),
            ]
        )
        return summ_df

    def create_tabl(self) -> GT:
        summ = self._summ
        stats_cols = summ.select(cs.numeric()).columns
        # fill_color = "pink"
        subtitle = f"data shape: {self.data_sel.shape}"
        tabl = (
            GT(summ)
            .tab_header(title=self.title, subtitle=subtitle)
            .tab_stub(rowname_col=VARIABLE)
            .tab_spanner(label="Statistics", columns=stats_cols)
            .tab_footnote(
                footnote=f"MAD is adjusted by scale factor {SCALE_FACTOR} provide an unbiased of std",
                locations=loc.column_labels(columns=[MAD, RCV]),
            )
            # .sub_values(columns=OOT, values=False, replacement="-")
            # .tab_style(
            #     style=style.fill(color=fill_color),
            #     locations=loc.body(columns=CV, rows=pl.col(CV).le(self.nzv_tol)),
            # )
            # .tab_style(
            #     style=style.fill(color=fill_color),
            #     locations=loc.body(columns=OOT, rows=pl.col(OOT).eq(True)),
            # )
            .opt_stylize(style=6, color="green")
        )

        return tabl
