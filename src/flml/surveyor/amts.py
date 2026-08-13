import polars as pl
import polars.selectors as cs
from typing import Final
from great_tables import GT, loc as loc, style as style
from scipy import stats

from .base import Surveyor

MISS: Final[str] = "missing"
MEDIAN: Final[str] = "median"
SCALED_MAD: Final[str] = "mad"
RCV: Final[str] = "rcv"
VARIABLE: Final[str] = "variable"
SCALE_FACTOR: Final[float] = 1.4826
LWR_BOUND: Final[str] = "lwr_bound"
UPR_BOUND: Final[str] = "upr_bound"


class AmtsSurveyor(Surveyor):
    def __init__(self, name: str, data: pl.DataFrame, alpha: float = 0.10) -> None:
        super().__init__(name=name)
        self.data = data
        self.alpha = alpha
        self.cols_sel = self.select_cols()
        self.data_sel = self.select_data()

    def __repr__(self) -> str:
        # !r to use the repr() version of the variable (adds quotes)
        msg: str = f"AmtsSurveyor(name={self.name!r}, data={self.data.shape}, alpha={self.alpha})"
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
            SCALED_MAD: (SCALE_FACTOR * (pl.all() - pl.all().median()))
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
                (pl.col(SCALED_MAD) / pl.col(MEDIAN)).round(2).alias(RCV),
            ]
        )

        summ_df = summ_df.with_columns(
            pl.struct([SCALED_MAD, MEDIAN])
            .map_elements(
                lambda x: round(
                    self.Chi2_bounds(
                        self.alpha, scaled_mad=x[SCALED_MAD], median=x[MEDIAN]
                    )[0],
                    3,
                ),
                return_dtype=pl.Float64,
            )
            .alias(LWR_BOUND)
        )

        summ_df = summ_df.with_columns(
            pl.struct([SCALED_MAD, MEDIAN])
            .map_elements(
                lambda x: round(
                    self.Chi2_bounds(
                        self.alpha, scaled_mad=x[SCALED_MAD], median=x[MEDIAN]
                    )[1],
                    3,
                ),
                return_dtype=pl.Float64,
            )
            .alias(UPR_BOUND)
        )

        return summ_df

    def Chi2_bounds(
        self, alpha, median: float, scaled_mad: float
    ) -> tuple[float, float]:
        LWR_BOUND = stats.chi2.ppf(alpha / 2, df=1) ** 0.5
        UPR_BOUND = stats.chi2.ppf(1 - (alpha / 2), df=1) ** 0.5
        lwr: float = LWR_BOUND * scaled_mad - median
        upr: float = UPR_BOUND * scaled_mad + median
        out: tuple[float, float] = (lwr, upr)
        return out

    def create_tabl(self) -> GT:
        summ = self._summ
        subtitle = f"data shape: {self.data_sel.shape}"
        tabl = (
            GT(summ)
            .tab_header(title=self.title, subtitle=subtitle)
            .tab_stub(rowname_col=VARIABLE)
            .tab_spanner(label="Statistics", columns=[MEDIAN, SCALED_MAD, RCV])
            .tab_spanner(label="Bounds", columns=[LWR_BOUND, UPR_BOUND])
            .tab_footnote(
                footnote=f"MAD adjusted by scale factor {SCALE_FACTOR} provides an unbiased estimator of std",
                locations=loc.column_labels(columns=[SCALED_MAD, RCV]),
            )
            .tab_footnote(
                footnote=f"alpha = {self.alpha / 2}, {1 - self.alpha / 2}",
                locations=loc.column_labels(columns=[LWR_BOUND, UPR_BOUND]),
            )
            .opt_stylize(style=6, color="green")
        )

        return tabl
