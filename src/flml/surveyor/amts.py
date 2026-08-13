import polars as pl
import polars.selectors as cs
from typing import Final
from great_tables import GT, loc
from scipy.stats import chi2, gstd, skew

from .base import Surveyor

MISS: Final[str] = "missing"
NPOS: Final[str] = "notpos"
MEDIAN: Final[str] = "median"
SCALED_MAD: Final[str] = "mad"
GSTD: Final[str] = "gstd"  # geometric standard deviation
SKEWNESS: Final[str] = "skew"
RCV: Final[str] = "rcv"
VARIABLE: Final[str] = "variable"
SCALE_FACTOR: Final[float] = 1.4826
MIN_BOUND: Final[str] = "min"
MAX_BOUND: Final[str] = "max"
LWR_BOUND: Final[str] = "lwr_bound"
UPR_BOUND: Final[str] = "upr_bound"
LWR_FENCE: Final[str] = "lwr_fence"
UPR_FENCE: Final[str] = "upr_fence"


class AmtsSurveyor(Surveyor):
    def __init__(
        self, name: str, data: pl.DataFrame, alpha: float = 0.10, kgstd: float = 1.5
    ) -> None:
        super().__init__(name=name)
        self.data = data
        self.alpha = alpha
        self.kgstd = kgstd
        self.cols_sel = self.select_cols()
        self.data_sel = self.select_data()

    def __repr__(self) -> str:
        # !r to use the repr() version of the variable (adds quotes)
        msg: str = f"AmtsSurveyor(name={self.name!r}, data={self.data.shape}, alpha={self.alpha})"
        return msg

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
            NPOS: pl.all().le(0).sum().cast(pl.Float64),
            # STD: pl.all().std().round(3),
            MEDIAN: pl.all().median().round(3),
            SCALED_MAD: (SCALE_FACTOR * (pl.all() - pl.all().median()))
            .abs()
            .median()
            .round(3),
            # GSTD: gstd(pl.all())filter().round(2),
            # SKEWNESS: skew(pl.all()).round(2),
        }
        dfs = []
        for name, expr in specs.items():
            df = data.select(expr.name.keep()).with_columns(pl.lit(name).alias(STAT))
            dfs.append(df)
        stacked_dfs = pl.concat(dfs, how="vertical")

        summ = stacked_dfs.unpivot(
            on=None, index=STAT, variable_name=VARIABLE, value_name=VALUE
        ).pivot(
            on=STAT,
            values=VALUE,
            index=VARIABLE,
        )

        stats_df = self.calc_stats(data)
        summ = summ.join(stats_df, on=VARIABLE, how="inner")
        summ = self.add_cols_to_summ(summ)

        return summ

    def calc_stats(self, data: pl.DataFrame) -> pl.DataFrame:
        vals = []
        for var in data.columns:
            # NOTE: gt(0) discard automatically the NaN and nulls
            values = data.filter(pl.col(var).gt(0)).get_column(var)
            gstd_val = round(gstd(values), 2)
            skew_val = round(skew(values), 1)

            min_val = round(min(values), 3) if len(values) != 0 else float("NaN")
            max_val = round(max(values), 3) if len(values) != 0 else float("NaN")
            out = {
                VARIABLE: var,
                MIN_BOUND: min_val,
                MAX_BOUND: max_val,
                GSTD: gstd_val,
                SKEWNESS: skew_val,
            }
            vals.append(out)

        df = pl.from_dicts(vals)
        return df

    def add_cols_to_summ(self, summ: pl.DataFrame) -> pl.DataFrame:
        summ = summ.with_columns(
            [
                # (pl.col(STD) / pl.col(MEAN)).round(2).alias(CV),
                (pl.col(SCALED_MAD) / pl.col(MEDIAN)).round(2).alias(RCV),
            ]
        )

        summ = summ.with_columns(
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

        summ = summ.with_columns(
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

        summ = summ.with_columns(
            [
                (pl.col(MEDIAN) / (pl.col(GSTD) ** self.kgstd))
                .round(2)
                .alias(LWR_FENCE),
                (pl.col(MEDIAN) * (pl.col(GSTD) ** self.kgstd))
                .round(2)
                .alias(UPR_FENCE),
            ]
        )
        return summ

    def Chi2_bounds(
        self, alpha, median: float, scaled_mad: float
    ) -> tuple[float, float]:
        lwr_chi = chi2.ppf(alpha / 2, df=1) ** 0.5
        upr_chi = chi2.ppf(1 - (alpha / 2), df=1) ** 0.5
        lwr_bound = lwr_chi * scaled_mad - median
        upr_bound = upr_chi * scaled_mad + median
        out: tuple[float, float] = (lwr_bound, upr_bound)
        return out

    def create_tabl(self) -> GT:
        summ = self._summ
        subtitle = f"data shape: {self.data_sel.shape}"
        tabl = (
            GT(summ)
            .tab_header(title=self.title, subtitle=subtitle)
            .tab_stub(rowname_col=VARIABLE)
            .tab_spanner(
                label="Statistics", columns=[MEDIAN, SCALED_MAD, RCV, SKEWNESS, GSTD]
            )
            .tab_spanner(label="Bounds", columns=[LWR_BOUND, UPR_BOUND])
            .tab_spanner(label="Min/Max", columns=[MIN_BOUND, MAX_BOUND])
            .tab_spanner(label="Fences", columns=[LWR_FENCE, UPR_FENCE])
            .tab_footnote(
                footnote=f"MAD adjusted by scale factor {SCALE_FACTOR}",
                locations=loc.column_labels(columns=[SCALED_MAD, RCV]),
            )
            .tab_footnote(
                footnote=f"alpha = {self.alpha / 2}, {1 - self.alpha / 2}",
                locations=loc.column_labels(columns=[LWR_BOUND, UPR_BOUND]),
            )
            .tab_footnote(
                footnote=f"geom. std factor = {self.kgstd}",
                locations=loc.column_labels(columns=[LWR_FENCE, UPR_FENCE]),
            )
            .opt_stylize(style=6, color="green")
        )

        return tabl
