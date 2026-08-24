import polars as pl
import polars.selectors as cs
from typing import Final
from collections.abc import Sequence
from great_tables import GT, loc, style
from scipy import stats

from ..base import Screener

MISS: Final[str] = "missing"
NPOS: Final[str] = "notpos"
MEDIAN: Final[str] = "median"
SCALED_MAD: Final[str] = "mad"
GSTD: Final[str] = "gstd"  # geometric standard deviation
SKEWNESS: Final[str] = "skewness"
SKEWED_LIMIT: Final[int] = 1
IS_SKEWED: Final[str] = "is_skewed"
K2: Final[str] = "K2"  # D'Agostino K^2 normality test
K2p: Final[str] = "K2 pval"  # D'Agostino K^2 normality test p-value
RCV: Final[str] = "rcv"
VARIABLE: Final[str] = "variable"
SCALE_FACTOR: Final[float] = 1.4826
MIN_VALUE: Final[str] = "min"
MAX_VALUE: Final[str] = "max"
LWR_BOUND: Final[str] = "lwr_bound"
UPR_BOUND: Final[str] = "upr_bound"
LWR_FENCE: Final[str] = "lwr_fence"
UPR_FENCE: Final[str] = "upr_fence"
LWR_LIMIT: Final[str] = "lwr_limit"
UPR_LIMIT: Final[str] = "upr_limit"


class AmtsScreener(Screener):
    """Find univariate outliers for numerical columns.

    Args:
        Screener (_type_): Screener base class.
    """

    def __init__(
        self, name: str, data: pl.DataFrame, alpha: float, kgstd: float
    ) -> None:
        super().__init__(name=name)
        self.data = data
        self.alpha = alpha
        self.kgstd = kgstd
        self.cols_sel = self.select_cols()
        self.data_sel = self.select_data()
        self.title = f"Univariate outliers' stats for '{name}'"

    def __repr__(self) -> str:
        # !r to use the repr() version of the variable (adds quotes)
        msg: str = f"AmtsScreener(name={self.name!r}, data={self.data.shape}, alpha={self.alpha}, kgstd={self.kgstd})"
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
        # NOTE: Must cast to float to avoid error messsage when integer. Remove
        data = self.data_sel

        summ = self.calc_stats(data)
        summ = self.add_cols_to_summ(summ)

        return summ

    def calc_stats(self, data: pl.DataFrame) -> pl.DataFrame:
        # NOTE: Must cast to float to avoid error messsage when integer. Remove
        data = self.data_sel.with_columns(pl.all().cast(pl.Float64))

        vals = []
        for col in data.columns:
            values = data.get_column(col).cast(pl.Float64)
            nmiss = values.null_count() + values.is_nan().sum()
            # remove NaN and Null
            values = values.fill_nan(None).drop_nulls()
            npositif = values.le(0).sum()  # type: ignore
            values_pos = values.filter(values.gt(0))
            median = round(values.median(), 3)  # type: ignore
            scaled_mad = (SCALE_FACTOR * (values - values.median())).abs().median()  # type: ignore
            min_val = min(values) if len(values) != 0 else float("NaN")
            max_val = max(values) if len(values) != 0 else float("NaN")
            gstd_val = stats.gstd(values_pos)
            skew_val = stats.skew(values_pos)
            is_skewed = abs(skew_val) > SKEWED_LIMIT
            K2_val, K2_pval = stats.normaltest(values)
            out = {
                VARIABLE: col,
                MISS: nmiss,
                NPOS: npositif,
                MEDIAN: median,
                SCALED_MAD: round(scaled_mad, 3),  # type: ignore
                MIN_VALUE: round(min_val, 3),
                MAX_VALUE: round(max_val, 3),
                GSTD: round(gstd_val, 2),
                SKEWNESS: round(skew_val, 1),
                IS_SKEWED: is_skewed,
                K2: round(K2_val, 2),  # too sensitive: always gives skewed
                K2p: round(K2_pval, 4),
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
                    self.zbounds(scaled_mad=x[SCALED_MAD], median=x[MEDIAN])[0],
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
                    self.zbounds(scaled_mad=x[SCALED_MAD], median=x[MEDIAN])[1],
                    3,
                ),
                return_dtype=pl.Float64,
            )
            .alias(UPR_BOUND)
        )

        # Tuckey's multiplicative fences method for skewed data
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

        summ = summ.with_columns(
            pl.when(pl.col(IS_SKEWED).eq(True))
            .then(pl.max_horizontal(LWR_FENCE, MIN_VALUE))
            .otherwise(pl.max_horizontal(LWR_BOUND, MIN_VALUE))
            .alias(LWR_LIMIT)
        )

        summ = summ.with_columns(
            pl.when(pl.col(IS_SKEWED).eq(True))
            .then(pl.min_horizontal(UPR_FENCE, MAX_VALUE))
            .otherwise(pl.min_horizontal(UPR_BOUND, MAX_VALUE))
            .alias(UPR_LIMIT)
        )

        return summ

    def zbounds(self, median: float, scaled_mad: float) -> tuple[float, float]:
        # lwr_zscore = stats.norm.ppf(self.alpha / 2)
        # upr_zscore = stats.norm.ppf(1 - (self.alpha / 2))
        zscore = stats.norm.ppf(1 - (self.alpha / 2))
        # we can use zscore with median because 1.4826 factor align the mad with normal distribution
        lwr_bound = median - zscore * scaled_mad
        upr_bound = median + zscore * scaled_mad
        out: tuple[float, float] = (lwr_bound, upr_bound)
        return out

    def get_outliers(self, cols: Sequence[str]) -> list[bool]:
        summ = self.summ
        df = self.data_sel
        summ_vars = summ.get_column(VARIABLE)
        check = [var for var in cols if var not in summ_vars]
        if check:
            msg: str = f"{len(check)} columns not in the outliers' summary."
            raise ValueError(msg)
        results = {}
        for col in cols:
            limits = (
                summ.filter(pl.col(VARIABLE).eq(col))
                .select([LWR_LIMIT, UPR_LIMIT])
                .row(0, named=True)
            )
            values = df.get_column(col)
            flags = [
                True if (val < limits[LWR_LIMIT] or val > limits[UPR_LIMIT]) else False
                for val in values
            ]
            results[col] = flags
        is_outliers = [False] * df.height
        for flags in results.values():
            is_outliers = [(x or y) for x, y in zip(is_outliers, flags)]
        return is_outliers

    def create_tabl(self) -> GT:
        summ = self._summ.select(pl.exclude(K2, K2p, "maha_score"))
        subtitle = f"data shape: {self.data_sel.shape}"
        SKEWED_COLOR: Final[str] = "paleturquoise"
        NOTSKEWED_COLOR: Final[str] = "lightseagreen"
        tabl = (
            GT(summ)
            .tab_header(title=self.title, subtitle=subtitle)
            .tab_stub(rowname_col=VARIABLE)
            .tab_spanner(label="Values", columns=[MISS, NPOS, MIN_VALUE, MAX_VALUE])
            .tab_spanner(label="Statistics", columns=[MEDIAN, SCALED_MAD, RCV, GSTD])
            .tab_spanner(label="Skewness", columns=[SKEWNESS, IS_SKEWED])
            .tab_spanner(label="Bounds", columns=[LWR_BOUND, UPR_BOUND])
            .tab_spanner(label="Fences", columns=[LWR_FENCE, UPR_FENCE])
            .tab_spanner(label="Limits", columns=[LWR_LIMIT, UPR_LIMIT])
            .tab_footnote(
                footnote=f"MAD adjusted by scale factor {SCALE_FACTOR}",
                locations=loc.column_labels(columns=[SCALED_MAD, RCV]),
            )
            .tab_footnote(
                footnote="Geometric standard deviation",
                locations=loc.column_labels(columns=GSTD),
            )
            .tab_footnote(
                footnote="Between -1, 1: Symmetrical. Negative: Left skewed. Positive: Right skewed.",
                locations=loc.column_labels(columns=SKEWNESS),
            )
            .tab_footnote(
                footnote=f"The data is skewed when absolute value of skewness > {SKEWED_LIMIT}.",
                locations=loc.column_labels(columns=IS_SKEWED),
            )
            .tab_footnote(
                footnote=f"alpha = {self.alpha / 2:.1%}, {1 - self.alpha / 2:.1%}",
                locations=loc.column_labels(columns=[LWR_BOUND, UPR_BOUND]),
            )
            .tab_footnote(
                footnote=f"geometric standard deviation = {self.kgstd}",
                locations=loc.column_labels(columns=[LWR_FENCE, UPR_FENCE]),
            )
            .tab_footnote(
                footnote="Using the bounds for symmetric data and the fences for skewed data within the min and max values.",
                locations=loc.column_labels(columns=[LWR_LIMIT, UPR_LIMIT]),
            )
            .tab_style(
                style=style.fill(color=SKEWED_COLOR),
                locations=loc.body(columns=IS_SKEWED, rows=pl.col(IS_SKEWED).eq(True)),
            )
            .tab_style(
                style=style.fill(color=NOTSKEWED_COLOR),
                locations=loc.body(columns=IS_SKEWED, rows=pl.col(IS_SKEWED).ne(True)),
            )
            .tab_style(
                style=style.text(weight="bold"),
                locations=loc.body(columns=[LWR_LIMIT, UPR_LIMIT]),
            )
            .tab_style(
                style=style.borders(sides=["left"], weight="1px", color="lightgray"),
                locations=loc.body(
                    columns=[MEDIAN, SKEWNESS, LWR_BOUND, LWR_FENCE, LWR_LIMIT]
                ),
            )
            .opt_stylize(style=6, color="green")
        )

        return tabl
