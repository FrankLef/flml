import polars as pl
import polars.selectors as cs
from typing import Any, Final

from great_tables import GT, loc as gt_loc, style as gt_style

from ..base import Screener


NUNIQ: Final[str] = "nuniq"
NVALID: Final[str] = "nvalid"
MOST_FREQ: Final[str] = "most_freq"
SECOND_FREQ: Final[str] = "second_freq"
UNIQ_PCT: Final[str] = "uniq_pct"
FREQ_RATIO: Final[str] = "freq_ratio"
VARIABLE: Final[str] = "variable"
OOT: Final[str] = "OOT"


class StrsScreener(Screener):
    def __init__(
        self,
        name: str,
        data: pl.DataFrame,
        freq_tol: float = 95 / 5,
        uniq_tol: float = 0.05,
    ) -> None:
        super().__init__(name=name)
        self.data = data
        self.freq_tol = freq_tol
        self.uniq_tol = uniq_tol
        self.cols_sel = self.select_cols()
        self.data_sel = self.select_data()
        self._summ = pl.DataFrame()

    def __repr__(self) -> str:
        # !r to use the repr() version of the variable (adds quotes)
        msg: str = f"StrsScreener(data={self.data.shape}, freq_tol={self.freq_tol}, uniq_tol={self.uniq_tol})"
        return msg

    @property
    def tabl(self) -> GT:
        tabl = self.create_tabl()
        return tabl

    @property
    def screened_cols(self) -> list[str]:
        cols = self._summ.filter(pl.col(OOT)).get_column(VARIABLE).to_list()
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
        self._summ = self.create_summary()
        self._summ = self.out_of_tolerance()

    def create_summary(self) -> pl.DataFrame:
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
                out[MOST_FREQ] = top_freq[0]
                out[SECOND_FREQ] = top_freq[1]
            elif len(top_freq) == 1:
                out[MOST_FREQ] = top_freq[0]
                out[SECOND_FREQ] = float("NaN")
            else:
                out[MOST_FREQ] = float("NaN")
                out[SECOND_FREQ] = float("NaN")
            return out

        vals: list[dict[str, Any]] = []
        for col in data.columns:
            top_freq = get_top_freq(col)
            val = {
                VARIABLE: col,
                MOST_FREQ: top_freq[MOST_FREQ],
                SECOND_FREQ: top_freq[SECOND_FREQ],
                NUNIQ: data[col].drop_nulls().n_unique(),
                NVALID: data[col].drop_nulls().len(),
            }
            vals.append(val)
        summ = pl.from_dicts(vals)
        summ = self.add_cols_to_summ(summ)
        return summ

    def add_cols_to_summ(self, summ: pl.DataFrame) -> pl.DataFrame:
        summ = summ.with_columns(
            pl.when(pl.col(SECOND_FREQ).ge(0.0001))
            .then((pl.col(MOST_FREQ) / pl.col(SECOND_FREQ)).round(1))
            .otherwise(pl.lit(0))
            .alias(FREQ_RATIO)
        )

        summ = summ.with_columns(
            pl.when(pl.col(NVALID).ge(0.0001))
            .then((pl.col(NUNIQ) / pl.col(NVALID)).round(2))
            .otherwise(pl.lit(0))
            .alias(UNIQ_PCT)
        )
        return summ

    def out_of_tolerance(self) -> pl.DataFrame:
        summ = self._summ
        freq_tol = self.freq_tol
        uniq_tol = self.uniq_tol
        summ = summ.with_columns(
            (pl.col(FREQ_RATIO).ge(freq_tol) & pl.col(UNIQ_PCT).le(uniq_tol)).alias(OOT)
        )
        return summ

    def create_tabl(self) -> GT:
        summ = self._summ
        stats_cols = summ.select(cs.numeric()).columns
        fill_color = "pink"
        subtitle = f"{summ.height} columns analysed"
        tabl = (
            GT(summ)
            .tab_header(title=self.title, subtitle=subtitle)
            .tab_stub(rowname_col=VARIABLE)
            .tab_spanner(label="Statistics", columns=stats_cols)
            .tab_footnote(
                footnote="Number of times the most frequent value occurs",
                locations=gt_loc.column_labels(columns=MOST_FREQ),
            )
            .tab_footnote(
                footnote="Number of times the second most frequent value occurs",
                locations=gt_loc.column_labels(columns=SECOND_FREQ),
            )
            .tab_footnote(
                footnote="Excluding null values",
                locations=gt_loc.column_labels(columns=[NVALID, NUNIQ]),
            )
            .tab_footnote(
                footnote=f"Unique percent <= {self.uniq_tol:.0%}",
                locations=gt_loc.column_labels(columns=UNIQ_PCT),
            )
            .tab_footnote(
                footnote=f"Frequency ratio (most freq / second most freq) >= {self.freq_tol}",
                locations=gt_loc.column_labels(columns=FREQ_RATIO),
            )
            .tab_footnote(
                footnote=f"Out Of Tolerance: freq_ratio >= {self.freq_tol} & uniq_pct <= {self.uniq_tol:.0%}",
                locations=gt_loc.column_labels(columns=OOT),
            )
            .sub_values(columns=OOT, values=False, replacement="-")
            .tab_style(
                style=gt_style.fill(color=fill_color),
                locations=gt_loc.body(
                    columns=FREQ_RATIO, rows=pl.col(FREQ_RATIO).ge(self.freq_tol)
                ),
            )
            .tab_style(
                style=gt_style.fill(color=fill_color),
                locations=gt_loc.body(
                    columns=UNIQ_PCT, rows=pl.col(UNIQ_PCT).le(self.uniq_tol)
                ),
            )
            .tab_style(
                style=gt_style.fill(color=fill_color),
                locations=gt_loc.body(columns=OOT, rows=pl.col(OOT).eq(True)),
            )
            .opt_stylize(style=2, color="cyan")
        )

        return tabl
