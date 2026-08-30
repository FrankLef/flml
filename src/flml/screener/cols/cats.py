import polars as pl
import polars.selectors as cs
from typing import Final, Any

from great_tables import GT, loc, style

from ...utils.value_cls import FloatPct
from ..base import Screener

NULL_NB: Final[str] = "null_nb"
UNIQ_NB: Final[str] = "uniq_nb"
NROWS: Final[str] = "nrows"
NROWS_PCT: Final[str] = "nrows_pct"
NCATS: Final[str] = "ncats"
NCATS_PCT: Final[str] = "ncats_pct"
TARGET_AMT: Final[str] = "target_amt"
TARGET_MEAN: Final[str] = "target_mean"
TARGET_PCT: Final[str] = "target_pct"
# TARGET_CUMPCT: Final[str] = "target_cumpct"
VARIABLE: Final[str] = "variable"


class CatsScreener(Screener):
    def __init__(
        self, name: str, data: pl.DataFrame, target_var: str, cutoff: float
    ) -> None:
        super().__init__(name=name)
        self.data = data
        self.target_var = target_var
        self.cutoff = FloatPct(cutoff)
        self.threshold = 1.0 - self.cutoff
        self.cols_sel = self.select_cols()
        self.data_sel = self.select_data()
        self._summ = pl.DataFrame()

    def __repr__(self) -> str:
        # !r to use the repr() version of the variable (adds quotes)
        msg: str = f"CatsScreener(data={self.data.shape}, target_var={self.target_var!r}, cutoff={self.cutoff})"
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
        self._summ = self.create_summary()

    def create_summary(self) -> pl.DataFrame:
        data = self.data_sel
        main_cats: dict[str, list[Any]] = {}
        metrics = []
        for col in self.cols_sel:
            a_col = data.get_column(col)
            cat_metrics = self.cat_metrics(cat_var=col)
            metrics.append(
                {
                    VARIABLE: col,
                    NULL_NB: a_col.null_count(),
                    UNIQ_NB: a_col.n_unique(),
                    NCATS: cat_metrics[NCATS],
                    NCATS_PCT: round(100 * cat_metrics[NCATS] / a_col.n_unique(), 1),
                    NROWS: cat_metrics[NROWS],
                    NROWS_PCT: cat_metrics[NROWS_PCT],
                    TARGET_MEAN: cat_metrics[TARGET_MEAN],
                    TARGET_PCT: cat_metrics[TARGET_PCT],
                }
            )
            main_cats[col] = cat_metrics["main_cats"]
        summ_df = pl.DataFrame(metrics)
        self._main_cats = main_cats
        return summ_df

    def cat_metrics(self, cat_var: str) -> dict[str, Any]:
        target_var = self.target_var
        threshold = self.threshold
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
            .filter(pl.col(TARGET_PCT).le(threshold))
        )

        nrows = grouped_df[NROWS].sum()
        nrows_pct = round(100 * nrows / raw_data.height, 1)
        target_sum = float(grouped_df[TARGET_AMT].sum())
        target_pct = round(
            100 * target_sum / float(raw_data[target_var].sum()),
            1,
        )
        try:
            target_mean = round(target_sum / float(grouped_df[NROWS].sum()), 2)
        except ZeroDivisionError as e:
            msg: str = "This error is usually caused by a cutoff rate that is too low."
            e.add_note(msg)
            raise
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
        summ = self._summ
        subtitle = f"{summ.height} columns analysed. Target cutoff {self.cutoff:.0%}."
        tabl = (
            GT(summ)
            .tab_header(title=self.title, subtitle=subtitle)
            .tab_stub(rowname_col=VARIABLE)
            .tab_spanner(label="Null/Uniq", columns=[NULL_NB, UNIQ_NB])
            .tab_spanner(label="Categories", columns=[NCATS, NCATS_PCT])
            .tab_spanner(label="Rows", columns=[NROWS, NROWS_PCT])
            .tab_spanner(label="Target", columns=[TARGET_MEAN, TARGET_PCT])
            .tab_footnote(
                footnote=f"Target cutoff: {self.cutoff:.0%}",
                locations=loc.column_labels(columns=TARGET_PCT),
            )
            .tab_style(
                style=style.text(weight="bold"),
                locations=loc.body(columns=[NCATS_PCT, NROWS_PCT, TARGET_PCT]),
            )
            .tab_style(
                style=style.borders(
                    sides="right", color="purple", style="double", weight="1px"
                ),
                locations=loc.body(columns=[UNIQ_NB, NCATS_PCT, NROWS_PCT]),
            )
            .opt_stylize(style=2, color="pink")
        )

        return tabl
