import polars as pl
from typing import Any, Final
from great_tables import GT, loc as gt_loc, style as gt_style
from feature_engine.selection import (
    DropConstantFeatures,
    DropDuplicateFeatures,
    DropCorrelatedFeatures,
)

from .base import Screener

CONST: Final[str] = "const"
QUASICONST: Final[str] = "quasiconst"
DUPL: Final[str] = "dupl"
CORR: Final[str] = "corr"
VARIABLE: Final[str] = "variable"


class FeatsScreener(Screener):
    def __init__(
        self,
        name: str,
        data: pl.DataFrame,
        const_tol: float = 1,
        quasiconst_tol: float = 0.9,
        corr_tol: float = 0.9,
    ) -> None:
        super().__init__(name=name)
        self.data = data
        self.const_tol = const_tol
        self.quasiconst_tol = quasiconst_tol
        self.corr_tol = corr_tol
        self.summ: pl.DataFrame = pl.DataFrame()

    def __repr__(self) -> str:
        # !r to use the repr() version of the variable (adds quotes)
        msg: str = f"FeatsScreener(data={self.data.shape})"
        return msg

    @property
    def tabl(self) -> GT:
        tabl = self.create_tabl()
        return tabl

    @property
    def screened_cols(self) -> dict[str, Any]:
        return self.screen_cols()

    def execute(self) -> None:
        self.summ = self.create_summary()

    def screen_cols(self) -> dict[str, Any]:
        data = self.data.to_pandas()

        specs: dict[str, float] = {
            CONST: self.const_tol,
            QUASICONST: self.quasiconst_tol,
            DUPL: 0,
            CORR: self.corr_tol,
        }
        screened_cols = {}
        for name, tol in specs.items():
            if name == CONST:
                sel = DropConstantFeatures(tol=tol, missing_values="ignore")  # noqa
                sel.fit(data)
                screened_cols[name] = sel.features_to_drop_
            elif name == QUASICONST:
                sel = DropConstantFeatures(tol=tol, missing_values="ignore")
                sel.fit(data)
                screened_cols[name] = sel.features_to_drop_
            elif name == DUPL:
                sel = DropDuplicateFeatures()
                sel.fit(data)
                screened_cols[name] = sel.duplicated_feature_sets_
            elif name == CORR:
                sel = DropCorrelatedFeatures(method="kendall", threshold=tol)
                sel.fit(data)
                screened_cols[name] = sel.correlated_feature_sets_
            else:
                msg: str = f"'{name}' is an invalid feature selection method."
                raise KeyError(msg)
        return screened_cols

    def create_summary(self) -> pl.DataFrame:
        data = self.data
        screened_cols = self.screened_cols
        summ = pl.DataFrame({VARIABLE: data.columns})
        summ = summ.with_columns(
            pl.col(VARIABLE).is_in(screened_cols[CONST]).alias(CONST),
            pl.col(VARIABLE).is_in(screened_cols[QUASICONST]).alias(QUASICONST),
            pl.lit(0).alias(DUPL),
            pl.lit(0).alias(CORR),
        )

        for i, vals in enumerate(screened_cols[DUPL], start=1):
            summ = summ.with_columns(
                pl.when(pl.col(VARIABLE).is_in(vals))
                .then(pl.lit(i))
                .otherwise(pl.col(DUPL))
                .alias(DUPL)
            )

        for i, vals in enumerate(screened_cols[CORR], start=1):
            # breakpoint()
            summ = summ.with_columns(
                pl.when(pl.col(VARIABLE).is_in(list(vals)))
                .then(pl.lit(i))
                .otherwise(pl.col(CORR))
                .alias(CORR)
            )

        return summ

    def create_tabl(self) -> GT:
        summ = self.summ
        a_color = "pink"
        # stats_cols = summ.select(cs.numeric()).columns
        subtitle = f"{summ.height} columns analysed"
        tabl = (
            GT(summ)
            .tab_header(title=self.title, subtitle=subtitle)
            .tab_stub(rowname_col=VARIABLE)
            # .tab_footnote(
            #     footnote=f"Out Of Tolerance: cv <= {self.nzv_tol}",
            #     locations=gt_loc.column_labels(columns="OOT"),
            # )
            .tab_style(
                # Define the visual style (red background color)
                style=gt_style.fill(color=a_color),
                # Target specific cells matching the condition
                locations=gt_loc.body(columns=CONST, rows=pl.col(CONST).eq(True)),
            )
            .tab_style(
                # Define the visual style (red background color)
                style=gt_style.fill(color=a_color),
                # Target specific cells matching the condition
                locations=gt_loc.body(
                    columns=QUASICONST, rows=pl.col(QUASICONST).eq(True)
                ),
            )
            .tab_style(
                # Define the visual style (red background color)
                style=gt_style.fill(color=a_color),
                # Target specific cells matching the condition
                locations=gt_loc.body(columns=DUPL, rows=pl.col(DUPL).ne(0)),
            )
            .tab_style(
                # Define the visual style (red background color)
                style=gt_style.fill(color=a_color),
                # Target specific cells matching the condition
                locations=gt_loc.body(columns=CORR, rows=pl.col(CORR).ne(0)),
            )
            .opt_stylize(style=2, color="red")
        )
        return tabl
