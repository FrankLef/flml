import polars as pl
from typing import Any
from feature_engine.selection import (
    DropConstantFeatures,
    DropDuplicateFeatures,
    DropCorrelatedFeatures,
)


from .base import Screener


class FeatsScreener(Screener):
    def __init__(self, name: str, data: pl.DataFrame) -> None:
        super().__init__(name=name)
        self.data = data
        self.summ: pl.DataFrame = pl.DataFrame()
        self.const_tol: float = 1
        self.quasiconst_tol: float = 0.9
        self.corr_tol: float = 0.9

    def __repr__(self) -> str:
        # !r to use the repr() version of the variable (adds quotes)
        msg: str = f"FeatsScreener(data={self.data.shape})"
        return msg

    @property
    def screened_cols(self) -> dict[str, Any]:
        return self.screen_cols()

    def execute(self) -> None:
        self.summ = self.create_summary()

    def screen_cols(self) -> dict[str, Any]:
        data = self.data
        specs: dict[str, float] = {
            "const": self.const_tol,
            "quasiconst": self.quasiconst_tol,
            "drop": 0,
            "corr": self.corr_tol,
        }
        screened_cols = {}
        for name, tol in specs.items():
            if name == "const":
                sel = DropConstantFeatures(tol=tol, missing_values="ignore")  # noqa
                sel.fit(data)
                screened_cols[name] = sel.features_to_drop_
            elif name == "quasiconst":
                sel = DropConstantFeatures(tol=tol, missing_values="ignore")
                sel.fit(data)
                screened_cols[name] = sel.features_to_drop_
            elif name == "dupl":
                sel = DropDuplicateFeatures()
                sel.fit(data)
                screened_cols[name] = sel.duplicated_feature_sets_
            elif name == "corr":
                sel = DropCorrelatedFeatures(method="kendall", threshold=tol)
                sel.fit(data)
                screened_cols[name] = sel.correlated_feature_sets_
            else:
                msg: str = f"'{name}' is an invalid feature selection method."
                raise KeyError(msg)
        return screened_cols
