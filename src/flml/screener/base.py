from abc import ABC, abstractmethod
import polars as pl
from rich import print as rprint
from rich.pretty import pprint as rpprint


class Screener(ABC):
    def __init__(self, name: str) -> None:
        self.name = name
        self._title: str = ""
        self._summ: pl.DataFrame = pl.DataFrame()

    @property
    def title(self) -> str:
        return self._title

    @title.setter
    def title(self, text: str) -> None:
        self._title = text

    @property
    def summ(self) -> pl.DataFrame:
        return self._summ

    @abstractmethod
    def execute(self, *args, **kwargs):
        pass

    @abstractmethod
    def create_summary(self, *args, **kwargs) -> pl.DataFrame:
        pass

    def print(self) -> None:
        rprint(self._title)
        with pl.Config(tbl_rows=-1, tbl_cols=-1):
            rpprint(self._summ)
