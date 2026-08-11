from abc import ABC, abstractmethod


class Screener(ABC):
    @abstractmethod
    def execute(self, *args, **kwargs):
        pass

    @abstractmethod
    def print(self) -> None:
        pass
