from enum import Enum

import numpy as np


class Frequency(Enum):
    ANNUALE = 1
    TRIMESTRALE = 4
    MENSILE = 12
    SETTIMANALE = 52
    GIORNALIERA = 252

    @classmethod
    def from_string(cls, valore):
        for membro in cls:
            if membro.name.lower() == valore.lower():  # Confronto case-insensitive
                return membro


class HistoricalSeries:
    def __init__(self, frequency: Frequency, series: np.array):
        self.frequency = frequency
        self.series = series


class Instrument:
    def __init__(self, ticker: str, isin: str, name: str):
        self.ticker = ticker
        self.isin = isin
        self.name = name

    def get_historical_series(self):
        pass


if __name__ == "__main__":
    prova = "ANNUALE"
    Frequency.from_string(prova)
