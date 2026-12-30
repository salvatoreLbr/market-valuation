from dataclasses import dataclass, field
from functools import cache
from typing import Any

#: SQLAlchemy 2.1 maps a bare ``postgresql://`` to psycopg 3: the project
# uses psycopg2 (``psycopg2-binary``), so the driver is explicit
POSTGRES_URL_PREFIX = "postgresql+psycopg2://"


def with_psycopg2_driver(url: str) -> str:
    """Use psycopg2 for a ``postgresql://`` / ``postgres://`` URL without driver."""
    for prefix in ("postgresql://", "postgres://"):
        if url.startswith(prefix):
            return POSTGRES_URL_PREFIX + url[len(prefix) :]
    return url


@dataclass(frozen=True)
class Config:
    """Secrets of the application (DB and login), read once and lazily.

    Never print or log an instance: it holds credentials (``repr`` is off).
    """

    DATABASE_NAME: str = field(default="", repr=False)
    DATABASE_USER: str = field(default="", repr=False)
    DATABASE_PSW: str = field(default="", repr=False)
    DATABASE_SERVER: str = field(default="", repr=False)
    ROUNDS: Any = field(default="", repr=False)

    @property
    def is_db_configured(self) -> bool:
        """Server, name and user of the application DB are set."""
        return bool(self.DATABASE_SERVER and self.DATABASE_NAME and self.DATABASE_USER)

    @property
    def DATABASE_URL(self) -> str:
        return (
            f"{POSTGRES_URL_PREFIX}{self.DATABASE_USER}:{self.DATABASE_PSW}"
            f"@{self.DATABASE_SERVER}/{self.DATABASE_NAME}"
        )

    @classmethod
    def from_secrets(cls, secrets_dict: dict) -> Config:
        """Build the config from a ``{"db": {...}, "login": {...}}`` mapping."""
        value_dict = {
            **dict(secrets_dict.get("db", {}) or {}),
            **dict(secrets_dict.get("login", {}) or {}),
        }
        field_set = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in value_dict.items() if k in field_set})


@cache
def get_config() -> Config:
    """Read the secrets (``.streamlit/secrets.toml`` or Streamlit Cloud) once.

    ``st.secrets`` is the only source, so the webapp, the CLI and the batch
    see the same values; it is imported here, on first use, and not at
    import time. Returns an empty config if the secrets are not available.
    """
    try:
        import streamlit as st

        secrets_dict = {
            "db": st.secrets.get("db", {}),
            "login": st.secrets.get("login", {}),
        }
    except Exception as e:
        print(f"Secrets not available, empty config used ({type(e).__name__})")
        secrets_dict = {}
    return Config.from_secrets(secrets_dict)


class SettingsClass:
    dict_month_int = {
        "jan": 1,
        "feb": 2,
        "mar": 3,
        "apr": 4,
        "may": 5,
        "jun": 6,
        "jul": 7,
        "aug": 8,
        "sep": 9,
        "oct": 10,
        "nov": 11,
        "dec": 12,
    }
    ev_info_to_print = {
        "ticker": "Codice società",
        "shortName": "Nome società",
        "lastDatePrice": "Data ultimo prezzo azione",
        "lastPrice": "Ultimo prezzo azione",
        "shareOutstanding": "Numero azioni complessive",
        "floatingShares": "Flottante",
        "priceYahooEV": "Prezzo azione 'teorico' in base all'E.V. di YahooFinance",
        "priceFromComputedEV": "Prezzo azione 'teorico' in base al DCF",
        "strategyFromEV": "Compra/Vendi in base al prezzo 'teorico'",
        "pe": "Price/Earnings attuale",
        "forwardPe": "Price/Earning forward",
        "mean_ret_revenues": "Variazione % media dei ricavi",
        "strategyFromPe": "Compra/Vendi in base al P/E",
    }
    ret_dist_info_to_print = {
        "ret_buy_hold": "Rendimento Buy&Hold",
        "ret_strategy": "Rendimento strategia distribuzione rendimenti",
        "freq_buy": "Finestra temporale per buy",
        "buy_level": "Livello per buy",
        "freq_sell": "Finestra temporale per sell",
        "sell_level": "Livello per sell",
        "n_trades": "Numero trades",
        "last_trade_date": "Ultima data trade",
        "last_trade_type": "Ultimo trade",
        "last_trade_price": "Ultimo trade price",
    }
    rsi_mfi_info_to_print = {
        "retBuyHold": "Rendimento Buy&Hold",
        "ret_rsi": "Rendimenti trades con RSI",
        "days_rsi": "Finestra temporale RSI (gg)",
        "buyLevelRSI": "Livello ingresso - RSI",
        "sellLevelRSI": "Livello uscita - RSI",
        "maxStrategyRetRSI": "Rendimento complessivo con strategia RSI",
        "meanRetRSI": "Rendimento medio trade con RSI",
        "meanDaysRSI": "Media durata strategia RSI (in gg)",
        "nTradeRSI": "Numero trade effettuati con RSI",
        "suggestion_rsi": "Compra/Vendi in base a RSI",
        "ret_mfi": "Rendimento trades con MFI",
        "days_mfi": "Finestra temporale MFI (gg)",
        "buyLevelMFI": "Livello ingresso - MFI",
        "sellLevelMFI": "Livello uscita - MFI",
        "maxStrategyRetMFI": "Rendimento complessivo con strategia MFI",
        "meanRetMFI": "Rendimento medio trade con MFI",
        "meanDaysMFI": "Media durata strategia MFI (in gg)",
        "nTradeMFI": "Numero trade effettuati con MFI",
        "suggestion_mfi": "Compra/Vendi in base a MFI",
    }
    percentage_value = [
        "retBuyHold",
        "ret_buy_hold",
        "ret_strategy",
        "maxStrategyRetRSI",
        "meanRetRSI",
        "maxStrategyRetMFI",
        "meanRetMFI",
    ]
    period_option_rsi = [
        # "3mo",
        # "6mo",
        # "1y",
        # "2y",
        # "5y",
        # "10y",
        # "ytd",
        "max",
    ]
