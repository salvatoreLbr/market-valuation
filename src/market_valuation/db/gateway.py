from abc import ABC, abstractmethod
from datetime import date, datetime

import pandas as pd
from sqlalchemy import select, text

from market_valuation.db import schemas
from market_valuation.db.crud import (
    create_record,
    create_table,
    get_latest,
    get_table,
)
from market_valuation.db.main import Base, get_db
from market_valuation.db.models import (
    DataSimulationEV,
    Lists,
    StocksSimulationElliottWaves,
    StocksSimulationEV,
    StocksSimulationRetDistribution,
    StocksSimulationRSIMFI,
    Trades,
)


class Gateway(ABC):
    @abstractmethod
    def create_batch_process(
        self,
        model: Base,  # type: ignore
        info: list[schemas.BatchProcess],
    ): ...

    @abstractmethod
    def create_data_simulation_ev(
        self,
        model: Base,  # type: ignore
        info: list[schemas.DataSimulationEV],
    ): ...

    @abstractmethod
    def create_list(
        self,
        model: Base,  # type: ignore
        info: list[schemas.Lists],
    ): ...

    @abstractmethod
    def create_stocks_analytics(
        self,
        model: Base,  # type: ignore
        info: list[schemas.StocksAnalytics],
    ): ...

    @abstractmethod
    def create_stock_simulation_elliott_waves(
        self,
        model: Base,  # type: ignore
        info: list[schemas.StocksSimulationElliottWaves],  # type: ignore
    ): ...

    @abstractmethod
    def create_stocks_simulation_ev(
        self,
        model: Base,  # type: ignore
        info: list[schemas.StocksSimulationEV],
    ): ...

    @abstractmethod
    def create_stocks_simulation_ret_distribution(
        self,
        model: Base,  # type: ignore
        info: list[schemas.StocksSimulationRetDistribution],
    ): ...

    @abstractmethod
    def create_stocks_simulation_rsi_mfi(
        self,
        model: Base,  # type: ignore
        info: list[schemas.StocksSimulationRSIMFI],
    ): ...

    @abstractmethod
    def create_trades(
        self,
        model: Base,  # type: ignore
        info: list[schemas.Trades],
    ): ...

    @abstractmethod
    def create_users(
        self,
        model: Base,  # type: ignore
        info: list[schemas.Users],
    ): ...

    @abstractmethod
    def create_watchlist(
        self,
        model: Base,  # type: ignore
        info: list[schemas.Watchlist],
    ): ...

    @abstractmethod
    def get_list(self, user_id: int) -> list[str]: ...

    @abstractmethod
    def get_strategy_ev_info(self, token: str) -> pd.DataFrame: ...

    @abstractmethod
    def get_strategy_rsi_mfi_info(self, token: str) -> pd.DataFrame: ...

    @abstractmethod
    def save_data_simulation_ev(
        self,
        dict_data: schemas.DataSimulationEVCreate,
    ): ...

    @abstractmethod
    def save_data_simulation_ev_list(self, record_dict_list: list[dict]) -> bool: ...

    @abstractmethod
    def save_trades_list(self, record_dict_list: list[dict]) -> bool: ...

    @abstractmethod
    def get_latest_by_ticker(
        self,
        model: Base,  # type: ignore
        ticker: str,
    ) -> pd.DataFrame: ...

    @abstractmethod
    def save_strategy_ret_dist(
        self,
        dict_strategy: schemas.StocksSimulationRetDistributionCreate,
    ): ...

    @abstractmethod
    def save_strategy_rsi_mfi_info(
        self,
        dict_strategy: schemas.StocksSimulationRetDistributionCreate,
    ): ...

    @abstractmethod
    def save_strategy_ev_info(
        self, dict_strategy: schemas.StocksSimulationEVCreate
    ): ...

    @abstractmethod
    def save_strategy_elliott_waves(
        self,
        dict_strategy: schemas.StocksSimulationElliottWavesCreate,
    ): ...


class DBGateway(Gateway):
    def __init__(self) -> None:
        super().__init__()

    def _write_table(
        self,
        model: Base,  # type: ignore
        info: list[
            schemas.BatchProcess
            | schemas.StocksAnalytics
            | schemas.StocksSimulationElliottWaves
            | schemas.StocksSimulationEV
            | schemas.StocksSimulationRetDistribution
            | schemas.StocksSimulationRSIMFI
            | schemas.Trades
            | schemas.Users
            | schemas.Watchlist
        ],
    ) -> str:
        with get_db() as db_session:
            created, msg = create_table(db_session=db_session, model=model, info=info)
            if not created:
                raise Exception(msg)
            return msg

    def _update_seq_id(self, table_name: str):
        """Realign the PostgreSQL id sequence of ``table_name`` (after a restore)."""
        if table_name not in Base.metadata.tables:
            raise ValueError(f"Unknown table: {table_name}")
        with get_db() as db_session:
            #: table_name is validated against the ORM metadata above
            quoted_name = db_session.bind.dialect.identifier_preparer.quote(table_name)
            query = (
                "SELECT setval(pg_get_serial_sequence(:seq_table, 'id'), "  # table name validated above
                f"coalesce(max(id), 0) + 1, false) FROM public.{quoted_name}"
            )
            db_session.execute(text(query), {"seq_table": f'"{table_name}"'})
            db_session.commit()

    def create_batch_process(
        self,
        model: Base,  # type: ignore
        info: list[schemas.BatchProcessCreate],  # type: ignore
    ):
        self._write_table(model=model, info=info)

    def create_data_simulation_ev(
        self,
        model: Base,  # type: ignore
        info: list[schemas.DataSimulationEV],  # type: ignore
    ):
        self._write_table(model=model, info=info)

    def create_list(
        self,
        model: Base,  # type: ignore
        info: list[schemas.ListsCreate],  # type: ignore
    ):
        self._write_table(model=model, info=info)

    def create_stocks_analytics(
        self,
        model: Base,  # type: ignore
        info: list[schemas.StocksAnalyticsCreate],  # type: ignore
    ):
        self._write_table(model=model, info=info)

    def create_stock_simulation_elliott_waves(
        self,
        model: Base,  # type: ignore
        info: list[schemas.StocksSimulationElliottWaves],  # type: ignore
    ):
        self._write_table(model=model, info=info)

    def create_stocks_simulation_ev(
        self,
        model: Base,  # type: ignore
        info: list[schemas.StocksSimulationEVCreate],  # type: ignore
    ):
        self._write_table(model=model, info=info)

    def create_stocks_simulation_ret_distribution(
        self,
        model: Base,  # type: ignore
        info: list[schemas.StocksSimulationRetDistributionCreate],
    ):
        self._write_table(model=model, info=info)

    def create_stocks_simulation_rsi_mfi(
        self,
        model: Base,  # type: ignore
        info: list[schemas.StocksSimulationRSIMFICreate],
    ):
        self._write_table(model=model, info=info)

    def create_trades(
        self,
        model: Base,  # type: ignore
        info: list[schemas.TradesCreate],  # type: ignore
    ):
        self._write_table(model=model, info=info)

    def create_users(
        self,
        model: Base,  # type: ignore
        info: list[schemas.UsersCreate],  # type: ignore
    ):
        self._write_table(model=model, info=info)

    def create_watchlist(
        self,
        model: Base,  # type: ignore
        info: list[schemas.WatchlistCreate],  # type: ignore
    ):
        self._write_table(model=model, info=info)

    def get_list(self, user_id: int) -> list[str]:
        with get_db() as db_session:
            lists_df = get_table(
                db_session=db_session, model=Lists, filter_dict={"userId": user_id}
            )
        return list(lists_df.listName.unique()) if not lists_df.empty else []

    def _get_latest_strategy(
        self,
        model: Base,  # type: ignore
        ticker: str,
    ) -> pd.Series | pd.DataFrame:
        """Most recent analysis of the current year for ``ticker``."""
        current_year = date.today().year
        start_of_year = datetime(current_year, 1, 1)
        start_of_next_year = datetime(current_year + 1, 1, 1)
        with get_db() as db_session:
            stmt_obj = (
                select(model.__table__)
                .where(
                    model.ticker == ticker,
                    model.analysisDate >= start_of_year,
                    model.analysisDate < start_of_next_year,
                )
                .order_by(model.analysisDate.desc())
                .limit(1)
            )
            strategy_df = pd.read_sql(stmt_obj, db_session.connection())
        if strategy_df.empty:
            return pd.DataFrame()
        strategy_series = strategy_df.iloc[0, :]
        strategy_series["year"] = strategy_series["analysisDate"].year
        return strategy_series

    def get_strategy_ev_info(self, ticker: str) -> pd.Series | pd.DataFrame:
        return self._get_latest_strategy(StocksSimulationEV, ticker)

    def get_strategy_rsi_mfi_info(self, ticker: str) -> pd.Series | pd.DataFrame:
        return self._get_latest_strategy(StocksSimulationRSIMFI, ticker)

    def _save_record(self, model: Base, record_dict: dict) -> bool:  # type: ignore
        with get_db() as db_session:
            return create_record(
                db_session=db_session, model=model, record_dict=record_dict
            )

    def save_data_simulation_ev(self, dict_data: schemas.DataSimulationEVCreate):
        self._save_record(DataSimulationEV, dict_data)

    def save_data_simulation_ev_list(self, record_dict_list: list[dict]) -> bool:
        """Insert all the yearly rows of one EV run in a single statement."""
        with get_db() as db_session:
            created, _ = create_table(
                db_session=db_session, model=DataSimulationEV, info=record_dict_list
            )
        return created

    def save_trades_list(self, record_dict_list: list[dict]) -> bool:
        """Insert the trades of one analysis in a single statement."""
        with get_db() as db_session:
            created, msg = create_table(
                db_session=db_session, model=Trades, info=record_dict_list
            )
        if not created:
            raise Exception(msg)
        return created

    def get_latest_by_ticker(
        self,
        model: Base,  # type: ignore
        ticker: str,
    ) -> pd.DataFrame:
        """Latest analysis of ``model`` for ``ticker`` (empty if none)."""
        with get_db() as db_session:
            return get_latest(
                db_session=db_session, model=model, filter_dict={"ticker": ticker}
            )

    def save_strategy_rsi_mfi_info(
        self, dict_strategy: schemas.StocksSimulationRetDistributionCreate
    ):
        self._save_record(StocksSimulationRSIMFI, dict_strategy)

    def save_strategy_ev_info(self, dict_strategy: schemas.StocksSimulationEVCreate):
        self._save_record(StocksSimulationEV, dict_strategy)

    def save_strategy_ret_dist(
        self, dict_strategy: schemas.StocksSimulationRetDistributionCreate
    ):
        self._save_record(StocksSimulationRetDistribution, dict_strategy)

    def save_strategy_elliott_waves(
        self, dict_strategy: schemas.StocksSimulationElliottWavesCreate
    ):
        self._save_record(StocksSimulationElliottWaves, dict_strategy)
