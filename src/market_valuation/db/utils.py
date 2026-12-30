import os
from csv import DictReader
from pathlib import Path

from tqdm import tqdm

from market_valuation.db import schemas
from market_valuation.db.crud import (
    get_table,
)
from market_valuation.db.gateway import DBGateway
from market_valuation.db.main import get_db
from market_valuation.db.models import (
    BatchProcess,
    DataSimulationEV,
    Lists,
    StocksAnalytics,
    StocksSimulationElliottWaves,
    StocksSimulationEV,
    StocksSimulationRetDistribution,
    StocksSimulationRSIMFI,
    Trades,
    Users,
    Watchlist,
)

DICT_TABLES = {
    Users: {
        "create_func": "create_users",
        "schema": schemas.Users,
    },
    #: Before Watchlist, which refers to it
    Lists: {
        "create_func": "create_list",
        "schema": schemas.Lists,
    },
    BatchProcess: {
        "create_func": "create_batch_process",
        "schema": schemas.BatchProcess,
    },
    DataSimulationEV: {
        "create_func": "create_data_simulation_ev",
        "schema": schemas.DataSimulationEV,
    },
    StocksAnalytics: {
        "create_func": "create_stocks_analytics",
        "schema": schemas.StocksAnalytics,
    },
    StocksSimulationElliottWaves: {
        "create_func": "create_stock_simulation_elliott_waves",
        "schema": schemas.StocksSimulationElliottWaves,
    },
    StocksSimulationEV: {
        "create_func": "create_stocks_simulation_ev",
        "schema": schemas.StocksSimulationEV,
    },
    StocksSimulationRetDistribution: {
        "create_func": "create_stocks_simulation_ret_distribution",
        "schema": schemas.StocksSimulationRetDistribution,
    },
    StocksSimulationRSIMFI: {
        "create_func": "create_stocks_simulation_rsi_mfi",
        "schema": schemas.StocksSimulationRSIMFI,
    },
    Trades: {
        "create_func": "create_trades",
        "schema": schemas.Trades,
    },
    Watchlist: {
        "create_func": "create_watchlist",
        "schema": schemas.Watchlist,
    },
}


def create_back_up_db():
    """Dump every table listed in DICT_TABLES to backup/<table>.csv."""
    backup_path = Path(os.getcwd()).joinpath("backup")
    backup_path.mkdir(exist_ok=True)
    with get_db() as db_session:
        for table_obj in DICT_TABLES:
            table_df = get_table(db_session=db_session, model=table_obj)
            table_df.to_csv(
                backup_path.joinpath(table_obj.__tablename__ + ".csv"), index=False
            )


def create_db_from_csv(db_type: str):
    """Restore the tables from backup/<table>.csv (see create_back_up_db)."""
    gateway_obj = DBGateway()
    backup_path = Path(os.getcwd()).joinpath("backup")
    if not backup_path.exists():
        print("*** WARNING *** backup folder not exist")
        return
    for table_obj, item_dict in DICT_TABLES.items():
        table_name = table_obj.__tablename__
        print(f"#: Create table {table_name}")
        table_path = backup_path.joinpath(table_name + ".csv")
        if not table_path.exists():
            continue
        #: Open csv and copy rows in table db
        with open(file=table_path, mode="r") as file_obj:
            row_dict_list = [
                item_dict["schema"](**row_dict).__dict__
                for row_dict in tqdm(DictReader(file_obj))
            ]
        if len(row_dict_list) > 0:
            getattr(gateway_obj, item_dict["create_func"])(
                model=table_obj, info=row_dict_list
            )
        if db_type == "postgres":
            #: After copying data the id sequence of each table must be realigned
            #: see: https://stackoverflow.com/questions/8745051/postgres-manually-alter-sequence
            gateway_obj._update_seq_id(table_name=table_name)


if __name__ == "__main__":
    create_db_from_csv(db_type="postgres")
