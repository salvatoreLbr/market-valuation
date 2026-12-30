"""CRUD helpers on top of SQLAlchemy.

Filters are dictionaries ``{column_name: value}`` translated into
parameterized SQL conditions (never into code to evaluate):
- a scalar value means ``column = value``;
- a list / tuple / set means ``column IN (...)``;
- ``None`` means ``column IS NULL``.
"""

from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd
from sqlalchemy import and_, delete, func, insert, select
from sqlalchemy.orm import Session

from market_valuation.db.main import Base


def _column(model: Base, column_name: str):  # type: ignore
    if column_name not in model.__table__.columns:
        raise ValueError(
            f"Column '{column_name}' does not exist in table {model.__tablename__}"
        )
    return model.__table__.columns[column_name]


def _where_clause_list(
    model: Base,  # type: ignore
    filter_dict: Mapping[str, Any] | None,
) -> list:
    clause_list = []
    for column_name, value in (filter_dict or {}).items():
        column_obj = _column(model, column_name)
        if isinstance(value, (list, tuple, set)):
            clause_list.append(column_obj.in_(list(value)))
        elif value is None:
            clause_list.append(column_obj.is_(None))
        else:
            clause_list.append(column_obj == value)
    return clause_list


def _read_df(db_session: Session, stmt_obj) -> pd.DataFrame:
    return pd.read_sql(stmt_obj, db_session.connection())


##############
### Create ###
##############
def create_table(
    db_session: Session,
    model: Base,  # type: ignore
    info: list[dict[str, Any]],
) -> tuple[bool, str]:
    """Insert the rows of ``info`` (list of dicts) in one bulk statement."""
    if len(info) == 0:
        return True, "nothing to insert"
    #: Unknown keys would be silently dropped by the bulk insert: reject them
    unknown_column_set = {key for row_dict in info for key in row_dict} - set(
        model.__table__.columns.keys()
    )
    if unknown_column_set:
        print(
            f"Table {model.__tablename__} NOT updated! "
            f"Unknown columns: {sorted(unknown_column_set)}"
        )
        return False, "UnknownColumn"
    try:
        db_session.execute(insert(model), list(info))
        db_session.commit()
        print(f"Table {model.__tablename__} updated! ({len(info)} rows)")
        return True, "ok"
    except Exception as e:
        db_session.rollback()
        print(f"Table {model.__tablename__} NOT updated! Exception: {e}")
        return False, e.__class__.__name__


def create_record(
    db_session: Session,
    model: Base,  # type: ignore
    record_dict: dict[str, Any],
) -> bool:
    """Insert one row; errors are logged and reported with ``False``."""
    created, _ = create_table(db_session=db_session, model=model, info=[record_dict])
    label = record_dict.get("ticker", record_dict.get("idRunEv", ""))
    if created:
        print(f"- Saved {model.__tablename__} for {label}")
    else:
        print(f"!!! There was an error! {model.__tablename__} not saved for {label}")
    return created


##############
### Select ###
##############
def get_table(
    db_session: Session,
    model: Base,  # type: ignore
    filter_dict: Mapping[str, Any] | None = None,
    order_by_list: Sequence[str] | None = None,
    limit: int | None = None,
) -> pd.DataFrame:
    """Rows of ``model`` matching ``filter_dict`` as a DataFrame.

    ``order_by_list`` items may start with ``-`` for descending order.
    """
    stmt_obj = select(model.__table__).where(*_where_clause_list(model, filter_dict))
    for column_name in order_by_list or []:
        descending = column_name.startswith("-")
        column_obj = _column(model, column_name.lstrip("-"))
        stmt_obj = stmt_obj.order_by(
            column_obj.desc() if descending else column_obj.asc()
        )
    if limit is not None:
        stmt_obj = stmt_obj.limit(limit)
    return _read_df(db_session, stmt_obj)


def get_latest(
    db_session: Session,
    model: Base,  # type: ignore
    group_by_list: Sequence[str] = ("ticker",),
    order_column: str = "analysisDate",
    filter_dict: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """For each group, the rows with the maximum ``order_column`` (ties kept).

    Equivalent to a pandas ``groupby(...).max()`` followed by an inner merge,
    but computed by the database.
    """
    table_obj = model.__table__
    group_column_list = [_column(model, name) for name in group_by_list]
    order_column_obj = _column(model, order_column)
    where_clause_list = _where_clause_list(model, filter_dict)
    max_subquery_obj = (
        select(*group_column_list, func.max(order_column_obj).label("max_value"))
        .where(*where_clause_list)
        .group_by(*group_column_list)
        .subquery()
    )
    join_condition_obj = and_(
        *[
            column_obj == max_subquery_obj.c[column_obj.name]
            for column_obj in group_column_list
        ],
        order_column_obj == max_subquery_obj.c.max_value,
    )
    stmt_obj = (
        select(table_obj)
        .select_from(table_obj.join(max_subquery_obj, join_condition_obj))
        .where(*where_clause_list)
    )
    return _read_df(db_session, stmt_obj)


##############
### Delete ###
##############
def delete_record(
    db_session: Session,
    model: Base,  # type: ignore
    filter_dict: Mapping[str, Any],
) -> int:
    """Delete the rows matching ``filter_dict`` (required: never deletes all)."""
    if not filter_dict:
        raise ValueError("delete_record requires a non-empty filter_dict")
    result_obj = db_session.execute(
        delete(model.__table__).where(*_where_clause_list(model, filter_dict))
    )
    db_session.commit()
    return result_obj.rowcount
