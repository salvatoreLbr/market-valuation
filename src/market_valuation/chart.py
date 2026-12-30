from datetime import date

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objs as go
from matplotlib.figure import Figure
from plotly.subplots import make_subplots
from scipy.stats import norm

from market_valuation.single_name.analysis_functions import ReturnsDistribution


def draw_stock_price_chart(price_df: pd.DataFrame, trade_df: pd.DataFrame) -> Figure:
    # Crea il grafico
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(price_df.date, price_df.close, linestyle="-")
    max_price = max(price_df.close)
    # Aggiungi linee verticali e etichette
    vertical_lines = trade_df.to_dict("records")
    for vertical_line in vertical_lines:
        date_trade = vertical_line["date_trade"]
        type_trade = vertical_line["type_trade"]
        price_trade = round(vertical_line["price_trade"], 2)
        if type_trade == "buy":
            color_line = "green"
        else:
            color_line = "red"
        ax.axvline(
            x=date_trade,
            color=color_line,
            linestyle="--",
            label=type_trade + " at " + str(price_trade),
        )
        ax.text(
            date_trade, max_price, type_trade, rotation=90, verticalalignment="bottom"
        )

    # Imposta i titoli e le etichette degli assi
    plt.xlabel("Data")
    plt.ylabel("Prezzo azione")

    # Mostra il grafico
    ax.grid(True)
    plt.tight_layout()

    return fig


def draw_returns_distribution(distribution_obj: ReturnsDistribution) -> Figure:
    """Normal densities of the daily, weekly and monthly returns."""
    fig, ax = plt.subplots()
    for stats_obj, style, label in (
        (distribution_obj.daily, "b", "Distribuzione normale giornaliera"),
        (distribution_obj.weekly, "r--", "Distribuzione normale settimanale"),
        (distribution_obj.monthly, "g", "Distribuzione normale mensile"),
    ):
        x_array = np.linspace(
            stats_obj.mean - 3 * stats_obj.std, stats_obj.mean + 3 * stats_obj.std, 1000
        )
        y_array = norm.pdf(x_array, loc=stats_obj.mean, scale=stats_obj.std)
        ax.plot(x_array, y_array, style, label=label)
    ax.set_xlabel("Rendimento")
    ax.set_ylabel("Densità")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.35))
    return fig


def draw_strategy_ret_distr(
    df_tech_indicator: pd.DataFrame,
    trade_list: list[tuple[date, str, float]],
    buy_level: float,
    sell_level: float,
):
    """Prices with the trades (top) and the buy/sell levels (bottom)."""
    fig = make_subplots(rows=2, cols=1)
    line_chart = create_line_chart(
        fig=fig,
        df=df_tech_indicator,
        field_y_axis="close",
        field_x_axis="date",
        mode="markers",
        name="Prezzo azione",
        marker={
            "color": "DeepSkyBlue",
            "size": 2,
        },
        row=1,
    )
    #: Add vertical line (buy & sell)
    for trade in trade_list:
        y_values = [x for x in range(int(df_tech_indicator.close.max()))]
        line_chart = add_trendline(
            fig=line_chart,
            y_values=y_values,
            x_values=[trade[0].strftime("%Y-%m-%d") for _ in y_values],
            trendline_name=trade[1],
            color="red" if trade[1] == "sell" else "green",
            mode="lines",
            row=1,
        )
    #: Add horizontal line
    line_chart = add_trendline(
        fig=line_chart,
        y_values=np.ones(df_tech_indicator.shape[0]) * buy_level,
        x_values=df_tech_indicator.date,
        trendline_name="Buy level",
        color="green",
        row=2,
    )
    line_chart = add_trendline(
        fig=line_chart,
        y_values=np.ones(df_tech_indicator.shape[0]) * sell_level,
        x_values=df_tech_indicator.date,
        trendline_name="Sell level",
        color="red",
        row=2,
    )
    #: Add scatter plot
    line_chart = add_trendline(
        fig=line_chart,
        y_values=df_tech_indicator.coeff_norm_buy.values,
        x_values=df_tech_indicator.date,
        trendline_name="Buy dot",
        mode="markers",
        row=2,
        marker={
            "color": "DarkSeaGreen",
            "size": 2,
        },
    )
    line_chart = add_trendline(
        fig=line_chart,
        y_values=df_tech_indicator.coeff_norm_sell.values,
        x_values=df_tech_indicator.date,
        trendline_name="Sell dot",
        mode="markers",
        row=2,
        marker={
            "color": "IndianRed",
            "size": 2,
        },
    )
    fig.update_layout(showlegend=False)
    return line_chart


################
#### PyPlot ####
################


def add_trendline(
    fig: go.Figure,
    y_values: list[float | int],
    x_values: list[str],
    trendline_name: str,
    mode: str | None = "lines",
    color: str | None = "red",
    secondary_y: bool | None = False,
    marker: dict | None = None,
    row: int | None = 1,
    col: int | None = 1,
) -> go.Figure:
    x_values = [str(x) for x in x_values]
    trendline = go.Scatter(
        x=x_values,
        y=y_values,
        mode=mode,
        name=trendline_name,
        line=dict(color=color, width=3),
        marker=marker,
    )
    fig.add_trace(trendline, secondary_y=secondary_y, row=row, col=col)

    return fig


def create_bar_chart(
    df: pd.DataFrame,
    field_y_axis: str,
    field_x_axis: str,
    group: str | None = None,
    angle_labels: bool | None = False,
    text: str | None = None,
    title: str | None = "",
) -> go.Figure:
    df[field_x_axis] = df[field_x_axis].astype(str)
    fig = px.bar(
        df,
        x=field_x_axis,
        y=field_y_axis,
        color=group,
        text=text,
        title=title,
        barmode="group",
    )
    fig = set_bottom_central_leged(fig=fig)
    if angle_labels:
        fig.update_xaxes(
            tickangle=45
        )  # Inclina le etichette per migliorare la leggibilità

    return fig


def create_histogram_chart(
    df: pd.DataFrame,
    field_y_axis: str,
    field_x_axis: str,
    group: str,
    barmode: str | None = "group",
    angle_labels: bool | None = False,
) -> go.Figure:
    df[field_x_axis] = df[field_x_axis].astype(str)
    fig = px.histogram(df, x=field_x_axis, y=field_y_axis, color=group, barmode=barmode)
    fig = set_bottom_central_leged(fig=fig)
    if angle_labels:
        fig.update_xaxes(
            tickangle=45
        )  # Inclina le etichette per migliorare la leggibilità

    return fig


def create_line_chart(
    fig: go.Figure,
    df: pd.DataFrame,
    field_y_axis: str,
    field_x_axis: str,
    mode: str,
    name: str,
    row: int | None = 1,
    col: int | None = 1,
    marker: dict | None = None,
) -> go.Figure:
    fig.add_trace(
        go.Scatter(
            x=df[field_x_axis], y=df[field_y_axis], mode=mode, name=name, marker=marker
        ),
        row=row,
        col=col,
    )

    return fig


def create_pie_chart(
    df: pd.DataFrame, field_value: str, field_category: str
) -> go.Figure:
    """Function for creating pie chart. \n
    In df you have: \n
        - field_value: that are value as number
        - field_category: that are classification
    Function compute %value given field_value and use % for building pie chart.

    Args:
        df (pd.DataFrame): _description_
        field_value (str): _description_
        field_category (str): _description_

    Returns:
        LayerChart: _description_
    """
    fig = px.pie(
        df,
        values=field_value,
        names=field_category,
    )
    fig = set_bottom_central_leged(fig=fig)

    return fig


def set_bottom_central_leged(fig: go.Figure) -> go.Figure:
    fig.update_layout(
        legend=dict(
            orientation="h",  # Orientamento orizzontale
            yanchor="bottom",  # Allinea la leggenda in basso verticalmente
            y=-0.5,  # Posiziona la leggenda leggermente sotto il grafico
            xanchor="center",  # Centra orizzontalmente
            x=0.5,  # Posiziona la leggenda al centro orizzontalmente
        )
    )

    return fig
