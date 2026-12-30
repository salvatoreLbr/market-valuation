from datetime import date, datetime
from typing import Annotated

from pydantic import BaseModel, BeforeValidator, validator

#: Missing values are empty strings in the CSV backups
BLANK_AS_NONE = BeforeValidator(lambda value: None if value == "" else value)
NullableInt = Annotated[int | None, BLANK_AS_NONE]
NullableFloat = Annotated[float | None, BLANK_AS_NONE]
NullableDate = Annotated[date | None, BLANK_AS_NONE]
NullableDatetime = Annotated[datetime | None, BLANK_AS_NONE]
NullableStr = Annotated[str | None, BLANK_AS_NONE]


class BatchProcessBase(BaseModel):
    ticker: str
    companyName: str
    batchDate: date


class BatchProcessCreate(BatchProcessBase):
    pass


class BatchProcess(BatchProcessBase):
    id: int
    ticker: str
    companyName: str
    batchDate: date


class ListsBase(BaseModel):
    userId: int
    listName: str


class ListsCreate(ListsBase):
    pass


class Lists(ListsBase):
    id: int
    userId: int
    listName: str


class StocksAnalyticsBase(BaseModel):
    idRunEv: NullableStr = None
    ticker: str
    shortName: NullableStr
    analysisDateEV: NullableDatetime
    priceFromComputedEV: NullableFloat
    strategyFromEV: NullableStr
    pe: NullableFloat
    analysisDateRSIMFI: NullableDatetime
    firstDatePrice: NullableDate
    firstPrice: NullableFloat
    lastDatePrice: NullableDate
    lastPrice: NullableFloat
    retBuyHold: NullableFloat
    daysRSI: NullableInt
    buyLevelRSI: NullableInt
    sellLevelRSI: NullableInt
    retStrategyRSI: NullableFloat
    suggestionRSI: NullableStr
    nTradeRSI: NullableInt
    meanRetRSI: NullableFloat
    meanDaysRSI: NullableInt
    daysMFI: NullableInt
    buyLevelMFI: NullableInt
    sellLevelMFI: NullableInt
    retStrategyMFI: NullableFloat
    suggestionMFI: NullableStr
    nTradeMFI: NullableInt
    meanRetMFI: NullableFloat
    meanDaysMFI: NullableInt

    @validator("firstDatePrice", "lastDatePrice", pre=True, allow_reuse=True)
    def cast_date(cls, v):
        if v == "":
            return None
        else:
            return v

    @validator(
        "daysRSI",
        "buyLevelRSI",
        "sellLevelRSI",
        "nTradeRSI",
        "meanDaysRSI",
        "daysMFI",
        "buyLevelMFI",
        "sellLevelMFI",
        "nTradeMFI",
        "meanDaysMFI",
        pre=True,
        allow_reuse=True,
    )
    def cast_int(cls, v):
        if isinstance(v, str):
            if v == "":
                return None
            else:
                return int(float(v))
        else:
            return v

    @validator(
        "priceFromComputedEV",
        "pe",
        "firstPrice",
        "lastPrice",
        "retBuyHold",
        "retStrategyRSI",
        "meanRetRSI",
        "retStrategyMFI",
        "meanRetMFI",
        pre=True,
        allow_reuse=True,
    )
    def cast_float(cls, v):
        if isinstance(v, str):
            if v == "":
                return None
            else:
                return float(v)
        else:
            return v


class StocksAnalyticsCreate(StocksAnalyticsBase):
    pass


class StocksAnalytics(StocksAnalyticsBase):
    id: int
    ticker: str
    shortName: NullableStr
    analysisDateEV: NullableDatetime
    priceFromComputedEV: NullableFloat
    strategyFromEV: NullableStr
    pe: NullableFloat
    analysisDateRSIMFI: NullableDatetime
    firstDatePrice: NullableDate
    firstPrice: NullableFloat
    lastDatePrice: NullableDate
    lastPrice: NullableFloat
    retBuyHold: NullableFloat
    daysRSI: NullableInt
    buyLevelRSI: NullableInt
    sellLevelRSI: NullableInt
    retStrategyRSI: NullableFloat
    suggestionRSI: NullableStr
    nTradeRSI: NullableInt
    meanRetRSI: NullableFloat
    meanDaysRSI: NullableInt
    daysMFI: NullableInt
    buyLevelMFI: NullableInt
    sellLevelMFI: NullableInt
    retStrategyMFI: NullableFloat
    suggestionMFI: NullableStr
    nTradeMFI: NullableInt
    meanRetMFI: NullableFloat
    meanDaysMFI: NullableInt


class StocksSimulationEVBase(BaseModel):
    userId: NullableInt = None
    idRunEv: NullableStr = None
    ticker: str
    shortName: NullableStr
    analysisDate: datetime
    firstDatePrice: NullableDate
    firstPrice: NullableFloat
    lastDatePrice: NullableDate
    lastPrice: NullableFloat
    wacc: NullableFloat
    revenueT: NullableFloat
    costsRatio: NullableFloat
    capexRatio: NullableFloat
    creditRatio: NullableFloat
    payablesRatio: NullableFloat
    ccnT: NullableFloat
    depreciation: NullableFloat
    enterpriseValue: NullableFloat
    sharesOutstanding: NullableFloat
    floatingShares: NullableFloat
    enterpriseToRevenue: NullableFloat
    priceYahooEV: NullableFloat
    priceFromComputedEV: NullableFloat
    strategyFromEV: NullableStr
    #: None when Yahoo doesn't provide a (positive) forward P/E
    pe: NullableFloat = None
    forwardPe: NullableFloat = None
    strategyFromPe: NullableStr
    currency: NullableStr

    @validator("pe", "forwardPe", pre=True, allow_reuse=True)
    def cast_optional_float(cls, v):
        #: Empty CSV cell means P/E not available (NULL)
        return None if v == "" else v

    @validator("idRunEv", pre=True, allow_reuse=True)
    def cast_optional_str(cls, v):
        #: Empty CSV cell means missing (NULL)
        return None if v == "" else v

    @validator("firstDatePrice", "lastDatePrice", pre=True, allow_reuse=True)
    def cast_date(cls, v):
        if v == "":
            return None
        else:
            return v

    @validator(
        "firstPrice",
        "lastPrice",
        "wacc",
        "revenueT",
        "costsRatio",
        "capexRatio",
        "creditRatio",
        "payablesRatio",
        "ccnT",
        "depreciation",
        "enterpriseValue",
        "sharesOutstanding",
        "floatingShares",
        "enterpriseToRevenue",
        "priceYahooEV",
        "priceFromComputedEV",
        pre=True,
        allow_reuse=True,
    )
    def cast_float(cls, v):
        if isinstance(v, str):
            if v == "":
                return None
            else:
                return float(v)
        else:
            return v


class StocksSimulationEVCreate(StocksSimulationEVBase):
    pass


class StocksSimulationEV(StocksSimulationEVBase):
    id: int
    userId: NullableInt = None
    ticker: str
    shortName: NullableStr
    analysisDate: datetime
    firstDatePrice: NullableDate
    firstPrice: NullableFloat
    lastDatePrice: NullableDate
    lastPrice: NullableFloat
    wacc: NullableFloat
    revenueT: NullableFloat
    costsRatio: NullableFloat
    capexRatio: NullableFloat
    creditRatio: NullableFloat
    payablesRatio: NullableFloat
    ccnT: NullableFloat
    depreciation: NullableFloat
    enterpriseValue: NullableFloat
    sharesOutstanding: NullableFloat
    floatingShares: NullableFloat
    enterpriseToRevenue: NullableFloat
    priceYahooEV: NullableFloat
    priceFromComputedEV: NullableFloat
    strategyFromEV: NullableStr
    pe: NullableFloat
    forwardPe: NullableFloat
    strategyFromPe: NullableStr
    currency: NullableStr


class StocksSimulationElliottWavesBase(BaseModel):
    userId: NullableInt = None
    ticker: str
    shortName: NullableStr
    analysisDate: datetime
    firstDatePrice: NullableDate
    firstPrice: NullableFloat
    lastDatePrice: NullableDate
    lastPrice: NullableFloat
    interval: NullableStr
    period: NullableStr
    nDays: NullableInt
    retBuyHold: NullableFloat
    window_peak_through: NullableInt
    percEndOfTargetWave2: NullableFloat
    #: Unused since the Elliott fix (December 2026): None
    percEndOfTargetWave3: NullableFloat = None
    percEndOfTargetWave4: NullableFloat
    percEndOfTargetWave5: NullableFloat = None
    horizonDistribution: NullableStr
    maxStrategyRetEW: NullableFloat
    suggestionEW: NullableStr
    lastDateTradeEW: NullableDate
    nTradeEW: NullableInt
    meanRetEW: NullableFloat
    meanDaysEW: NullableFloat
    oosStartDate: NullableDate = None
    retBuyHoldOOS: NullableFloat = None
    retStrategyOOSEW: NullableFloat = None
    nTradeOOSEW: NullableInt = None

    @validator(
        "lastDateTradeEW",
        pre=True,
        allow_reuse=True,
    )
    def cast_date(cls, v):
        if v == "":
            return None
        else:
            return v


class StocksSimulationElliottWavesCreate(StocksSimulationElliottWavesBase):
    pass


class StocksSimulationElliottWaves(StocksSimulationElliottWavesBase):
    id: int
    userId: NullableInt = None
    ticker: str
    shortName: NullableStr
    analysisDate: datetime
    firstDatePrice: NullableDate
    firstPrice: NullableFloat
    lastDatePrice: NullableDate
    lastPrice: NullableFloat
    interval: NullableStr
    period: NullableStr
    nDays: NullableInt
    retBuyHold: NullableFloat
    window_peak_through: NullableInt
    percEndOfTargetWave2: NullableFloat
    #: Unused since the Elliott fix (December 2026): None
    percEndOfTargetWave3: NullableFloat = None
    percEndOfTargetWave4: NullableFloat
    percEndOfTargetWave5: NullableFloat = None
    horizonDistribution: NullableStr
    maxStrategyRetEW: NullableFloat
    suggestionEW: NullableStr
    lastDateTradeEW: NullableDate
    nTradeEW: NullableInt
    meanRetEW: NullableFloat
    meanDaysEW: NullableFloat


class StocksSimulationRetDistributionBase(BaseModel):
    ticker: str
    shortName: NullableStr
    analysisDate: datetime
    buyLevel: NullableFloat
    buyFrequency: NullableStr
    sellLevel: NullableFloat
    sellFrequency: NullableStr
    retStrategy: NullableFloat
    nTrades: NullableInt
    suggestion: NullableStr
    lastTradeDate: NullableDate
    lastTradePrice: NullableFloat
    oosStartDate: NullableDate = None
    retBuyHoldOOS: NullableFloat = None
    retStrategyOOSRET: NullableFloat = None
    nTradeOOSRET: NullableInt = None

    @validator("lastTradeDate", pre=True, allow_reuse=True)
    def cast_date(cls, v):
        if v == "":
            return None
        else:
            return v

    @validator("nTrades", pre=True, allow_reuse=True)
    def cast_int(cls, v):
        if isinstance(v, str):
            if v == "":
                return None
            else:
                return int(float(v))
        else:
            return v

    @validator(
        "buyLevel",
        "sellLevel",
        "retStrategy",
        "lastTradePrice",
        pre=True,
        allow_reuse=True,
    )
    def cast_float(cls, v):
        if isinstance(v, str):
            if v == "":
                return None
            else:
                return float(v)
        else:
            return v


class StocksSimulationRetDistributionCreate(StocksSimulationRetDistributionBase):
    pass


class StocksSimulationRetDistribution(StocksSimulationRetDistributionBase):
    id: int
    ticker: str
    shortName: NullableStr
    analysisDate: datetime
    buyLevel: NullableFloat
    buyFrequency: NullableStr
    sellLevel: NullableFloat
    sellFrequency: NullableStr
    retStrategy: NullableFloat
    nTrades: NullableInt
    suggestion: NullableStr
    lastTradeDate: NullableDate
    lastTradePrice: NullableFloat


class StocksSimulationRSIMFIBase(BaseModel):
    userId: NullableInt = None
    ticker: str
    shortName: NullableStr
    analysisDate: datetime
    firstDatePrice: NullableDate
    firstPrice: NullableFloat
    lastDatePrice: NullableDate
    lastPrice: NullableFloat
    interval: NullableStr
    period: NullableStr
    nDays: NullableFloat
    retBuyHold: NullableFloat
    daysRSI: NullableInt
    buyLevelRSI: NullableInt
    sellLevelRSI: NullableInt
    maxStrategyRetRSI: NullableFloat
    lastRSI: NullableFloat
    suggestionRSI: NullableStr
    lastDateTradeRSI: NullableDate
    nTradeRSI: NullableInt
    meanRetRSI: NullableFloat
    meanDaysRSI: NullableInt
    daysMFI: NullableInt
    buyLevelMFI: NullableInt
    sellLevelMFI: NullableInt
    maxStrategyRetMFI: NullableFloat
    lastMFI: NullableFloat
    suggestionMFI: NullableStr
    lastDateTradeMFI: NullableDate
    nTradeMFI: NullableInt
    meanRetMFI: NullableFloat
    meanDaysMFI: NullableInt
    oosStartDate: NullableDate = None
    retBuyHoldOOS: NullableFloat = None
    retStrategyOOSRSI: NullableFloat = None
    nTradeOOSRSI: NullableInt = None
    retStrategyOOSMFI: NullableFloat = None
    nTradeOOSMFI: NullableInt = None

    @validator(
        "firstDatePrice",
        "lastDatePrice",
        "lastDateTradeRSI",
        "lastDateTradeMFI",
        pre=True,
        allow_reuse=True,
    )
    def cast_date(cls, v):
        if v == "":
            return None
        else:
            return v

    @validator(
        "daysRSI",
        "buyLevelRSI",
        "sellLevelRSI",
        "nTradeRSI",
        "meanDaysRSI",
        "daysMFI",
        "buyLevelMFI",
        "sellLevelMFI",
        "nTradeMFI",
        "meanDaysMFI",
        pre=True,
        allow_reuse=True,
    )
    def cast_int(cls, v):
        if isinstance(v, str):
            if v == "":
                return None
            else:
                return int(float(v))
        else:
            return v

    @validator(
        "firstPrice",
        "lastPrice",
        "nDays",
        "retBuyHold",
        "maxStrategyRetRSI",
        "lastRSI",
        "meanRetRSI",
        "maxStrategyRetMFI",
        "lastMFI",
        "meanRetMFI",
        pre=True,
        allow_reuse=True,
    )
    def cast_float(cls, v):
        if isinstance(v, str):
            if v == "":
                return None
            else:
                return float(v)
        else:
            return v


class StocksSimulationRSIMFICreate(StocksSimulationRSIMFIBase):
    pass


class StocksSimulationRSIMFI(StocksSimulationRSIMFIBase):
    id: int
    userId: NullableInt = None
    ticker: str
    shortName: NullableStr
    analysisDate: datetime
    firstDatePrice: NullableDate
    firstPrice: NullableFloat
    lastDatePrice: NullableDate
    lastPrice: NullableFloat
    interval: NullableStr
    period: NullableStr
    nDays: NullableFloat
    retBuyHold: NullableFloat
    daysRSI: NullableInt
    buyLevelRSI: NullableInt
    sellLevelRSI: NullableInt
    maxStrategyRetRSI: NullableFloat
    lastRSI: NullableFloat
    suggestionRSI: NullableStr
    lastDateTradeRSI: NullableDate
    nTradeRSI: NullableInt
    meanRetRSI: NullableFloat
    meanDaysRSI: NullableInt
    daysMFI: NullableInt
    buyLevelMFI: NullableInt
    sellLevelMFI: NullableInt
    maxStrategyRetMFI: NullableFloat
    lastMFI: NullableFloat
    suggestionMFI: NullableStr
    lastDateTradeMFI: NullableDate
    nTradeMFI: NullableInt
    meanRetMFI: NullableFloat
    meanDaysMFI: NullableInt


class TradesBase(BaseModel):
    ticker: str
    shortName: NullableStr
    analysisDate: datetime
    indicator: str
    tradeDate: NullableDate
    trade: str
    tradePrice: NullableFloat

    @validator("tradeDate", pre=True, allow_reuse=True)
    def cast_date(cls, v):
        if v == "":
            return None
        else:
            return v

    @validator("tradePrice", pre=True, allow_reuse=True)
    def cast_float(cls, v):
        if isinstance(v, str):
            if v == "":
                return None
            else:
                return float(v)
        else:
            return v


class TradesCreate(TradesBase):
    pass


class Trades(TradesBase):
    id: int
    ticker: str
    shortName: NullableStr
    analysisDate: datetime
    indicator: str
    tradeDate: NullableDate
    trade: str
    tradePrice: NullableFloat


class UsersBase(BaseModel):
    name: str
    email: str
    password: str
    role: str


class UsersCreate(UsersBase):
    pass


class Users(UsersBase):
    id: int
    name: str
    email: str
    password: str
    role: str


class WatchlistBase(BaseModel):
    userId: int
    listId: NullableInt = None
    ticker: str
    shortName: NullableStr


class WatchlistCreate(WatchlistBase):
    pass


class Watchlist(WatchlistBase):
    id: int
    userId: int
    listId: NullableInt = None
    ticker: str
    shortName: NullableStr


class DataSimulationEVBase(BaseModel):
    idRunEv: NullableStr
    ticker: str
    name: NullableStr
    year: int
    revenues: NullableFloat
    costs: NullableFloat
    ebit: NullableFloat
    depreciation: NullableFloat
    ebitda: NullableFloat
    capex: NullableFloat
    currentAssets: NullableFloat
    currentLiabilities: NullableFloat
    deltaCcn: NullableFloat
    taxRate: NullableFloat
    rocIncr: NullableFloat
    plowbackRatio: NullableFloat
    growthRate: NullableFloat
    fcf: NullableFloat
    wacc: NullableFloat = None
    ev: NullableFloat = None
    sharesOutstanding: NullableFloat = None
    stockPrice: NullableFloat = None

    @validator(
        "wacc", "ev", "sharesOutstanding", "stockPrice", pre=True, allow_reuse=True
    )
    def cast_optional_float(cls, v):
        #: Columns added after the first release: empty means missing (NULL)
        if isinstance(v, str):
            return None if v == "" else float(v)
        return v

    @validator(
        "revenues",
        "costs",
        "ebit",
        "depreciation",
        "ebitda",
        "capex",
        "currentAssets",
        "currentLiabilities",
        "deltaCcn",
        "taxRate",
        "rocIncr",
        "plowbackRatio",
        "growthRate",
        "fcf",
        pre=True,
        allow_reuse=True,
    )
    def cast_float(cls, v):
        if isinstance(v, str):
            if v == "":
                return None
            else:
                return float(v)
        else:
            return v

    @validator("year", pre=True, allow_reuse=True)
    def cast_int(cls, v):
        if isinstance(v, str):
            if v == "":
                return None
            else:
                return int(float(v))
        else:
            return v


class DataSimulationEVCreate(DataSimulationEVBase):
    pass


class DataSimulationEV(DataSimulationEVBase):
    id: int
    idRunEv: NullableStr
    ticker: str
    name: NullableStr
    year: int
    revenues: NullableFloat
    costs: NullableFloat
    ebit: NullableFloat
    depreciation: NullableFloat
    ebitda: NullableFloat
    capex: NullableFloat
    currentAssets: NullableFloat
    currentLiabilities: NullableFloat
    deltaCcn: NullableFloat
    taxRate: NullableFloat
    rocIncr: NullableFloat
    plowbackRatio: NullableFloat
    growthRate: NullableFloat
    fcf: NullableFloat
