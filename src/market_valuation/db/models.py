from sqlalchemy import Column, Date, DateTime, Float, ForeignKey, Integer, String
from sqlalchemy.orm import relationship

from market_valuation.db.database import Base


class BatchProcess(Base):
    __tablename__ = "BatchProcess"

    id = Column(Integer, primary_key=True)
    ticker = Column(String(100))
    companyName = Column(String(100))
    batchDate = Column(Date)


class Lists(Base):
    __tablename__ = "Lists"

    id = Column(Integer, primary_key=True)
    userId = Column(Integer, ForeignKey("Users.id"))
    listName = Column(String(100))

    users_link = relationship("Users", back_populates="list_link")


class StocksAnalytics(Base):
    __tablename__ = "StocksAnalytics"

    id = Column(Integer, primary_key=True)
    idRunEv = Column(String(100))
    ticker = Column(String(100))
    shortName = Column(String(100))
    analysisDateEV = Column(DateTime)
    priceFromComputedEV = Column(Float)
    strategyFromEV = Column(String(10))
    pe = Column(Float)
    analysisDateRSIMFI = Column(DateTime)
    firstDatePrice = Column(Date)
    firstPrice = Column(Float)
    lastDatePrice = Column(Date)
    lastPrice = Column(Float)
    retBuyHold = Column(Float)
    daysRSI = Column(Integer)
    buyLevelRSI = Column(Integer)
    sellLevelRSI = Column(Integer)
    retStrategyRSI = Column(Float)
    suggestionRSI = Column(String(20))
    nTradeRSI = Column(Integer)
    meanRetRSI = Column(Float)
    meanDaysRSI = Column(Integer)
    daysMFI = Column(Integer)
    buyLevelMFI = Column(Integer)
    sellLevelMFI = Column(Integer)
    retStrategyMFI = Column(Float)
    suggestionMFI = Column(String(20))
    nTradeMFI = Column(Integer)
    meanRetMFI = Column(Float)
    meanDaysMFI = Column(Integer)


class StocksSimulationEV(Base):
    __tablename__ = "StocksSimulationEV"

    id = Column(Integer, primary_key=True)
    userId = Column(Integer, ForeignKey("Users.id"))
    idRunEv = Column(String(100))
    ticker = Column(String(100))
    shortName = Column(String(100))
    analysisDate = Column(DateTime)
    firstDatePrice = Column(Date)
    firstPrice = Column(Float)
    lastDatePrice = Column(Date)
    lastPrice = Column(Float)
    wacc = Column(Float)
    revenueT = Column(Float)
    costsRatio = Column(Float)
    capexRatio = Column(Float)
    creditRatio = Column(Float)
    payablesRatio = Column(Float)
    ccnT = Column(Float)
    depreciation = Column(Float)
    enterpriseValue = Column(Float)
    sharesOutstanding = Column(Float)
    floatingShares = Column(Float)
    enterpriseToRevenue = Column(Float)
    priceYahooEV = Column(Float)
    priceFromComputedEV = Column(Float)
    strategyFromEV = Column(String(10))
    pe = Column(Float)
    forwardPe = Column(Float)
    strategyFromPe = Column(String(10))
    currency = Column(String(3))

    users_link = relationship("Users", back_populates="ev_link")


class DataSimulationEV(Base):
    __tablename__ = "DataSimulationEV"

    id = Column(Integer, primary_key=True)
    idRunEv = Column(String(100))
    ticker = Column(String(100))
    name = Column(String(100))
    year = Column(Integer)
    revenues = Column(Float)
    costs = Column(Float)
    ebit = Column(Float)
    depreciation = Column(Float)
    ebitda = Column(Float)
    capex = Column(Float)
    currentAssets = Column(Float)
    currentLiabilities = Column(Float)
    deltaCcn = Column(Float)
    taxRate = Column(Float)
    rocIncr = Column(Float)
    plowbackRatio = Column(Float)
    growthRate = Column(Float)
    fcf = Column(Float)
    wacc = Column(Float)
    ev = Column(Float)
    sharesOutstanding = Column(Float)
    stockPrice = Column(Float)


class StocksSimulationElliottWaves(Base):
    __tablename__ = "StocksSimulationElliottWaves"

    id = Column(Integer, primary_key=True)
    userId = Column(Integer, ForeignKey("Users.id"))
    ticker = Column(String(100))
    shortName = Column(String(100))
    analysisDate = Column(DateTime)
    firstDatePrice = Column(Date)
    firstPrice = Column(Float)
    lastDatePrice = Column(Date)
    lastPrice = Column(Float)
    interval = Column(String(100))
    period = Column(String(100))
    nDays = Column(Integer)
    retBuyHold = Column(Float)
    window_peak_through = Column(Integer)
    percEndOfTargetWave2 = Column(Float)
    percEndOfTargetWave3 = Column(Float)
    percEndOfTargetWave4 = Column(Float)
    percEndOfTargetWave5 = Column(Float)
    horizonDistribution = Column(String(10))
    maxStrategyRetEW = Column(Float)
    suggestionEW = Column(String(20))
    lastDateTradeEW = Column(Date)
    nTradeEW = Column(Integer)
    meanRetEW = Column(Float)
    meanDaysEW = Column(Float)
    #: Out of sample: prices not used to choose the parameters
    oosStartDate = Column(Date)
    retBuyHoldOOS = Column(Float)
    retStrategyOOSEW = Column(Float)
    nTradeOOSEW = Column(Integer)

    users_link = relationship("Users", back_populates="elliott_wave_link")


class StocksSimulationRetDistribution(Base):
    __tablename__ = "StocksSimulationRetDistribution"

    id = Column(Integer, primary_key=True)
    ticker = Column(String(100))
    shortName = Column(String(100))
    analysisDate = Column(DateTime)
    buyLevel = Column(Float)
    buyFrequency = Column(String(20))
    sellLevel = Column(Float)
    sellFrequency = Column(String(20))
    retStrategy = Column(Float)
    nTrades = Column(Integer)
    suggestion = Column(String(10))
    lastTradeDate = Column(Date)
    lastTradePrice = Column(Float)
    #: Out of sample: prices not used to choose the parameters
    oosStartDate = Column(Date)
    retBuyHoldOOS = Column(Float)
    retStrategyOOSRET = Column(Float)
    nTradeOOSRET = Column(Integer)


class StocksSimulationRSIMFI(Base):
    __tablename__ = "StocksSimulationRSIMFI"

    id = Column(Integer, primary_key=True)
    userId = Column(Integer, ForeignKey("Users.id"))
    ticker = Column(String(100))
    shortName = Column(String(100))
    analysisDate = Column(DateTime)
    firstDatePrice = Column(Date)
    firstPrice = Column(Float)
    lastDatePrice = Column(Date)
    lastPrice = Column(Float)
    interval = Column(String(100))
    period = Column(String(100))
    nDays = Column(Float)
    retBuyHold = Column(Float)
    daysRSI = Column(Integer)
    buyLevelRSI = Column(Integer)
    sellLevelRSI = Column(Integer)
    maxStrategyRetRSI = Column(Float)
    lastRSI = Column(Float)
    suggestionRSI = Column(String(20))
    lastDateTradeRSI = Column(Date)
    nTradeRSI = Column(Integer)
    meanRetRSI = Column(Float)
    meanDaysRSI = Column(Integer)
    daysMFI = Column(Integer)
    buyLevelMFI = Column(Integer)
    sellLevelMFI = Column(Integer)
    maxStrategyRetMFI = Column(Float)
    lastMFI = Column(Float)
    suggestionMFI = Column(String(20))
    lastDateTradeMFI = Column(Date)
    nTradeMFI = Column(Integer)
    meanRetMFI = Column(Float)
    meanDaysMFI = Column(Integer)
    #: Out of sample: prices not used to choose the parameters
    oosStartDate = Column(Date)
    retBuyHoldOOS = Column(Float)
    retStrategyOOSRSI = Column(Float)
    nTradeOOSRSI = Column(Integer)
    retStrategyOOSMFI = Column(Float)
    nTradeOOSMFI = Column(Integer)

    users_link = relationship("Users", back_populates="rsi_mfi_link")


class Trades(Base):
    __tablename__ = "Trades"

    id = Column(Integer, primary_key=True)
    ticker = Column(String(100))
    shortName = Column(String(100))
    analysisDate = Column(DateTime)
    indicator = Column(String(3))
    tradeDate = Column(Date)
    trade = Column(String(4))
    tradePrice = Column(Float)


class Users(Base):
    __tablename__ = "Users"

    id = Column(Integer, primary_key=True)
    name = Column(String(100))
    email = Column(String(100))
    password = Column(String(100))
    role = Column(String(5))

    watchlist_link = relationship("Watchlist", back_populates="users_link")
    rsi_mfi_link = relationship("StocksSimulationRSIMFI", back_populates="users_link")
    ev_link = relationship("StocksSimulationEV", back_populates="users_link")
    elliott_wave_link = relationship(
        "StocksSimulationElliottWaves", back_populates="users_link"
    )
    list_link = relationship("Lists", back_populates="users_link")


class Watchlist(Base):
    __tablename__ = "Watchlist"

    id = Column(Integer, primary_key=True)
    userId = Column(Integer, ForeignKey("Users.id"))
    listId = Column(Integer, ForeignKey("Lists.id"))
    ticker = Column(String(100))
    shortName = Column(String(100))

    users_link = relationship("Users", back_populates="watchlist_link")
