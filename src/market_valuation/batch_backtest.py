from datetime import date, datetime

from tqdm import tqdm

from market_valuation.cmd_cli import (
    backtest_all,
)
from market_valuation.company import Company
from market_valuation.db.crud import create_table, get_table
from market_valuation.db.main import get_db
from market_valuation.db.models import (
    BatchProcess,
    StocksAnalytics,
)
from market_valuation.info_provider.get_info_yahoo import YahooQueryAdapter

STOCKS_LIST = [
    "A2A",
    "ADIDAS",
    "ADOBE SYSTEMS INC",
    "ADVANCED MICRO DEVICES",
    "AIRBNB",
    "ALBEMARLE",
    "ALIBABA ADR",
    "ALLIANZ",
    "AMAZON",
    "AMPLIFON S.P.A",
    "ANIMA HOLDING",
    "APPLE",
    "ARCELORMITTAL",
    "ARM HOLDINGS ADR",
    "ASML HOLDING",
    "ATLASSIAN",
    "AZIMUT",
    "BAIDU",
    "BANCA GENERALI",
    "Banca Mediolanum",
    "BANCA MONTE DEI PASCHI DI SIENA",
    "BANCA POPOLARE DI SONDRIO",
    "BAMI.MI",
    "BARRICK GOLD",
    "BAYER",
    "BERKSHIRE HATHAWAY",
    "BESI",
    "BIONTECH",
    "BNP PARIBAS",
    "BOEING",
    "Booking Holdings Inc.",
    "BP PLC",
    "BPER Banca",
    "Brembo",
    "BROADCOM",
    "BRUNELLO CUCINELLI",
    "BUZZI UNICEM",
    "BYD",
    "CARNIVAL",
    "CITIGROUP",
    "CNH INDUSTRIAL US",
    "COCA-COLA",
    "COSTCO WHOLESALE CORP",
    "CREDEM",
    "CROWDSTRIKE HOLDINGS",
    "DANIELI",
    "DAVIDE CAMPARI-MILANO",
    "DEUTSCHE BANK",
    "DEUTSCHE TELEKOM",
    "DIASORIN",
    "DOORDASH",
    "DRAFTKINGS",
    "EBAY",
    "ELI LILLY AND CO",
    "ENEL",
    "ENI",
    "ERG",
    "ESSILORLUXOTTICA",
    "EXOR",
    "EXXON MOBIL",
    "FERRAGAMO",
    "FERRARI",
    "FERRETTI",
    "FINECO",
    "FREEPORT-MCMORAN COPPER & GOLD",
    "GENERAL ELECTRIC",
    "GENERALI",
    "GILEAD SCIENCES",
    "GLOBALFOUNDRIES",
    "GOOGLE C",
    "HERA",
    "HERMES INTERNATIONAL",
    "INFINEON",
    "INTEL",
    "INTERPUMP GROUP",
    "INTESA SANPAOLO",
    "INWIT",
    "IREN",
    "ITALGAS",
    "IVECO GROUP",
    "JD.COM",
    "JP MORGAN CHASE",
    "KERING",
    "LEONARDO",
    "LOREAL",
    "LOTTOMATICA",
    "LVMH",
    "MAIRE",
    "MCDONALDS",
    "MEDIOBANCA",
    "Mercedes-Benz Group AG",
    "MERCK & CO",
    "Meta Platforms Inc",
    "MFE - MEDIAFOREUROPE",
    "MICRON TECHNOLOGY",
    "MICROSOFT",
    "MODERNA",
    "MONCLER",
    "MongoDB",
    "NETAPP",
    "NETFLIX",
    "NEXI",
    "NIKE",
    "NIO Inc",
    "NOVO NORDISK",
    "NVIDIA",
    "PALANTIR TECHNOLOGIES",
    "PALO ALTO NETWORKS",
    "PAYPAL",
    "PFIZER",
    "PIRELLI",
    "PORSCHE VZ",
    "POSTE ITALIANE SPA",
    "PRADA",
    "PRYSMIAN",
    "QUALCOMM",
    "RECORDATI",
    "REDDIT",
    "RELX",
    "RENAULT",
    "REPLY",
    "RHEINMETALL",
    "ROBINHOOD MARKETS",
    "ROLLS ROYCE",
    "RUBRIK",
    "SAFRAN",
    "SAIPEM",
    "SALESFORCE.COM",
    "SAP",
    "SESA",
    "SHELL PLC",
    "SHOPIFY",
    "SIEMENS",
    "SIEMENS ENERGY",
    "SNAM RETE GAS",
    "SOCIETE GENERALE",
    "SOLAREDGE TECHNOLOGIES",
    "SPOTIFY",
    "SQUARE",
    "STELLANTIS",
    "STMICROELECTRONICS IT",
    "SUPER MICRO COMPUTER",
    "TAIWAN SEMICONDUCTOR MANUFACTURING",
    "TECHNOGYM",
    "TECHNOPROBE",
    "TELECOM ITALIA",
    "TENARIS",
    "Tencent Holdings Ltd",
    "TERNA",
    "TESLA MOTORS",
    "TUI",
    "UBS",
    "UIPATH",
    "UNICREDIT",
    "UNIPOL",
    "UNITEDHEALTH GROUP",
    "VISA",
    "VOLKSWAGEN  PRIV ",
    "WALT DISNEY",
    "WEBUILD",
    "Xiaomi",
    "ZOOM VIDEO COMMUNICATIONS",
]


def batch_backtest_all(ticker_list: list[str], batch_date: date):
    #: Set financial_gateway
    financial_gateway = YahooQueryAdapter()
    #: Companies already processed in this batch (read once)
    with get_db() as db_session:
        batch_process_df = get_table(
            db_session=db_session,
            model=BatchProcess,
            filter_dict={"batchDate": batch_date},
        )
    done_company_set = set(batch_process_df.companyName)
    #: Loop for each ticker
    for company_name in tqdm(ticker_list):
        company_obj = Company(gateway=financial_gateway)
        data_df = company_obj.find_ticker(company_name)
        if data_df.empty:
            data_df = company_obj.find_ticker(company_name.split(" ")[0])
        if not data_df.empty:
            #: We find ticker so we try to do backtesting
            ticker = data_df.symbol.values[0]
            #: Skip companies already backtested in this batch
            if company_name not in done_company_set:
                company_obj = Company(gateway=YahooQueryAdapter(), ticker=ticker)
                short_name = company_obj.find_ticker(company=ticker).loc[0, "shortname"]
                ####################
                #: EV, MFI and RSI #
                ####################
                print(
                    f"Backtesting strategie di trading RSI, MFI e distribuzione dei rendimenti per la società: {short_name}"
                )
                results_tuple = backtest_all(ticker=ticker)
                fair_value_results_dict = results_tuple[0]
                trading_strategy_dict = results_tuple[1]
                analysisDate = datetime.today()
                #: Save in StocksAnalytics table
                stock_analytics_dict = {
                    "ticker": ticker,
                    "shortName": short_name,
                    "analysisDateEV": analysisDate,
                    "priceFromComputedEV": fair_value_results_dict[
                        "priceFromComputedEV"
                    ]
                    if "priceFromComputedEV" in fair_value_results_dict.keys()
                    else None,
                    "strategyFromEV": fair_value_results_dict["strategyFromEV"]
                    if "strategyFromEV" in fair_value_results_dict.keys()
                    else None,
                    "pe": fair_value_results_dict["pe"]
                    if "pe" in fair_value_results_dict.keys()
                    else None,
                    "analysisDateRSIMFI": analysisDate,
                    "firstDatePrice": fair_value_results_dict["firstDatePrice"]
                    if "firstDatePrice" in fair_value_results_dict.keys()
                    else None,
                    "firstPrice": fair_value_results_dict["firstPrice"]
                    if "firstPrice" in fair_value_results_dict.keys()
                    else None,
                    "lastDatePrice": fair_value_results_dict["lastDatePrice"]
                    if "lastDatePrice" in fair_value_results_dict.keys()
                    else None,
                    "lastPrice": fair_value_results_dict["lastPrice"]
                    if "lastPrice" in fair_value_results_dict.keys()
                    else None,
                    "retBuyHold": trading_strategy_dict["retBuyHold"]
                    if "retBuyHold" in trading_strategy_dict.keys()
                    else None,
                    "daysRSI": trading_strategy_dict["days_rsi"]
                    if "days_rsi" in trading_strategy_dict.keys()
                    else None,
                    "buyLevelRSI": trading_strategy_dict["buyLevelRSI"]
                    if "buyLevelRSI" in trading_strategy_dict.keys()
                    else None,
                    "sellLevelRSI": trading_strategy_dict["sellLevelRSI"]
                    if "sellLevelRSI" in trading_strategy_dict.keys()
                    else None,
                    "retStrategyRSI": trading_strategy_dict["maxStrategyRetRSI"]
                    if "maxStrategyRetRSI" in trading_strategy_dict.keys()
                    else None,
                    "suggestionRSI": trading_strategy_dict["suggestion_rsi"]
                    if "suggestion_rsi" in trading_strategy_dict.keys()
                    else None,
                    "nTradeRSI": trading_strategy_dict["nTradeRSI"]
                    if "nTradeRSI" in trading_strategy_dict.keys()
                    else None,
                    "meanRetRSI": trading_strategy_dict["meanRetRSI"]
                    if "meanRetRSI" in trading_strategy_dict.keys()
                    else None,
                    "meanDaysRSI": trading_strategy_dict["meanDaysRSI"]
                    if "meanDaysRSI" in trading_strategy_dict.keys()
                    else None,
                    "daysMFI": trading_strategy_dict["days_mfi"]
                    if "days_mfi" in trading_strategy_dict.keys()
                    else None,
                    "buyLevelMFI": trading_strategy_dict["buyLevelMFI"]
                    if "buyLevelMFI" in trading_strategy_dict.keys()
                    else None,
                    "sellLevelMFI": trading_strategy_dict["sellLevelMFI"]
                    if "sellLevelMFI" in trading_strategy_dict.keys()
                    else None,
                    "retStrategyMFI": trading_strategy_dict["maxStrategyRetMFI"]
                    if "maxStrategyRetMFI" in trading_strategy_dict.keys()
                    else None,
                    "suggestionMFI": trading_strategy_dict["suggestion_mfi"]
                    if "suggestion_mfi" in trading_strategy_dict.keys()
                    else None,
                    "nTradeMFI": trading_strategy_dict["nTradeMFI"]
                    if "nTradeMFI" in trading_strategy_dict.keys()
                    else None,
                    "meanRetMFI": trading_strategy_dict["meanRetMFI"]
                    if "meanRetMFI" in trading_strategy_dict.keys()
                    else None,
                    "meanDaysMFI": trading_strategy_dict["meanDaysMFI"]
                    if "meanDaysMFI" in trading_strategy_dict.keys()
                    else None,
                }
                with get_db() as db_session:
                    create_table(
                        db_session=db_session,
                        model=StocksAnalytics,
                        info=[stock_analytics_dict],
                    )
                #: Record batch progression
                with get_db() as db_session:
                    create_table(
                        db_session=db_session,
                        model=BatchProcess,
                        info=[
                            {
                                "ticker": ticker,
                                "companyName": company_name,
                                "batchDate": batch_date,
                            }
                        ],
                    )
                done_company_set.add(company_name)
        else:
            #: If not find ticker we skip to next stock
            continue


if __name__ == "__main__":
    batch_backtest_all(ticker_list=STOCKS_LIST, batch_date=date.today())
