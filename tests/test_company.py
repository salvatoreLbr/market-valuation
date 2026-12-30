from src.market_valuation.company import Company
from src.market_valuation.info_provider.get_info_yahoo import YahooQueryAdapter

if __name__ == "__main__":
    gateway = YahooQueryAdapter()
    company_obj = Company(gateway=gateway)

    cash_flow = company_obj.get_cash_flow("RACE.MI")
    info_obj = company_obj.get_info("DNR.MI")
    balance_sheet_list = company_obj.get_balance_sheet("DNR.MI")
    year_list = [bs.year for bs in balance_sheet_list]
    detail = True
    for year in year_list:
        print(f"#-- Data for year: {year}")
        balance_sheet_obj = [bs for bs in balance_sheet_list if bs.year == year][0]
        for key, item in balance_sheet_obj.__dict__.items():
            if key not in ["year", "month"]:
                if key in ["assets", "liabilities"]:
                    if detail:
                        if key == "assets":
                            print(
                                f"##--- Inventories: {round(item.get_inventories(), 2)}"
                            )
                            print(
                                f"##--- Current assets: {round(item.get_current_assets(), 2)}"
                            )
                            print(
                                f"##--- Long term assets: {round(item.get_long_term_assets(), 2)}"
                            )
                            print(
                                f"##--- Intangible assets: {round(item.get_intangible_assets(), 2)}"
                            )
                            print(
                                f"##--- Tangible assets: {round(item.get_tangible_assets(), 2)}"
                            )
                        else:
                            print(
                                f"##--- Current liabilities: {round(item.get_current_liabilities(), 2)}"
                            )
                            print(
                                f"##--- Long term debt: {round(item.get_long_term_debt(), 2)}"
                            )
                            print(f"##--- Equity: {round(item.get_equity(), 2)}")
                    else:
                        for key_sub, item_sub in item.__dict__.items():
                            print(f"##--- {key_sub}: {item_sub}")
                else:
                    print(f"##--- {key}: {item}")
