import pandas as pd
from openpyxl import load_workbook


class GetDamodaranInfo:
    @staticmethod
    def get_erp_crp_tax_rate():
        """
        Get equity risk premium, country risk premium and tax rate by Country

        :return: df
        """
        wb = load_workbook(
            filename="market_info/equity_risk_premium.xlsx",
            read_only=True,
            data_only=True,
        )
        ws = wb["Country equity risk premiums"]
        # Read the cell values into a list of lists
        data_rows = []
        for row in ws["A1":"F158"]:
            data_cols = []
            for cell in row:
                data_cols.append(cell.value)
            data_rows.append(data_cols)
        df = pd.DataFrame(data_rows[1:], columns=data_rows[0])
        wb.close()

        return df

    @staticmethod
    def get_debt_cost():
        wb = load_workbook(
            filename="market_info/wacc_beta.xlsx", read_only=True, data_only=True
        )
        ws = wb["Industry Averages"]
        # Read the cell values into a list of lists
        data_rows = []
        for row in ws["A1":"L97"]:
            data_cols = []
            for cell in row:
                data_cols.append(cell.value)
            data_rows.append(data_cols)
        df = pd.DataFrame(data_rows[1:], columns=data_rows[0])
        wb.close()

        return df
