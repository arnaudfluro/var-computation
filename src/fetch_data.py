import yfinance
from pandas import DataFrame
from datetime import date
from dateutil.relativedelta import relativedelta


def get_5y_prices_data(ticker_name: str) -> DataFrame | None:
    """
    This function permit to get prices of a specific stock (ticker) on 5 years of historical data
    :param ticker_name: stock name to get the historical prices
    :return:
    """

    today = date.today()
    start = today - relativedelta(years=5)
    start_convert = start.strftime("%Y-%m-%d")
    today_convert = today.strftime("%Y-%m-%d")
    df = yfinance.download(ticker_name, start=start_convert, end=today_convert)
    df.columns = df.columns.droplevel(1)
    return df
