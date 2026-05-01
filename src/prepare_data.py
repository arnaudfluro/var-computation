from pandas import DataFrame


def prepare_data(dataframe_price: DataFrame):
    """
    Prepare the data
    :param dataframe_price: Historical close prices for a specific stock
    :return: The data normalized with the daily yield
    """
    df_normalized = dataframe_price[dataframe_price["Close"] > 0]
    df_normalized = df_normalized[["Close"]].ffill().drop_duplicates()
    return df_normalized.pct_change().dropna()

def prepare_data_spark(dataframe_price: DataFrame):
    """
    Prepare the data
    :param dataframe_price: Historical close prices for a specific stock
    :return: The data normalized with the daily yield
    """
    df_normalized = dataframe_price[dataframe_price["Close"] > 0]
    df_normalized = df_normalized[["Close"]].ffill().drop_duplicates()
    return df_normalized.pct_change().dropna()