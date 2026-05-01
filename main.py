# This is a sample Python script.
from src.compute_var_pandas import compute_historical_var, compute_analytical_var, compute_monte_carlo_var
from src.compute_var_spark import pandas_to_spark, compute_historical_var_spark, compute_analytical_var_spark, \
    compute_monte_carlo_var_spark, create_spark_session
from src.fetch_data import get_5y_prices_data
from src.prepare_data import prepare_data
import matplotlib

from src.visualize import plot_returns_distribution, plot_var_comparison

matplotlib.use("TkAgg")

if __name__ == '__main__':
    print("#" * 20)
    print("#" * 4 + " " * 3 + "PANDAS" + " " * 3 + "#" * 4)
    print("#" * 20)
    # Compute Var pandas
    Mstr_df = get_5y_prices_data("MSTR")
    mstr_daily_yield_df = prepare_data(Mstr_df)
    mstr_historical_var = compute_historical_var(mstr_daily_yield_df)
    mstr_analytical_var = compute_analytical_var(mstr_daily_yield_df)
    mstr_monte_carlo_var = compute_monte_carlo_var(mstr_daily_yield_df, 100_000)
    print(f"Historical Var: {mstr_historical_var}")
    print(f"Analytical Var: {mstr_analytical_var}")
    print(f"Monte Carlo Var: {mstr_monte_carlo_var}")

    plot_returns_distribution(mstr_daily_yield_df)
    plot_var_comparison(mstr_historical_var, mstr_analytical_var, mstr_monte_carlo_var)

    for i in range(5):
        print()
    print("#" * 20)
    print("#" * 4 + " " * 3 + "SPARK" + " " * 3 + "#" * 4)
    print("#" * 20)

    spark_session = create_spark_session()
    mstr_daily_yield_df_spark = pandas_to_spark(spark_session, mstr_daily_yield_df)
    mstr_historical_var = compute_historical_var_spark(mstr_daily_yield_df_spark)
    mstr_analytical_var = compute_analytical_var_spark(mstr_daily_yield_df_spark)
    mstr_monte_carlo_var = compute_monte_carlo_var_spark(mstr_daily_yield_df_spark, 100_000)

    print(f"Historical Var Spark: {mstr_historical_var}")
    print(f"Analytical Var Spark: {mstr_analytical_var}")
    print(f"Monte Carlo Var Spark: {mstr_monte_carlo_var}")