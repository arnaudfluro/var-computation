from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.functions import col, mean, stddev, percentile_approx
import numpy as np
from pandas import DataFrame as PandasDataFrame


def create_spark_session() -> SparkSession:
    """Creates and returns a local SparkSession."""
    return (SparkSession.builder
            .appName("VaR_MSTR")
            .master("local[*]")
            .getOrCreate())


def pandas_to_spark(spark: SparkSession, pandas_df: PandasDataFrame) -> DataFrame:
    """
    Converts a Pandas DataFrame to a Spark DataFrame.

    Args:
        spark: Active SparkSession
        pandas_df: Cleaned Pandas DataFrame with daily returns

    Returns:
        Spark DataFrame with daily returns
    """
    return spark.createDataFrame(pandas_df.reset_index())


def compute_historical_var_spark(spark_df: DataFrame) -> float:
    """
    Computes Historical VaR 95% using Spark.
    Uses percentile_approx — distributed equivalent of quantile.

    Args:
        spark_df: Spark DataFrame containing daily returns

    Returns:
        float: Historical VaR 95%
    """
    result = spark_df.select(
        percentile_approx(col("Close"), 0.05).alias("var_historical")
    ).collect()

    return result[0]["var_historical"]


def compute_analytical_var_spark(spark_df: DataFrame) -> float:
    """
    Computes Analytical VaR 95% using Spark.
    Calculates mu and sigma directly on the distributed DataFrame.

    Args:
        spark_df: Spark DataFrame containing daily returns

    Returns:
        float: Analytical VaR 95%
    """
    zscore: float = 1.645

    result = spark_df.select(
        mean(col("Close")).alias("mu"),
        stddev(col("Close")).alias("sigma")
    ).collect()

    mu: float = result[0]["mu"]
    sigma: float = result[0]["sigma"]

    return mu - zscore * sigma


def compute_monte_carlo_var_spark(spark_df: DataFrame, nb_simulations: int = 100_000) -> float:
    """
    Computes Monte Carlo VaR 95% using Spark.
    Retrieves mu and sigma from Spark, runs simulation with Numpy.

    Args:
        spark_df: Spark DataFrame containing daily returns
        nb_simulations: Number of simulations (default: 100_000)

    Returns:
        float: Monte Carlo VaR 95%
    """
    result = spark_df.select(
        mean(col("Close")).alias("mu"),
        stddev(col("Close")).alias("sigma")
    ).collect()

    mu: float = result[0]["mu"]
    sigma: float = result[0]["sigma"]

    epsilon = np.random.standard_normal(nb_simulations)
    simulations = mu + sigma * epsilon

    return float(np.percentile(simulations, 5))