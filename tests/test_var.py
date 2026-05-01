import pytest

from src.compute_var_pandas import compute_historical_var, compute_analytical_var, compute_monte_carlo_var
from src.compute_var_spark import (create_spark_session, pandas_to_spark,
                                   compute_historical_var_spark, compute_analytical_var_spark,
                                   compute_monte_carlo_var_spark)
from src.fetch_data import get_5y_prices_data
from src.prepare_data import prepare_data


# ─── Fixtures ───────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def returns_df():
    """Loads and prepares MSTR daily returns once for the entire test session."""
    raw = get_5y_prices_data("MSTR")
    return prepare_data(raw)


@pytest.fixture(scope="session")
def spark():
    """Creates a single SparkSession for the entire test session."""
    session = create_spark_session()
    yield session
    session.stop()


@pytest.fixture(scope="session")
def spark_df(spark, returns_df):
    """Converts the Pandas DataFrame to Spark once for the entire test session."""
    return pandas_to_spark(spark, returns_df)


# ─── Pandas VaR Tests ────────

class TestPandasVaR:

    def test_historical_var_is_negative(self, returns_df):
        result = compute_historical_var(returns_df)
        assert result < 0, "Historical VaR must be negative"

    def test_historical_var_expected_value(self, returns_df):
        result = compute_historical_var(returns_df)
        assert round(result, 2) == -0.08, f"Expected -0.08, got {round(result, 2)}"

    def test_analytical_var_is_negative(self, returns_df):
        result = compute_analytical_var(returns_df)
        assert result < 0, "Analytical VaR must be negative"

    def test_analytical_var_expected_value(self, returns_df):
        result = compute_analytical_var(returns_df)
        assert round(result, 2) == -0.09, f"Expected -0.09, got {round(result, 2)}"

    def test_monte_carlo_var_is_negative(self, returns_df):
        result = compute_monte_carlo_var(returns_df, 100_000)
        assert result < 0, "Monte Carlo VaR must be negative"

    def test_monte_carlo_var_expected_value(self, returns_df):
        result = compute_monte_carlo_var(returns_df, 100_000)
        assert abs(result - (-0.09)) < 0.005, f"Monte Carlo VaR out of tolerance: {result}"

    def test_historical_var_less_extreme_than_analytical(self, returns_df):
        hist = compute_historical_var(returns_df)
        anal = compute_analytical_var(returns_df)
        assert hist > anal, "Historical VaR should be less extreme than Analytical for MSTR"


# ─── Spark VaR Tests ─────────────

class TestSparkVaR:

    def test_historical_var_spark_is_negative(self, spark_df):
        result = compute_historical_var_spark(spark_df)
        assert result < 0, "Spark Historical VaR must be negative"

    def test_historical_var_spark_expected_value(self, spark_df):
        result = compute_historical_var_spark(spark_df)
        assert round(result, 2) == -0.08, f"Expected -0.08, got {round(result, 2)}"

    def test_analytical_var_spark_is_negative(self, spark_df):
        result = compute_analytical_var_spark(spark_df)
        assert result < 0, "Spark Analytical VaR must be negative"

    def test_analytical_var_spark_expected_value(self, spark_df):
        result = compute_analytical_var_spark(spark_df)
        assert round(result, 2) == -0.09, f"Expected -0.09, got {round(result, 2)}"

    def test_monte_carlo_var_spark_is_negative(self, spark, spark_df):
        result = compute_monte_carlo_var_spark(spark_df, 100_000)
        assert result < 0, "Spark Monte Carlo VaR must be negative"

    def test_monte_carlo_var_spark_expected_value(self, spark, spark_df):
        result = compute_monte_carlo_var_spark(spark_df, 100_000)
        assert abs(result - (-0.09)) < 0.005, f"Spark Monte Carlo VaR out of tolerance: {result}"

    def test_spark_historical_close_to_pandas(self, returns_df, spark_df):
        pandas_result = compute_historical_var(returns_df)
        spark_result = compute_historical_var_spark(spark_df)
        assert abs(pandas_result - spark_result) < 0.01, (
            f"Pandas and Spark Historical VaR too different: {pandas_result} vs {spark_result}"
        )

    def test_spark_analytical_close_to_pandas(self, returns_df, spark_df):
        pandas_result = compute_analytical_var(returns_df)
        spark_result = compute_analytical_var_spark(spark_df)
        assert abs(pandas_result - spark_result) < 0.001, (
            f"Pandas and Spark Analytical VaR too different: {pandas_result} vs {spark_result}"
        )