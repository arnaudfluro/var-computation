from array import ArrayType

import numpy as np
from pandas import DataFrame


def compute_historical_var(daily_yields_df: DataFrame) -> float:
    """
        Computes the Historical Value at Risk (VaR) using the historical simulation method.

        This method uses the empirical distribution of past returns to estimate the
        maximum potential loss at a given confidence level. It makes no assumption
        about the underlying distribution of returns, relying solely on observed data.

        Advantages:
            - Simple to implement and interpret
            - No distributional assumptions required
            - Naturally captures fat tails and skewness from real market data

        Disadvantages:
            - Highly dependent on the historical window chosen
            - Cannot capture risks not present in the historical data (e.g. new market regimes)
            - Gives equal weight to all past observations, recent or distant

        Args:
            daily_yields_df (pd.DataFrame): DataFrame containing daily returns for the asset

        Returns:
            float: VaR95% estimate as a negative return
        """
    return daily_yields_df["Close"].quantile(0.05).item()


def compute_analytical_var(daily_yields_df: DataFrame) -> float:
    """
        Computes the Analytical (Parametric) Value at Risk (VaR95%) using a normal distribution.

        This method assumes that asset returns follow a normal distribution characterized
        by their historical mean (mu) and standard deviation (sigma). The VaR is derived
        directly from the closed-form formula: VaR = mu - z * sigma, where z is the
        z-score corresponding to the given confidence level.

        Advantages:
            - Extremely fast and computationally efficient
            - Easy to scale across large portfolios
            - Closed-form formula, no simulation required

        Disadvantages:
            - Assumes normality — underestimates tail risk
            - Poor performance during market crashes or extreme events

        Args:
            daily_yields_df (pd.DataFrame): DataFrame containing daily returns for the asset

        Returns:
            float: VaR estimate as a negative return
        """
    zscore = 1.645
    mu: float = daily_yields_df["Close"].mean().item()
    sigma: float = daily_yields_df["Close"].std().item()
    return mu - sigma * zscore

def compute_monte_carlo_var(daily_yields_df: DataFrame, nb_simulations: int) -> float:
    """
        Computes the Value at Risk (VaR95%) using the Monte Carlo simulation method.

        This method generates a large number of random return scenarios based on the
        historical mean and standard deviation of the asset returns. The VaR is then
        estimated as the percentile of the simulated distribution corresponding to
        the given confidence level.

        Advantages:
            - Highly flexible — can model complex distributions beyond normality
            - Captures a wide range of possible future scenarios
            - Scales well with PySpark for large portfolios or high simulation counts

        Disadvantages:
            - Computationally expensive compared to analytical methods
            - Results vary slightly between runs due to random sampling
            - Still relies on historical mu and sigma — sensitive to the chosen window

        Args:
            daily_yields_df: (pd.Dataframe): DataFrame containing daily returns for the asset
            nb_simulations (int): Number of random scenarios to simulate (default: 100,000)

        Returns:
            float: VaR estimate as a negative return
        """
    mu: float = daily_yields_df["Close"].mean().item()
    sigma: float = daily_yields_df["Close"].std().item()
    epsilon = np.random.standard_normal(nb_simulations)
    simulations = mu + sigma * epsilon
    return np.percentile(simulations, 5)
