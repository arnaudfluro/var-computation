import matplotlib.pyplot as plt
from pandas import DataFrame


def plot_returns_distribution(daily_yields_df: DataFrame) -> None:
    """
    Plots the distribution of daily returns.

    Args:
        daily_yields_df (DataFrame): DataFrame containing daily returns for the stock
    """
    plt.figure(figsize=(10, 5))
    plt.hist(daily_yields_df["Close"], bins=50, color="steelblue", edgecolor="white", alpha=0.7)
    plt.title("MSTR Daily Returns Distribution")
    plt.xlabel("Daily Return")
    plt.ylabel("Frequency")
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_var_comparison(var_historical: float, var_analytical: float, var_montecarlo: float) -> None:
    """
    Plots a bar chart comparing the three VaR estimates.

    Args:
        var_historical (float): Historical VaR estimate
        var_analytical (float): Analytical VaR estimate
        var_montecarlo (float): Monte Carlo VaR estimate
    """
    methods = ["Historical", "Analytical", "Monte Carlo"]
    values = [abs(var_historical), abs(var_analytical), abs(var_montecarlo)]
    colors = ["red", "orange", "green"]

    plt.figure(figsize=(7, 5))
    plt.bar(methods, values, color=colors, alpha=0.7, edgecolor="white")
    plt.title("VaR 95% Comparison")
    plt.xlabel("Method")
    plt.ylabel("VaR (%)")
    ax = plt.gca()
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.1%}"))
    plt.tight_layout()
    plt.show()