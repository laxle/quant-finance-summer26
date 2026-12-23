import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

trial_sizes = [1000, 10000, 100000]
theoretical_probability = 1 / 6

RESULTS_DIR = Path(__file__).resolve().parent / "results"

colors = [
    "#b08f7a",
    "#5b3113",
    "#efbfc2",
    "#a7626b",
    "#cacd7d",
    "#706c3e"
]

def simulate_dice_roll(n, rng):
    # gen random dice rolls
    rolls = rng.integers(1, 7, size=n)

    # count freq of each outcome
    counts = np.bincount(rolls, minlength=7)[1:]

    # calc experimental probabilities
    probabilities = counts / n

    # calc absolute errors
    absolute_errors = np.abs(
        probabilities - theoretical_probability
    )

    # calc overall error metrics
    mean_absolute_error = np.mean(absolute_errors)
    max_absolute_error = np.max(absolute_errors)

    # calc cumu probabilities
    trial_numbers = np.arange(1, n + 1)
    cumulative_probabilities = np.zeros((6, n))

    for face in range(1, 7):
        cumulative_counts = np.cumsum(rolls == face)

        cumulative_probabilities[face - 1] = (
            cumulative_counts / trial_numbers
        )

    # return sim results
    return {
        "n": n, 
        "counts": counts,
        "probabilities": probabilities,
        "absolute_errors": absolute_errors,
        "mean_absolute_error": mean_absolute_error,
        "max_absolute_error": max_absolute_error,
        "trial_numbers": trial_numbers,
        "cumulative_probabilities": cumulative_probabilities
    }

def print_results(results):
    print(f"number of trials: {results['n']}")
    print(f"theoretical probability: {theoretical_probability:.5f}")

    for face in range(1, 7):
        print(
            f"face {face}: "
            f"count = {results['counts'][face - 1]}, "
            f"probability = {results['probabilities'][face - 1]:.5f}, "
            f"error = {results['absolute_errors'][face - 1]:.5f}"
        )

    print(
        f"mean absolute error: {results['mean_absolute_error']:.5f}"
        )
    print(
        f"max absolute error: {results['max_absolute_error']:.5f}")
    print("-" * 40)


def plot_convergence(results):
    RESULTS_DIR.mkdir(exist_ok=True)

    plt.figure(figsize=(10, 6))

    for face in range(1, 7):
        plt.plot(
            results["trial_numbers"],
            results["cumulative_probabilities"][face - 1],
            label=f"face {face}",
            color=colors[face - 1]
        )

    plt.axhline(
        y=theoretical_probability,
        color="red",
        linestyle="--",
        label="theoretical probability"
    )

    plt.title(f"Dice Roll Probability Convergence ({results['n']:,} Trials)")
    plt.xlabel("Number of trials")
    plt.ylabel("Probability")
    plt.ylim(0, 1)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / f"dice_convergence_{results['n']}.png",
        dpi=300
    )

    plt.close()


def plot_distribution(results):
    RESULTS_DIR.mkdir(exist_ok=True)
    plt.figure(figsize=(10, 6))

    plt.bar(
        np.arange(1, 7),
        results["probabilities"],
        color=colors
    )

    plt.axhline(
        y=theoretical_probability,
        color="red",
        linestyle="--",
        label="theoretical probability"
    )

    plt.title(f"Dice Roll Probability Distribution ({results['n']:,} Trials)")
    plt.xlabel("Dice face")
    plt.ylabel("Probability")
    plt.xticks(np.arange(1, 7))
    plt.ylim(0, max(0.25, np.max(results["probabilities"]) * 1.1))
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / f"dice_distribution_{results['n']}.png",
        dpi=300
    )

    plt.close()


def plot_error_convergence(trial_sizes, mean_errors, max_errors):
    RESULTS_DIR.mkdir(exist_ok=True)
    
    plt.figure(figsize=(10, 6))

    plt.plot(
        trial_sizes,
        mean_errors,
        marker="o",
        color="#c7dd9d",
        label="mean absolute error"
    )

    plt.plot(
        trial_sizes,
        max_errors,
        marker="s",
        color="#ffbccd",
        label="max absolute error"
    )

    plt.xscale("log")
    plt.yscale("log")

    plt.title("Dice Roll Error Convergence")
    plt.xlabel("Number of trials")
    plt.ylabel("Absolute error")
    plt.legend()
    plt.grid(alpha=0.3, which="both")
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "dice_error_convergence.png",
        dpi=300
    )

    plt.close()

def run_dice_roll():
    rng = np.random.default_rng()

    mean_errors = []
    max_errors = []

    for n in trial_sizes:
        results = simulate_dice_roll(n, rng)

        mean_errors.append(results["mean_absolute_error"])
        max_errors.append(results["max_absolute_error"])

        print_results(results)
        plot_convergence(results)
        plot_distribution(results)

    plot_error_convergence(
        trial_sizes,
        mean_errors,
        max_errors
    )

    print(f"All graphs saved to: {RESULTS_DIR}")

if __name__ == "__main__":
    run_dice_roll()

print(f"All graphs saved to: {RESULTS_DIR}")
