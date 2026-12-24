import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

theoretical_probability = 0.5
trial_sizes = [1000, 10000, 100000]

RESULTS_DIR = Path(__file__).resolve().parent / "results"

def simulate_coin_toss(n, rng):
    # gen random coin tosses
    tosses = rng.integers(0, 2, size=n)

    heads = np.sum(tosses)
    tails = n - heads

    # calc experimental probabilities
    probability_heads = heads / n
    probability_tails = tails / n

    # calc absolute errors
    error_heads = abs(
        probability_heads - theoretical_probability
    )

    error_tails = abs(
        probability_tails - theoretical_probability
    )

    # calc cumu probabilities
    trial_numbers = np.arange(1, n + 1)

    cumulative_heads = np.cumsum(tosses)
    cumulative_tails = trial_numbers - cumulative_heads

    cumulative_probability_heads = cumulative_heads / trial_numbers
    cumulative_probability_tails = cumulative_tails / trial_numbers

    # return sim results
    return {
        "n": n,
        "heads": heads,
        "tails": tails,
        "probability_heads": probability_heads,
        "probability_tails": probability_tails,
        "error_heads": error_heads,
        "error_tails": error_tails,
        "trial_numbers": trial_numbers,
        "cumulative_probability_heads": cumulative_probability_heads,
        "cumulative_probability_tails": cumulative_probability_tails
    }

def print_results(results):
    print(f"number of trials: {results['n']}")
    print(f"heads: {results['heads']}")
    print(f"tails: {results['tails']}")
    print(f"probability of heads: {results['probability_heads']:.5f}")
    print(f"probability of tails: {results['probability_tails']:.5f}")
    print(f"theoretical probability: {theoretical_probability:.5f}")
    print(f"absolute error (heads): {results['error_heads']:.5f}")
    print(f"absolute error (tails): {results['error_tails']:.5f}")
    print("-" * 40)

def plot_results(results):
    RESULTS_DIR.mkdir(exist_ok=True)

    plt.figure(figsize=(10, 6))

    plt.plot(
        results["trial_numbers"],
        results["cumulative_probability_heads"],
        label="simulated heads",
        color="#c7dd9d"
    )

    plt.plot(
        results["trial_numbers"],
        results["cumulative_probability_tails"],
        label="simulated tails",        
        color="#ffbccd"
    )

    plt.axhline(
        y=theoretical_probability,
        color="red",
        linestyle="--",
        label="Theoretical probability"
    )

    plt.title(
        f"Coin Toss Probability Convergence ({results['n']:,} Trials)"
    )

    plt.xlabel("Number of trials")
    plt.ylabel("Probability")
    plt.ylim(0, 1)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / f"coin_toss_{results['n']}.png",
        dpi=300
    )

    plt.close()

def run_coin_toss():
    rng = np.random.default_rng()

    for n in trial_sizes:
        results = simulate_coin_toss(n, rng)

        print_results(results)
        plot_results(results)

    print(f"All graphs saved to: {RESULTS_DIR}")

if __name__ == "__main__":
    run_coin_toss()
