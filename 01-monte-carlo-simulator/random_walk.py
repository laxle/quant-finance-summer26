import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent / "results"

def simulate_random_walk(n_steps, n_walks, rng):
    # gen random steps
    steps = rng.choice(
        [-1, 1], 
        size=(n_walks, n_steps)
    )

    # calc cumulative positions
    positions = np.cumsum(steps, axis=1)

    # include initial position
    positions = np.insert(positions, 0, 0, axis = 1)

    # gen time steps
    time_steps = np.arange(0, n_steps + 1)

    #get final positions
    final_positions = positions[:, -1]

    # calc experimental stats
    mean_final_position = np.mean(final_positions)
    variance_final_position = np.var(final_positions)
    std_final_position = np.std(final_positions)

    # calc theoretical stats
    theoretical_mean = 0
    theoretical_variance = n_steps
    theoretical_std = np.sqrt(n_steps)

    # calc absolute errors
    mean_error = abs(
        mean_final_position - theoretical_mean
    )

    variance_error = abs(
        variance_final_position - theoretical_variance
    )

    std_error = abs(
        std_final_position - theoretical_std
    )

    # calc % errors
    variance_percentage_error = (
        variance_error / theoretical_variance * 100
    )

    std_percentage_error = (
        std_error / theoretical_std * 100
    )

    # calc stats across time
    mean_over_time = np.mean(positions, axis=0)
    variance_over_time = np.var(positions, axis=0)
    std_over_time = np.std(positions, axis=0)

    # calc theoretical stats across time
    theoretical_mean_over_time = np.zeros(n_steps + 1)
    theoretical_variance_over_time = time_steps
    theoretical_std_over_time = np.sqrt(time_steps)

    # return sim results
    return {
        "n_steps": n_steps,
        "n_walks": n_walks,
        "steps": steps,
        "positions": positions,
        "time_steps": time_steps,
        "final_positions": final_positions,
        "mean_final_position": mean_final_position,
        "variance_final_position": variance_final_position,
        "std_final_position": std_final_position,
        "theoretical_mean": theoretical_mean,
        "theoretical_variance": theoretical_variance,
        "theoretical_std": theoretical_std,
        "mean_error": mean_error,
        "variance_error": variance_error,
        "std_error": std_error,
        "variance_percentage_error": variance_percentage_error,
        "std_percentage_error": std_percentage_error,
        "mean_over_time": mean_over_time,
        "variance_over_time": variance_over_time,
        "std_over_time": std_over_time,
        "theoretical_mean_over_time": theoretical_mean_over_time,
        "theoretical_variance_over_time": theoretical_variance_over_time,
        "theoretical_std_over_time": theoretical_std_over_time
    }

def print_results(results):
    print(f"number of steps: {results['n_steps']:,}")
    print(f"number of walks: {results['n_walks']:,}")

    print("\nexperimental statistics:")
    print(f"mean: {results['mean_final_position']:.5f}")
    print(f"variance: {results['variance_final_position']:.5f}")
    print(f"standard deviation: {results['std_final_position']:.5f}")

    print("\ntheoretical statistics:")
    print(f"mean: {results['theoretical_mean']:.5f}")
    print(f"variance: {results['theoretical_variance']:.5f}")
    print(f"standard deviation: {results['theoretical_std']:.5f}")

    print("\nabsolute errors:")
    print(f"mean error: {results['mean_error']:.5f}")
    print(f"variance error: {results['variance_error']:.5f}")
    print(f"standard deviation error: {results['std_error']:.5f}")

    print("\npercentage errors:")
    print(f"variance error: {results['variance_percentage_error']:.5f}%")
    print(f"standard deviation error: {results['std_percentage_error']:.5f}%")

    print("-" * 40)

if __name__ == "__main__":
    rng = np.random.default_rng()

    results = simulate_random_walk(1000, 10000, rng)

    print_results(results)