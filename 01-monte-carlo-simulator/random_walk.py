import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent / "results"

def simulate_random_walk(n_steps, rng):
    # gen random steps
    steps = rng.choice([-1, 1], size=n_steps)

    # calc cumulative positions
    positions = np.cumsum(steps)

    # include initial position
    positions = np.insert(positions, 0, 0)

    # gen time steps
    time_steps = np.arange(0, n_steps + 1)

    # return sim results
    return {
        "n_steps": n_steps,
        "steps": steps,
        "positions": positions,
        "time_steps": time_steps,
        "final_position": positions[-1]
    }

if __name__ == "__main__":
    rng = np.random.default_rng()

    results = simulate_random_walk(10, rng)

    print(results["steps"])
    print(results["positions"])
    print(results["time_steps"])
    print(results["final_position"])