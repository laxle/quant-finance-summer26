
import numpy as np

rng = np.random.default_rng()

trial_sizes = [1000, 10000, 100000]

for n in trial_sizes:
    # gen random dice rolls
    rolls = rng.integers(1, 7, size=n)

    # count freq of each outcome
    counts = np.bincount(rolls, minlength=7)[1:]

    # calc experimental probabilities
    probabilities = counts / n

    # display results
    print(f"number of trials: {n}")

    for face in range(1, 7):
        print(
            f"face {face}: "
            f"count = {counts[face - 1]}, "
            f"probability = {probabilities[face - 1]:.5f}"
        )

    print("-" * 40)
