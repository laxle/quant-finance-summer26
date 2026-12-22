
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

rng = np.random.default_rng()

trial_sizes = [1000, 10000, 100000]
theoretical_probability = 1 / 6

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

colors = [
    "#b08f7a",
    "#5b3113",
    "#efbfc2",
    "#a7626b",
    "#cacd7d",
    "#706c3e"
]

mean_errors = []
max_errors = []

for n in trial_sizes:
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

    mean_errors.append(mean_absolute_error)
    max_errors.append(max_absolute_error)

    # calc cumu probabilities
    trial_numbers = np.arange(1, n + 1)
    cumulative_probabilities = np.zeros((6, n))

    for face in range(1, 7):
        cumulative_counts = np.cumsum(rolls == face)

        cumulative_probabilities[face - 1] = (
            cumulative_counts / trial_numbers
        )

    # display results
    print(f"number of trials: {n}")
    print(f"theoretical probability: {theoretical_probability:.5f}")

    for face in range(1, 7):
        print(
            f"face {face}: "
            f"count = {counts[face - 1]}, "
            f"probability = {probabilities[face - 1]:.5f}, "
            f"error = {absolute_errors[face - 1]:.5f}"
        )

    print(f"mean absolute error: {mean_absolute_error:.5f}")
    print(f"max absolute error: {max_absolute_error:.5f}")
    print("-" * 40)

    # plot probability convergence
    plt.figure(figsize=(10, 6))

    for face in range(1, 7):
        plt.plot(
            trial_numbers,
            cumulative_probabilities[face - 1],
            label=f"face {face}",
            color=colors[face - 1]
        )

    plt.axhline(
        y=theoretical_probability,
        color="red",
        linestyle="--",
        label="theoretical probability"
    )

    plt.title(f"Dice Roll Probability Convergence ({n:,} Trials)")
    plt.xlabel("Number of trials")
    plt.ylabel("Probability")
    plt.ylim(0, 1)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / f"dice_convergence_{n}.png",
        dpi=300
    )

    plt.close()

    # plot probability distribution
    plt.figure(figsize=(10, 6))

    plt.bar(
        np.arange(1, 7),
        probabilities,
        color=colors
    )

    plt.axhline(
        y=theoretical_probability,
        color="red",
        linestyle="--",
        label="theoretical probability"
    )

    plt.title(f"Dice Roll Probability Distribution ({n:,} Trials)")
    plt.xlabel("Dice face")
    plt.ylabel("Probability")
    plt.xticks(np.arange(1, 7))
    plt.ylim(0, 0.25)
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / f"dice_distribution_{n}.png",
        dpi=300
    )

    plt.close()


# plot overall error convergence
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

print(f"All graphs saved to: {RESULTS_DIR}")
