"""Compare three PD gain settings and save their response curves."""

from pathlib import Path

from lessons.lesson_01_pd_control.pd_control import (
    PDGains,
    plot_experiments,
    simulate,
    summarize,
)


EXPERIMENTS = (
    ("low damping: Kp=25, Kd=0", PDGains(kp=25.0, kd=0.0)),
    ("baseline: Kp=25, Kd=5", PDGains(kp=25.0, kd=5.0)),
    ("high P: Kp=100, Kd=5", PDGains(kp=100.0, kd=5.0)),
)


def main() -> None:
    trajectories = []
    for label, gains in EXPERIMENTS:
        samples = simulate(gains=gains)
        trajectories.append((label, samples))
        print(label)
        print(summarize(samples))
        print()

    output_path = Path("outputs/lesson_01_pd_comparison.png")
    plot_experiments(trajectories, output_path)
    print(f"Comparison plot saved to: {output_path}")


if __name__ == "__main__":
    main()
