"""Vanilla GD와 Momentum 최적화 구현.

원형 함수 ``x² + y²``와 타원형 함수 ``x² + 10y²``에서 두 옵티마이저의
수렴 경로와 원점까지의 거리를 비교하고, 결과를 PNG로 저장한다.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable

import numpy as np


Array = np.ndarray
Function = Callable[[Array], float]
Gradient = Callable[[Array], Array]


def circle_function(point: Array) -> float:
    """원형 함수 ``f(x, y) = x² + y²``를 계산한다."""
    point = np.asarray(point, dtype=float)
    return float(np.sum(point**2))


def circle_gradient(point: Array) -> Array:
    """원형 함수의 Gradient를 계산한다."""
    return 2.0 * np.asarray(point, dtype=float)


def ellipse_function(point: Array) -> float:
    """타원형 함수 ``f(x, y) = x² + 10y²``를 계산한다."""
    x, y = np.asarray(point, dtype=float)
    return float(x**2 + 10.0 * y**2)


def ellipse_gradient(point: Array) -> Array:
    """타원형 함수의 Gradient를 계산한다."""
    x, y = np.asarray(point, dtype=float)
    return np.array([2.0 * x, 20.0 * y])


def vanilla_gd(
    function: Function,
    gradient: Gradient,
    initial_point: Array,
    learning_rate: float,
    steps: int,
) -> tuple[Array, Array]:
    """Vanilla Gradient Descent를 실행해 경로와 함수값을 반환한다."""
    if learning_rate <= 0 or steps <= 0:
        raise ValueError("learning_rate와 steps는 양수여야 합니다.")
    point = np.asarray(initial_point, dtype=float).copy()
    path = [point.copy()]
    for _ in range(steps):
        point = point - learning_rate * gradient(point)
        path.append(point.copy())
    path_array = np.asarray(path)
    values = function_values(path_array, function)
    return path_array, values


def momentum_optimizer(
    function: Function,
    gradient: Gradient,
    initial_point: Array,
    learning_rate: float,
    momentum: float,
    steps: int,
) -> tuple[Array, Array]:
    """Momentum 최적화를 실행해 경로와 함수값을 반환한다."""
    if learning_rate <= 0 or steps <= 0:
        raise ValueError("learning_rate와 steps는 양수여야 합니다.")
    if not 0 <= momentum < 1:
        raise ValueError("momentum은 0 이상 1 미만이어야 합니다.")
    point = np.asarray(initial_point, dtype=float).copy()
    velocity = np.zeros_like(point)
    path = [point.copy()]
    for _ in range(steps):
        velocity = momentum * velocity + gradient(point)
        point = point - learning_rate * velocity
        path.append(point.copy())
    path_array = np.asarray(path)
    values = function_values(path_array, function)
    return path_array, values


def function_values(path: Array, function: Function) -> Array:
    """경로의 각 점에서 함수값을 계산한다."""
    return np.asarray([function(point) for point in path], dtype=float)


def distances_to_origin(path: Array) -> Array:
    """각 반복 지점의 원점까지 L2 거리를 계산한다."""
    return np.linalg.norm(path, axis=1)


def run_comparison(
    function: Function,
    gradient: Gradient,
    initial_point: Array,
    learning_rate: float,
    momentum: float = 0.9,
    steps: int = 100,
) -> dict[str, Array]:
    """두 옵티마이저를 같은 조건에서 실행해 결과를 반환한다."""
    vanilla_path, _ = vanilla_gd(function, gradient, initial_point, learning_rate, steps)
    momentum_path, _ = momentum_optimizer(
        function, gradient, initial_point, learning_rate, momentum, steps
    )
    return {
        "vanilla_path": vanilla_path,
        "momentum_path": momentum_path,
        "vanilla_values": function_values(vanilla_path, function),
        "momentum_values": function_values(momentum_path, function),
        "vanilla_distances": distances_to_origin(vanilla_path),
        "momentum_distances": distances_to_origin(momentum_path),
    }


def plot_comparisons(results: dict[str, dict[str, Array]], output_path: str | Path) -> None:
    """두 함수의 경로와 원점까지 거리 그래프를 저장한다."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path = output_path.parent / ".matplotlib_cache"
    cache_path.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache_path))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
    functions = {
        "circle": (circle_function, "f(x, y) = x² + y²"),
        "ellipse": (ellipse_function, "f(x, y) = x² + 10y²"),
    }
    for column, (name, (function, title)) in enumerate(functions.items()):
        result = results[name]
        vanilla_path = result["vanilla_path"]
        momentum_path = result["momentum_path"]
        axis = axes[0, column]
        axis.plot(vanilla_path[:, 0], vanilla_path[:, 1], label="Vanilla GD")
        axis.plot(momentum_path[:, 0], momentum_path[:, 1], label="Momentum")
        axis.scatter([0], [0], color="black", marker="x", label="origin")
        axis.set_title(f"{title}: path")
        axis.set_xlabel("x")
        axis.set_ylabel("y")
        axis.grid(alpha=0.3)
        axis.legend()
        axis.set_aspect("equal", adjustable="box")

        axis = axes[1, column]
        axis.plot(result["vanilla_distances"], label="Vanilla GD")
        axis.plot(result["momentum_distances"], label="Momentum")
        axis.set_title(f"{title}: distance to origin")
        axis.set_xlabel("iteration")
        axis.set_ylabel("L2 distance")
        axis.grid(alpha=0.3)
        axis.legend()

    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def print_summary(name: str, result: dict[str, Array]) -> None:
    """옵티마이저별 최종 거리와 함수값을 출력한다."""
    print(f"[{name}]")
    print(
        f"Vanilla GD: 원점까지 거리 {result['vanilla_distances'][-1]:.4f}, "
        f"함수값 {result['vanilla_values'][-1]:.6f}"
    )
    print(
        f"Momentum: 원점까지 거리 {result['momentum_distances'][-1]:.4f}, "
        f"함수값 {result['momentum_values'][-1]:.6f}"
    )


def main() -> None:
    """원형·타원형 함수의 최적화 비교를 실행한다."""
    initial_point = np.array([5.0, 5.0])
    results = {
        "circle": run_comparison(
            circle_function, circle_gradient, initial_point, learning_rate=0.1
        ),
        "ellipse": run_comparison(
            ellipse_function, ellipse_gradient, initial_point, learning_rate=0.02
        ),
    }
    print_summary("원형 함수", results["circle"])
    print_summary("타원형 함수", results["ellipse"])

    output_path = Path(__file__).resolve().parent.parent / "outputs" / "optimizer_paths.png"
    plot_comparisons(results, output_path)
    print(f"그림 저장: {output_path}")


if __name__ == "__main__":
    main()
