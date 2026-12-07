"""수치 미분과 Gradient 시각화 구현.

실행하면 중심차분법 오차를 출력하고, 원형 함수의 등고선과 Gradient
화살표를 ``outputs/calculus_gradient.png``에 저장한다.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable

import numpy as np


def circle_function(x: np.ndarray | float, y: np.ndarray | float) -> np.ndarray:
    """원형 함수 ``f(x, y) = x² + y²``를 계산한다."""
    return np.asarray(x) ** 2 + np.asarray(y) ** 2


def central_difference(function: Callable[[float], float], x: float, step: float = 1e-5) -> float:
    """중심차분법으로 1변수 함수의 미분값을 근사한다."""
    if step <= 0:
        raise ValueError("step은 양수여야 합니다.")
    return float((function(x + step) - function(x - step)) / (2.0 * step))


def derivative_of_square(x: float) -> float:
    """``f(x)=x²``의 해석 미분값을 반환한다."""
    return 2.0 * x


def circle_gradient(x: np.ndarray | float, y: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    """원형 함수의 Gradient ``(∂f/∂x, ∂f/∂y) = (2x, 2y)``를 계산한다."""
    return 2.0 * np.asarray(x), 2.0 * np.asarray(y)


def plot_gradient(output_path: str | Path) -> None:
    """원형 함수 등고선 위에 Gradient 화살표를 그려 저장한다."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path = output_path.parent / ".matplotlib_cache"
    cache_path.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache_path))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    axis_values = np.linspace(-2.0, 2.0, 300)
    grid_x, grid_y = np.meshgrid(axis_values, axis_values)
    values = circle_function(grid_x, grid_y)
    sample_values = np.linspace(-1.6, 1.6, 9)
    sample_x, sample_y = np.meshgrid(sample_values, sample_values)
    gradient_x, gradient_y = circle_gradient(sample_x, sample_y)

    figure, axis = plt.subplots(figsize=(6, 6), constrained_layout=True)
    axis.contour(grid_x, grid_y, values, levels=10)
    axis.quiver(sample_x, sample_y, gradient_x, gradient_y, color="tab:red")
    axis.set_title("Gradient of f(x, y) = x² + y²")
    axis.set_xlabel("x")
    axis.set_ylabel("y")
    axis.set_aspect("equal", adjustable="box")
    axis.grid(alpha=0.3)
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def main() -> None:
    """수치 미분 검증과 Gradient 그림 생성을 실행한다."""
    x = 3.0
    numerical = central_difference(lambda value: value**2, x)
    analytic = derivative_of_square(x)
    absolute_error = abs(numerical - analytic)
    print(f"수치 미분: {numerical:.10f}")
    print(f"해석 미분: {analytic:.10f}")
    print(f"절대 오차: {absolute_error:.4e}")

    output_path = Path(__file__).resolve().parent.parent / "outputs" / "calculus_gradient.png"
    plot_gradient(output_path)
    print(f"그림 저장: {output_path}")


if __name__ == "__main__":
    main()
