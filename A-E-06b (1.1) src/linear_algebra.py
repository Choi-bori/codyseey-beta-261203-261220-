"""행렬 변환과 Power Iteration을 직접 구현한 과제 모듈.

실행하면 단위 원의 변환 결과를 ``outputs/linear_transformations.png``에
저장하고, 변환별 행렬식·면적 비율과 Power Iteration 검증 결과를 출력한다.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np


def unit_circle(samples: int = 720) -> np.ndarray:
    """단위 원 위의 점들을 ``(samples, 2)`` 배열로 반환한다."""
    if samples < 3:
        raise ValueError("samples는 3 이상이어야 합니다.")
    theta = np.linspace(0.0, 2.0 * np.pi, samples, endpoint=False)
    return np.column_stack((np.cos(theta), np.sin(theta)))


def rotation_matrix(angle_degrees: float) -> np.ndarray:
    """반시계 방향 회전 행렬을 반환한다."""
    angle = np.deg2rad(angle_degrees)
    cosine, sine = np.cos(angle), np.sin(angle)
    return np.array([[cosine, -sine], [sine, cosine]], dtype=float)


def build_transformations() -> dict[str, np.ndarray]:
    """과제에서 사용할 회전·스케일링·전단 행렬을 반환한다."""
    return {
        "Rotation (30°)": rotation_matrix(30.0),
        "Scaling S(3, 0.4)": np.array([[3.0, 0.0], [0.0, 0.4]]),
        "Shear Sh(0.8)": np.array([[1.0, 0.8], [0.0, 1.0]]),
    }


def apply_transform(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """행렬을 점들에 적용한다.

    점 배열은 ``(n, 2)``이고, 각 점을 행으로 저장한다. 따라서 열벡터
    기준의 행렬 변환을 위해 ``points @ matrix.T``를 사용한다.
    """
    points = np.asarray(points, dtype=float)
    matrix = np.asarray(matrix, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("points는 (n, 2) 형태여야 합니다.")
    if matrix.shape != (2, 2):
        raise ValueError("matrix는 (2, 2) 형태여야 합니다.")
    return points @ matrix.T


def polygon_area(points: np.ndarray) -> float:
    """Shoelace formula로 닫힌 다각형의 넓이를 계산한다."""
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
        raise ValueError("points는 최소 3개의 2차원 점이어야 합니다.")
    x = points[:, 0]
    y = points[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def estimate_area_ratio(original: np.ndarray, transformed: np.ndarray) -> float:
    """변환 전후 다각형의 실제 넓이 비율을 계산한다."""
    original_area = polygon_area(original)
    if np.isclose(original_area, 0.0):
        raise ValueError("원본 도형의 넓이가 0입니다.")
    return polygon_area(transformed) / original_area


def power_iteration(
    matrix: np.ndarray,
    *,
    tol: float = 1e-10,
    max_iterations: int = 1000,
    initial_vector: np.ndarray | None = None,
) -> tuple[float, np.ndarray, int]:
    """가장 큰 절댓값 고유값과 그 고유벡터를 Power Iteration으로 구한다.

    ``np.linalg.eig``는 이 함수 내부에서 사용하지 않는다. 해당 함수는
    실행 결과 검증 단계에서만 별도로 호출한다.
    """
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("matrix는 정사각행렬이어야 합니다.")
    if tol <= 0 or max_iterations <= 0:
        raise ValueError("tol과 max_iterations는 양수여야 합니다.")

    size = matrix.shape[0]
    vector = (
        np.ones(size, dtype=float)
        if initial_vector is None
        else np.asarray(initial_vector, dtype=float).copy()
    )
    if vector.shape != (size,):
        raise ValueError("initial_vector의 차원이 matrix와 맞지 않습니다.")
    norm = np.linalg.norm(vector)
    if np.isclose(norm, 0.0):
        raise ValueError("initial_vector는 영벡터일 수 없습니다.")
    vector /= norm

    eigenvalue = 0.0
    for iteration in range(1, max_iterations + 1):
        next_vector = matrix @ vector
        next_norm = np.linalg.norm(next_vector)
        if np.isclose(next_norm, 0.0):
            raise ValueError("Power Iteration 중 0 벡터가 발생했습니다.")
        next_vector /= next_norm

        # Rayleigh quotient는 고유값 추정치이며 부호도 보존한다.
        next_eigenvalue = float(next_vector @ matrix @ next_vector)
        residual = np.linalg.norm(matrix @ next_vector - next_eigenvalue * next_vector)
        if residual < tol:
            return next_eigenvalue, next_vector, iteration

        eigenvalue = next_eigenvalue
        vector = next_vector

    return eigenvalue, vector, max_iterations


def compare_power_iteration(matrix: np.ndarray) -> dict[str, float | int | np.ndarray]:
    """Power Iteration 결과를 ``np.linalg.eig``와 비교해 반환한다."""
    estimated_value, estimated_vector, iterations = power_iteration(matrix)
    eigenvalues, eigenvectors = np.linalg.eig(matrix)
    index = int(np.argmax(np.abs(eigenvalues)))
    reference_value = float(np.real(eigenvalues[index]))
    reference_vector = np.real(eigenvectors[:, index])
    reference_vector /= np.linalg.norm(reference_vector)

    eigenvalue_error = abs(estimated_value - reference_value) / abs(reference_value)
    vector_alignment = abs(float(np.dot(estimated_vector, reference_vector)))
    vector_error = np.linalg.norm(
        estimated_vector - np.sign(np.dot(estimated_vector, reference_vector)) * reference_vector
    )
    return {
        "power_value": estimated_value,
        "power_vector": estimated_vector,
        "reference_value": reference_value,
        "reference_vector": reference_vector,
        "eigenvalue_relative_error": eigenvalue_error,
        "eigenvector_alignment": vector_alignment,
        "eigenvector_l2_error": float(vector_error),
        "iterations": iterations,
    }


def plot_transformations(
    points: np.ndarray,
    transformations: dict[str, np.ndarray],
    output_path: str | Path,
) -> None:
    """단위 원과 각 변환 결과를 한 Figure에 저장한다."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path = output_path.parent / ".matplotlib_cache"
    cache_path.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache_path))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, len(transformations), figsize=(15, 4.5), constrained_layout=True)
    axes = np.atleast_1d(axes)
    for axis, (name, matrix) in zip(axes, transformations.items()):
        transformed = apply_transform(points, matrix)
        axis.plot(points[:, 0], points[:, 1], "--", label="original")
        axis.plot(transformed[:, 0], transformed[:, 1], label="transformed")
        axis.axhline(0.0, color="black", linewidth=0.5)
        axis.axvline(0.0, color="black", linewidth=0.5)
        axis.set_title(name)
        axis.set_aspect("equal", adjustable="box")
        axis.grid(alpha=0.3)
        axis.legend()

    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def print_area_checks(points: np.ndarray, transformations: dict[str, np.ndarray]) -> None:
    """변환별 행렬식과 실제 면적 비율 및 상대 오차를 출력한다."""
    for name, matrix in transformations.items():
        transformed = apply_transform(points, matrix)
        determinant = float(np.linalg.det(matrix))
        observed_ratio = estimate_area_ratio(points, transformed)
        relative_error = abs(observed_ratio - abs(determinant)) / abs(determinant)
        print(
            f"[{name}] det = {determinant:.4f}, "
            f"면적비 = {observed_ratio:.4f}, "
            f"오차 = {relative_error:.4%}"
        )


def main() -> None:
    """행렬 변환 시각화와 Power Iteration 검증을 실행한다."""
    points = unit_circle()
    transformations = build_transformations()
    output_path = Path(__file__).resolve().parent.parent / "outputs" / "linear_transformations.png"

    print_area_checks(points, transformations)
    plot_transformations(points, transformations, output_path)
    print(f"그림 저장: {output_path}")

    matrix = np.array([[6.0, 2.0], [2.0, 3.0]])
    result = compare_power_iteration(matrix)
    print("[Power Iteration vs np.linalg.eig]")
    print(f"행렬 A = {matrix.tolist()} (대칭 행렬)")
    print(
        "Power Iteration "
        f"(수렴 {result['iterations']}회, tol=1e-10): "
        f"λ={result['power_value']:.4f}, "
        f"v={np.round(result['power_vector'], 4).tolist()}"
    )
    print(
        "np.linalg.eig: "
        f"λ={result['reference_value']:.4f}, "
        f"v={np.round(result['reference_vector'], 4).tolist()}"
    )
    print(f"고유값 상대 오차: {result['eigenvalue_relative_error']:.4%}")
    print(f"고유벡터 L2 오차: {result['eigenvector_l2_error']:.4%}")


if __name__ == "__main__":
    main()
