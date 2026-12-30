"""``λ`` as the name of a variable, and as the forward method of a class."""
import pytest

from tests.conftest import run_phyk, type_errors


@pytest.mark.parametrize("source, expected", [
    ("λ : ℝ = 2.0\ny = 3.0 * λ\n", 6.0),
    ("λ1 = 2.0\nλ_max = 3.0\ny = λ1 * λ_max\n", 6.0),
    ("def decay(λ: ℝ, t: ℝ): ℝ:\n    return exp(-λ * t)\n"
     "y = decay(0.0, 1.0)\n", 1.0),
    ("def λ_of(k: ℝ): ℝ:\n    λ = 2.0 * k\n    return λ\ny = λ_of(4.0)\n",
     8.0),
    ("class Decay(λ: ℝ):\n    def λ(t: ℝ) → ℝ:\n        return t * 2.0\n"
     "d = Decay(3.0)\ny = d(1.5)\n", 3.0),
    ("class Decay(k: ℝ):\n    def  λ (λ: ℝ) → ℝ:\n"
     "        return λ * this.k\nd = Decay(3.0)\ny = d(1.5)\n", 4.5),
    ("λ : ℝ = 2.0\ny = grad(λ**2, λ)\n", 4.0),
])
def test_names(source, expected):
    """Physicists use λ for wavelengths, rates and eigenvalues."""
    assert type_errors(source) == []
    assert float(run_phyk(source)["y"]) == pytest.approx(expected)
