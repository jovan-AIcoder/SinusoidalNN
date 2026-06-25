from sinusoidalnn import SNN
from sinusoidalnn import zeroing_baseline
import numpy as np


def test_build_model():
    snn = SNN(max_modes=10, verbose=0)

    assert snn.max_modes == 10
    assert snn.model is not None


def test_zeroing_baseline():
    y = np.array([1, 2, 3, 4, 5])

    y_zeroed = zeroing_baseline(y)

    assert abs(np.mean(y_zeroed)) < 1e-6


def test_signal_fit():
    t = np.linspace(0, 1, 100)

    y = np.sin(2 * np.pi * 5 * t)

    snn = SNN(
        max_modes=10,
        verbose=0
    )

    snn.fit_signal(
        t,
        y,
        epochs=1
    )

    assert snn.model is not None


def test_return_spectrum():
    t = np.linspace(0, 1, 100)

    y = np.sin(2 * np.pi * 5 * t)

    snn = SNN(
        max_modes=10,
        verbose=0
    )

    snn.fit_signal(
        t,
        y,
        epochs=1
    )

    spec = snn.return_spectrum()

    assert len(spec) > 0


def test_reconstruct_signal():
    snn = SNN(
        max_modes=10,
        verbose=0
    )

    df = snn.reconstruct_signal(
        duration=0.1,
        sample_rate=100
    )

    assert "Time" in df.columns
    assert "Signal" in df.columns