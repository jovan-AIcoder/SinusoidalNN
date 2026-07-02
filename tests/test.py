from sinusoidalnn import SNN
from sinusoidalnn import zeroing_baseline

import numpy as np
import os
import tempfile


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

    history = snn.fit_signal(
        t,
        y,
        epochs=1
    )

    assert history is not None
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
    assert "Frequencies" in spec.columns
    assert "Amplitudes" in spec.columns


def test_reconstruct_signal():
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

    df = snn.reconstruct_signal(
        duration=0.1,
        sample_rate=100
    )

    assert "Time" in df.columns
    assert "Signal" in df.columns
    assert len(df) > 0


def test_signal_value():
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

    value = snn.signal_value([[0.5]])

    assert value.shape == (1, 1)


def test_save_and_load_model():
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

    with tempfile.TemporaryDirectory() as tmpdir:
        model_path = os.path.join(tmpdir, "test_model.h5")

        snn.save_model(model_path)

        assert os.path.exists(model_path)

        loaded = SNN(
            max_modes=10,
            verbose=0
        )

        loaded.load_SNN_model(model_path)

        value = loaded.signal_value([[0.5]])

        assert value.shape == (1, 1)