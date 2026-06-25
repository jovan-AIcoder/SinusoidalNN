from sinusoidalnn import SNN

def test_import():
    snn = SNN(max_modes=10, verbose=0)
    assert snn.max_modes == 10