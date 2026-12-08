"""Conjunto congelado de estimadores y metrica de perdida de SNR (src/wlanbe/benchmark.py)."""
import numpy as np
import pytest

from wlanbe import EhtConfig, TGaxChannel, qam_mod, evm_db
from wlanbe.benchmark import EstimatorSet, evm_zf_expected_db, required_snr, EVM_TARGET_DB, MCS_QAM


def test_estimator_set_20mhz():
    es = EstimatorSet(EhtConfig())
    est = es(1e-3)
    assert list(est) == ["LS", "LMMSE ideal", "LMMSE robusto", "Wiener FIR K=9", "DFT L=16 (pre=4)",
                         "DFT L=32 (pre=4)", "DCT L=16", "DCT L=31", "DCT bloques B=8 L=2"]
    h = np.ones(242, complex)
    for n, (f, c) in est.items():
        assert f(h, 1e-3).shape == (242,), n
    assert est["LS"][1].rmults == 0 and est["DCT bloques B=8 L=2"][1].rmults == 1088


def test_evm_expected_matches_simulation():
    """El EVM esperado coincide con el EVM de simbolos QAM simulados con la misma H, H_hat y ruido."""
    rng = np.random.default_rng(5)
    H = TGaxChannel("D").realize(rng).freq_response(np.arange(-117, 117), 78125.0)
    H_hat = H * (1 + 0.03 * (rng.standard_normal(H.size) + 1j * rng.standard_normal(H.size)))
    s2 = 10 ** (-30 / 10)
    X = qam_mod(rng.integers(0, 1024, (4000, H.size)), 1024)
    N = np.sqrt(s2 / 2) * (rng.standard_normal(X.shape) + 1j * rng.standard_normal(X.shape))
    sim = evm_db((H * X + N) / H_hat, X)
    assert abs(sim - evm_zf_expected_db(H, H_hat, s2)) < 0.05


def test_evm_perfect_csi_flat():
    assert abs(evm_zf_expected_db(np.ones(10), np.ones(10), 1e-3) + 30) < 1e-12


def test_required_snr():
    snr = np.arange(0, 41, 1.0)
    evm = -snr + 2.0                         # EVM = 2 - SNR (dB)
    assert required_snr(snr, evm, -32) == pytest.approx(34.0)
    assert required_snr(snr, evm, -32.5) == pytest.approx(34.5)
    assert np.isnan(required_snr(snr, np.maximum(evm, -20), -27))   # suelo por encima del objetivo
    assert required_snr(snr, evm, 5) == 0.0


def test_mcs_tables():
    assert set(EVM_TARGET_DB) == set(MCS_QAM) == {7, 9, 11, 13}
    assert all(np.diff([EVM_TARGET_DB[m] for m in sorted(EVM_TARGET_DB)]) < 0)
