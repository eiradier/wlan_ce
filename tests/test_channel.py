import numpy as np
import pytest
from wlanbe import TGaxChannel, pdp, rms_delay_spread, freq_correlation, EhtConfig


def test_pdp_model_b():
    d, p = pdp("B")
    assert abs(p.sum() - 1) < 1e-12
    np.testing.assert_allclose(d * 1e9, np.arange(0, 90, 10))       # 9 taps, rejilla 10 ns
    # sigma_tau nominal 15 ns (TGn 03/940r4); el perfil por clusters da 15.6 ns
    assert abs(rms_delay_spread(d, p) * 1e9 - 15.0) < 1.0


@pytest.mark.parametrize("model,n,dmax,rms", [("D", 18, 390, 50.0), ("E", 18, 730, 100.0)])
def test_pdp_models_d_e(model, n, dmax, rms):
    d, p = pdp(model)
    assert d.size == n and abs(d.max() * 1e9 - dmax) < 1e-6 and abs(p.sum() - 1) < 1e-12
    assert np.allclose((d * 1e9) % 10, 0)                              # rejilla de 10 ns
    assert abs(rms_delay_spread(d, p) * 1e9 - rms) / rms < 0.03          # 50.2 / 99.0 ns


@pytest.mark.parametrize("model", ["D", "E"])
def test_tap_power_and_freq_corr_d_e(model):
    cfg = EhtConfig()
    ch = TGaxChannel(model)
    rng = np.random.default_rng(7)
    rs = [ch.realize(rng) for _ in range(8000)]
    G = np.array([r.gains for r in rs])
    np.testing.assert_allclose(np.mean(abs(G) ** 2, 0), ch.powers, rtol=0.08, atol=2e-3)
    k = cfg.plan["occupied"]
    H = np.array([r.freq_response(k, cfg.df) for r in rs])
    for L in (1, 4, 16, 64):
        emp = np.mean(H[:, L:] * H[:, :-L].conj())
        th = freq_correlation(model, np.array([L * cfg.df]))[0]
        assert abs(emp - th) < 0.03, (model, L, emp, th)


@pytest.mark.parametrize("model,k_db", [("D", 3.0), ("E", 6.0)])
def test_default_k_factor(model, k_db):
    assert TGaxChannel(model, los=True).k_db == k_db


def test_models_pending():
    with pytest.raises(NotImplementedError):
        pdp("F")
    with pytest.raises(NotImplementedError):
        TGaxChannel("B", bw_mhz=80)


def test_tap_statistics_nlos():
    ch = TGaxChannel("B")
    rng = np.random.default_rng(0)
    G = np.array([ch.realize(rng).gains for _ in range(20000)])
    np.testing.assert_allclose(np.mean(abs(G) ** 2, 0), ch.powers, rtol=0.05, atol=1e-3)
    # Rayleigh: E|g|^4 / (E|g|^2)^2 = 2
    k = np.mean(abs(G[:, 0]) ** 4) / np.mean(abs(G[:, 0]) ** 2) ** 2
    assert abs(k - 2) < 0.1


def test_los_k_factor():
    ch = TGaxChannel("B", los=True, k_factor_db=6.0)
    rng = np.random.default_rng(1)
    g0 = np.array([ch.realize(rng).gains[0] for _ in range(40000)])
    P = np.mean(abs(g0) ** 2)
    assert abs(P - ch.powers[0]) / ch.powers[0] < 0.03
    # estimador de momentos de K: K = sqrt(1 - v) / (1 - sqrt(1 - v)), v = var(|g|^2)/E[|g|^2]^2
    v = np.var(abs(g0) ** 2) / P ** 2
    K = np.sqrt(1 - v) / (1 - np.sqrt(1 - v))
    assert abs(10 * np.log10(K) - 6.0) < 0.5


def test_freq_response_matches_impulse_response():
    """La DFT de la respuesta discreta a U*Fs en los tonos = respuesta analitica (exacta)."""
    cfg = EhtConfig()
    r = TGaxChannel("B").realize(np.random.default_rng(2))
    h = r.impulse_response(cfg.fs_sim)
    M = cfg.nfft * cfg.oversampling
    k = cfg.plan["occupied"]
    H_dft = np.fft.fft(h, M)[k % M]
    np.testing.assert_allclose(H_dft, r.freq_response(k, cfg.df), atol=1e-12)


def test_off_grid_rejected():
    r = TGaxChannel("B").realize(np.random.default_rng(3))
    with pytest.raises(ValueError):
        r.impulse_response(20e6)          # 10 ns no es entero a 20 MHz sin sobremuestreo


def test_mean_gain_and_freq_correlation():
    cfg = EhtConfig()
    ch = TGaxChannel("B")
    rng = np.random.default_rng(4)
    k = cfg.plan["occupied"]
    H = np.array([ch.realize(rng).freq_response(k, cfg.df) for _ in range(20000)])
    assert abs(np.mean(abs(H) ** 2) - 1) < 0.02
    lags = np.array([1, 4, 16, 64])
    for L in lags:
        emp = np.mean(H[:, L:] * H[:, :-L].conj())
        th = freq_correlation("B", np.array([L * cfg.df]))[0]
        assert abs(emp - th) < 0.02, (L, emp, th)
