"""80 y 320 MHz: plan de tonos, canal con espaciado de taps reducido, enlace y estimadores."""
import numpy as np
import pytest

from wlanbe import (EhtConfig, TGaxChannel, tone_plan, build_packet, receive_packet, add_awgn,
                    ltf_noise_var, qam_mod, pdp, freq_correlation, Realization)
from wlanbe.channel import TAP_EXPANSION, _cluster_taps, MODELS
from wlanbe import estimators as E
from wlanbe.benchmark import EstimatorSet

BWS = (80, 320)


@pytest.mark.parametrize("bw,n_occ,n_pil,lo,hi", [(80, 996, 16, -500, 500), (320, 3984, 64, -2036, 2036)])
def test_tone_plan(bw, n_occ, n_pil, lo, hi):
    p = tone_plan(bw)
    occ, pil, dat = p["occupied"], p["pilots"], p["data"]
    assert occ.size == n_occ and pil.size == n_pil and dat.size == n_occ - n_pil
    assert occ.min() == lo and occ.max() == hi and np.all(np.diff(occ) > 0)
    np.testing.assert_array_equal(np.sort(-occ), occ)            # simetrico
    assert np.all(np.isin(pil, occ))
    N = p["nfft"]
    assert (occ.min() + N // 2, N // 2 - 1 - occ.max()) == (12, 11)   # guardas
    assert not np.any(np.isin(np.arange(-2, 3), occ))            # DC


def test_320_segments():
    occ = tone_plan(320)["occupied"]
    gaps = occ[1:][np.diff(occ) > 1], occ[:-1][np.diff(occ) > 1]
    # huecos: DC de cada RU996 (5 nulos), entre segmentos (5 nulos) y el DC del canal (-11..11)
    assert sorted(set(np.diff(occ)[np.diff(occ) > 1])) == [6, 24]
    assert not np.any(np.isin(np.arange(-11, 12), occ))


def test_tap_interpolation_rule():
    """Regla TGac: k-1 taps cada 10/k ns tras cada tap TGn del cluster, potencia lineal en dB."""
    d, p = _cluster_taps(np.array([0, 10, 40]), [0.0, -4.0, -10.0], 2)
    np.testing.assert_allclose(d, [0, 5, 10, 15, 40])
    np.testing.assert_allclose(p, [0, -2, -4, -5, -10])
    d1, p1 = _cluster_taps(*MODELS["B"]["clusters"][0], 1)
    np.testing.assert_allclose(d1, MODELS["B"]["clusters"][0][0])


@pytest.mark.parametrize("bw", BWS)
@pytest.mark.parametrize("model", "BDE")
def test_pdp_grid_and_power(bw, model):
    d, p = pdp(model, bw)
    step = 10e-9 / TAP_EXPANSION[bw]
    np.testing.assert_allclose(d / step, np.round(d / step), atol=1e-6)
    assert abs(p.sum() - 1) < 1e-12
    cfg = EhtConfig(bw_mhz=bw)
    Realization(d, np.ones(d.size)).impulse_response(cfg.fs_sim)   # retardos enteros a U*Fs (U=5)


@pytest.mark.parametrize("model", "BDE")
def test_channel_stats_80(model):
    rng = np.random.default_rng(1)
    cfg = EhtConfig(bw_mhz=80)
    k = cfg.plan["occupied"]
    ch = TGaxChannel(model, bw_mhz=80)
    H = np.array([ch.realize(rng).freq_response(k, cfg.df) for _ in range(3000)])
    assert abs(np.mean(abs(H) ** 2) - 1) < 0.03
    lags = np.array([0, 10, 50, 200])
    emp = np.array([np.mean(H[:, L:] * H[:, :H.shape[1] - L].conj()) for L in lags])
    assert np.max(abs(emp - freq_correlation(model, lags * cfg.df, 80))) < 0.05


@pytest.mark.parametrize("bw", BWS)
def test_y_equals_hx(bw):
    rng = np.random.default_rng(2)
    cfg = EhtConfig(bw_mhz=bw)
    r = TGaxChannel("E", bw_mhz=bw).realize(rng)
    d = qam_mod(rng.integers(0, 4096, (2, cfg.plan["data"].size)), 4096)
    pk = build_packet(cfg, d)
    Yl, Yd = receive_packet(r.apply(pk.waveform, cfg.fs_sim), cfg, 2)
    H = r.freq_response(cfg.plan["occupied"], cfg.df)
    assert np.max(abs(Yd - H * pk.data)) < 1e-10
    assert np.max(abs(Yl[0] - r.freq_response(cfg.ltf_tones, cfg.df) * pk.ltf[0])) < 1e-10


@pytest.mark.parametrize("bw", BWS)
def test_noise_per_tone(bw):
    rng = np.random.default_rng(3)
    cfg = EhtConfig(bw_mhz=bw)
    flat = Realization(np.array([0.0]), np.array([1.0]))
    e_d, e_l = [], []
    for _ in range(20):
        pk = build_packet(cfg, qam_mod(rng.integers(0, 16, (1, cfg.plan["data"].size)), 16))
        Yl, Yd = receive_packet(add_awgn(flat.apply(pk.waveform, cfg.fs_sim), cfg, 20.0, rng), cfg, 1)
        e_d.append(np.mean(abs(Yd - pk.data) ** 2)); e_l.append(np.mean(abs(Yl - pk.ltf) ** 2))
    assert abs(10 * np.log10(np.mean(e_d) * 100)) < 0.1
    assert abs(10 * np.log10(np.mean(e_l) / ltf_noise_var(cfg, 20.0))) < 0.1


def test_freq_cov_matches_definition():
    k = np.array([-3, 0, 5, 9]); d, p = pdp("D", 80)
    R = E.freq_cov(k, k[:3], 78125.0, d, p)
    ref = np.array([[np.sum(p * np.exp(-2j * np.pi * (a - b) * 78125.0 * d)) for b in k[:3]] for a in k])
    np.testing.assert_allclose(R, ref, atol=1e-12)


def test_robust_design_no_alias_320():
    """El PDP robusto escalado con el ancho de banda no tiene replicas de correlacion dentro de 320 MHz."""
    d, p = E.design_pdp("robust", bw_mhz=320)
    df = 78125.0 * np.arange(1, 4096)
    r = np.abs(np.exp(-2j * np.pi * np.outer(df, d)) @ p)
    assert r[df > 20e6].max() < 0.05


def test_lmmse_eig_equals_matrix():
    cfg = EhtConfig(bw_mhz=80)
    k, s2 = cfg.ltf_tones, 1e-2
    W = E.lmmse_matrix(k, cfg.df, s2, "robust", bw_mhz=80)
    L = E.LmmseEig(k, cfg.df, "robust", bw_mhz=80)
    h = np.random.default_rng(4).standard_normal(k.size) + 0j
    np.testing.assert_allclose(L.apply(h, L.gains(s2)), W @ h, atol=1e-8)


@pytest.mark.parametrize("bw,names", [
    (80, ["DFT L=64 (pre=16)", "DFT L=128 (pre=16)", "DCT L=63", "DCT L=125"]),
    (320, ["DFT L=256 (pre=64)", "DFT L=512 (pre=64)", "DCT L=63 x4 seg.", "DCT L=125 x4 seg.",
           "Wiener FIR K=9 x4 seg.", "DCT bloques B=8 L=2 x4 seg."]),
])
def test_estimator_set_scaling(bw, names):
    es = EstimatorSet(EhtConfig(bw_mhz=bw))
    est = es(1e-3)
    assert all(n in est for n in names), list(est)
    h = np.ones(es.k.size, complex)
    for n, (f, _) in est.items():
        assert f(h, 1e-3).shape == h.shape, n


def test_per_segment_cost():
    import cost as C
    c80 = C.dct_full(80, L=125)
    c = C.per_segment(c80, 4, 320)
    assert c.rmults == 4 * c80.rmults and c.n_tones == 3984 and c.mem_words == c80.mem_words
