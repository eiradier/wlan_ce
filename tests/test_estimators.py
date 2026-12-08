"""Estimadores clasicos a 20 MHz: identidades y contraste con resultados teoricos."""
import numpy as np
import pytest
from wlanbe import EhtConfig, TGaxChannel, ltf_noise_var
from wlanbe import estimators as E

CFG = EhtConfig()
K_ = CFG.ltf_tones                     # 242 tonos (LTF 4x)
DF = CFG.df


def _ls_draws(n, snr_db, seed, model="B"):
    """Realizaciones en frecuencia: H y H_LS = H + Z con Z ~ CN(0, s2). Equivalente exacto a la cadena
    temporal (test_link.test_noiseless_y_equals_hx y test_snr_per_tone) y mucho mas rapido."""
    rng = np.random.default_rng(seed)
    ch = TGaxChannel(model)
    s2 = ltf_noise_var(CFG, snr_db)
    H = np.array([ch.realize(rng).freq_response(K_, DF) for _ in range(n)])
    Z = np.sqrt(s2 / 2) * (rng.standard_normal(H.shape) + 1j * rng.standard_normal(H.shape))
    return H, H + Z, s2


def test_identities_without_truncation():
    rng = np.random.default_rng(0)
    h = rng.standard_normal(242) + 1j * rng.standard_normal(242)
    np.testing.assert_allclose(E.dft_truncation(h, K_, 256, 256), h, atol=1e-12)
    np.testing.assert_allclose(E.dct_full(h, 242), h, atol=1e-12)
    np.testing.assert_allclose(E.dct_blocks(h, 8, 8), h, atol=1e-12)
    w = np.zeros(9); w[4] = 1
    np.testing.assert_allclose(E.wiener_fir(h, w), h)


def test_ls_average():
    Y = np.array([[1 + 1j, 2], [3 - 1j, -2]]); X = np.array([[1, 1], [-1, -1]])
    np.testing.assert_allclose(E.ls(Y, X), [(1 + 1j - 3 + 1j) / 2, 2])


def test_freq_cov_matches_channel_module():
    from wlanbe import freq_correlation
    d, p = E.design_pdp("ideal")
    R = E.freq_cov(np.array([5]), np.array([0]), DF, d, p)[0, 0]
    assert abs(R - freq_correlation("B", np.array([5 * DF]))[0]) < 1e-12


def test_dct_blocks_count_matches_cost_model():
    import cost as C
    for N in (56, 242):
        assert int(np.ceil(N / 8)) + 1 == C.n_dct_blocks(N)


@pytest.mark.parametrize("snr", [0.0, 20.0, 40.0])
def test_lmmse_ideal_matches_theory(snr):
    H, Hls, s2 = _ls_draws(4000, snr, int(snr))
    W = E.lmmse_matrix(K_, DF, s2, "ideal")
    sim = E.nmse(Hls @ W.T, H)
    th = E.lmmse_theoretical_nmse(K_, DF, s2)
    assert abs(10 * np.log10(sim / th)) < 0.25, (sim, th)


@pytest.mark.parametrize("snr", [10.0, 30.0])
def test_wiener_fir_interior_matches_theory(snr):
    H, Hls, s2 = _ls_draws(4000, snr, 100 + int(snr))
    for kind in ("ideal", "robust"):
        w = E.wiener_fir_coeffs(9, DF, s2, kind)
        Hh = np.array([E.wiener_fir(r, w) for r in Hls])
        # interior y lejos del hueco DC (los 242 se tratan como contiguos)
        sl = np.r_[10:110, 132:232]
        sim = np.mean(abs(Hh[:, sl] - H[:, sl]) ** 2) / np.mean(abs(H[:, sl]) ** 2)
        th = E.wiener_fir_theoretical_mse(w, DF, s2)
        assert abs(10 * np.log10(sim / th)) < 0.25, (kind, sim, th)


def test_ordering_at_20db():
    """LMMSE ideal es el estimador lineal optimo: ninguno lo mejora. Todos mejoran a LS a 20 dB salvo la
    truncacion DFT, que tiene suelo por fuga (ver test_dft_floor)."""
    H, Hls, s2 = _ls_draws(1500, 20.0, 7)
    W = E.lmmse_matrix(K_, DF, s2, "ideal")
    Wr = E.lmmse_matrix(K_, DF, s2, "robust")
    w = E.wiener_fir_coeffs(9, DF, s2)
    L = E.dct_default_L(242, DF)
    res = dict(
        ls=E.nmse(Hls, H),
        lmmse=E.nmse(Hls @ W.T, H),
        lmmse_r=E.nmse(Hls @ Wr.T, H),
        wiener=E.nmse(np.array([E.wiener_fir(r, w) for r in Hls]), H),
        dft=E.nmse(np.array([E.dft_truncation(r, K_, 256, 16, 4) for r in Hls]), H),
        dct=E.nmse(np.array([E.dct_full(r, L) for r in Hls]), H),
        dctb=E.nmse(np.array([E.dct_blocks(r) for r in Hls]), H),
    )
    for k, v in res.items():
        assert v >= res["lmmse"] * 0.97, (k, res)
        if k not in ("ls", "dft"):
            assert v < res["ls"], (k, res)


def test_dft_floor():
    """Truncacion DFT L=16 en TGax B: mejora a LS a baja SNR, suelo de fuga a alta SNR; conservar
    4 precursores baja el suelo. Suelos esperados (500 realizaciones): ~-13.5 dB (pre=0), ~-18.7 dB (pre=4)."""
    H, Hls, s2 = _ls_draws(500, 5.0, 11)
    f = lambda X, pre: E.nmse(np.array([E.dft_truncation(r, K_, 256, 16, pre) for r in X]), H)
    assert f(Hls, 4) < E.nmse(Hls, H) / 2
    fl0, fl4 = 10 * np.log10(f(H, 0)), 10 * np.log10(f(H, 4))
    assert -15 < fl0 < -12 and -20.5 < fl4 < -17 and fl4 < fl0 - 3
    np.testing.assert_allclose(E.dft_truncation(H[0], K_, 256, 256, 0), H[0], atol=1e-12)


def test_lmmse_interpolates_2x():
    """LTF 2x: LMMSE estima directamente los 242 tonos desde 122 tonos pares; sin ruido -> error pequeno."""
    from wlanbe import ltf_tones
    k2 = ltf_tones(20, 2)
    rng = np.random.default_rng(3)
    r = TGaxChannel("B").realize(rng)
    W = E.lmmse_matrix(k2, DF, 1e-6, "ideal", tones_out=K_)
    Hh = W @ r.freq_response(k2, DF)
    assert E.nmse(Hh, r.freq_response(K_, DF)) < 1e-4
    Hi = E.interpolate_linear(r.freq_response(k2, DF), k2, K_)
    assert E.nmse(Hi, r.freq_response(K_, DF)) < 1e-2


@pytest.mark.parametrize("snr", [0.0, 20.0, 40.0])
def test_noise_var_diff2_unbiased(snr):
    H, Hls, s2 = _ls_draws(1000, snr, 50 + int(snr))
    est = np.array([E.noise_var_diff2(r, K_) for r in Hls])
    assert abs(10 * np.log10(np.mean(est) / s2)) < 0.05
    assert np.std(10 * np.log10(est / s2)) < 0.6


def test_noise_var_diff2_skips_dc_gap():
    """Una discontinuidad entre los tonos -2 y 2 no debe contar (no son contiguos)."""
    h = np.where(K_ < 0, 1.0, -1.0).astype(complex)
    assert E.noise_var_diff2(h, K_) == 0


def test_coeff_table_selects_nearest():
    t = E.CoeffTable(lambda s2: s2, [0, 10, 20, 30], ref_noise_var_at_0db=2.0)
    assert t.select(2.0 * 10 ** -1.2) == pytest.approx(2.0 * 10 ** -1.0)   # 12 dB -> 10 dB
    assert t.select(2.0 * 10 ** -5) == pytest.approx(2.0 * 10 ** -3.0)     # 50 dB -> 30 dB


def test_dct_blocks_n_blocks():
    rng = np.random.default_rng(9)
    h = rng.standard_normal(242) + 0j
    np.testing.assert_allclose(E.dct_blocks(h, 8, 8, n_blocks=62), h, atol=1e-12)
    with pytest.raises(ValueError):
        E.dct_blocks(h, 8, 2, n_blocks=20)


def test_robust_design_margin():
    """Con tau_min = -50 ns, la sigma^2 verdadera es la mejor eleccion de diseno (como predice la teoria);
    con tau_min = 0 no lo es (borde del PDP en el camino principal)."""
    H, Hls, s2 = _ls_draws(1500, 10.0, 21)
    f = lambda v, tmin: E.nmse(Hls @ E.lmmse_matrix(K_, DF, v, "robust", tau_min=tmin).T, H)
    assert f(s2, -50e-9) <= f(s2 / 10, -50e-9) and f(s2, -50e-9) <= f(s2 / 100, -50e-9)
    assert f(s2, 0.0) > f(s2 / 10, 0.0)
    assert f(s2, -50e-9) < f(s2, 0.0)


@pytest.mark.parametrize("snr,L", [(10.0, 8), (30.0, 16), (40.0, 31)])
def test_dct_analytic_nmse_matches_simulation(snr, L):
    """La formula cerrada (con R verdadera) predice el NMSE simulado de la DCT."""
    H, Hls, s2 = _ls_draws(3000, snr, 300 + L)
    e = E.dct_coeff_energy(K_, DF, "ideal")
    d, p = E.design_pdp("ideal"); trR = np.real(np.trace(E.freq_cov(K_, K_, DF, d, p)))
    th = (trR - e[:L].sum() + s2 * L) / trR
    sim = E.nmse(np.array([E.dct_full(h, L) for h in Hls]), H)
    assert abs(10 * np.log10(sim / th)) < 0.25, (sim, th)
    # la forma general da lo mismo (P es una proyeccion)
    P = E.linear_estimator_matrix(lambda h: E.dct_full(h, L), 242)
    assert abs(E.linear_estimator_nmse(P, E.freq_cov(K_, K_, DF, d, p), s2) - th) < 1e-9


@pytest.mark.parametrize("snr,L", [(15.0, 1), (35.0, 2)])
def test_dct_blocks_analytic_nmse_matches_simulation(snr, L):
    H, Hls, s2 = _ls_draws(3000, snr, 400 + L)
    d, p = E.design_pdp("ideal")
    P = E.linear_estimator_matrix(lambda h: E.dct_blocks(h, 8, L), 242)
    th = E.linear_estimator_nmse(P, E.freq_cov(K_, K_, DF, d, p), s2)
    sim = E.nmse(Hls @ P.T, H)
    assert abs(10 * np.log10(sim / th)) < 0.25, (sim, th)


def test_dct_best_L_rule():
    e = np.array([10.0, 1.0, 0.1, 0.01])
    assert E.dct_best_L(e, 0.5) == 2 and E.dct_best_L(e, 0.05) == 3 and E.dct_best_L(e, 100) == 1


@pytest.mark.parametrize("snr", [0.0, 20.0, 40.0])
def test_dct_sure_close_to_oracle(snr):
    """SURE por paquete (sin modelo de canal) a <= 1.2 dB de la mejor L fija para esa SNR (oraculo)."""
    H, Hls, s2 = _ls_draws(1500, snr, 500 + int(snr))
    sure = E.nmse(np.array([E.dct_full(h, E.dct_sure_L(h, E.noise_var_diff2(h, K_), 32)) for h in Hls]), H)
    best = min(E.nmse(np.array([E.dct_full(h, L) for h in Hls]), H) for L in (3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32))
    assert 10 * np.log10(sure / best) < 1.2


def test_dct_blocks_sure_choice():
    for snr, L in ((5.0, 1), (40.0, 2)):
        H, Hls, s2 = _ls_draws(200, snr, 600 + int(snr))
        Ls = [E.dct_blocks_sure_L(h, E.noise_var_diff2(h, K_), 8, (1, 2, 3)) for h in Hls]
        assert np.mean(np.array(Ls) == L) > 0.9, (snr, np.bincount(Ls))


@pytest.mark.parametrize("model,snr", [("D", 40.0), ("E", 40.0), ("E", 20.0)])
def test_noise_var_diff2_bias_matches_theory(model, snr):
    """Sesgo de sigma^2 por la curvatura del canal: E|d|^2/6 = s2 + (6 - 8 Re r1 + 2 Re r2)/6.
    E a 40 dB: +0.78 dB (D: +0.05 dB)."""
    from wlanbe import freq_correlation
    H, Hls, s2 = _ls_draws(2000, snr, 700 + int(snr), model=model)
    r1, r2 = freq_correlation(model, np.array([DF, 2 * DF]))
    th = 10 * np.log10(1 + (6 - 8 * r1.real + 2 * r2.real) / 6 / s2)
    sim = 10 * np.log10(np.mean([E.noise_var_diff2(h, K_) for h in Hls]) / s2)
    assert abs(sim - th) < 0.1, (sim, th)
