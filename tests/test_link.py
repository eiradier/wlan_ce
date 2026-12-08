"""Cadena completa OFDM + TGax B + AWGN a 20 MHz."""
import numpy as np
import pytest
from wlanbe import (EhtConfig, TGaxChannel, Realization, build_packet, receive_packet, add_awgn,
                    ltf_noise_var, qam_mod, evm_db)


def _run(cfg, real, n_sym, rng, snr_db=None, M=256):
    d = qam_mod(rng.integers(0, M, (n_sym, cfg.plan["data"].size)), M)
    pk = build_packet(cfg, d)
    y = real.apply(pk.waveform, cfg.fs_sim)
    if snr_db is not None:
        y = add_awgn(y, cfg, snr_db, rng)
    Yl, Yd = receive_packet(y, cfg, n_sym)
    return pk, Yl, Yd


@pytest.mark.parametrize("cfg", [EhtConfig(), EhtConfig(ltf_type=2), EhtConfig(gi_us=3.2)])
def test_noiseless_y_equals_hx(cfg):
    """Sin ruido y con retardo < GI: Y_k = H_k X_k exacto en LTF y datos."""
    rng = np.random.default_rng(0)
    r = TGaxChannel("B").realize(rng)
    pk, Yl, Yd = _run(cfg, r, 4, rng)
    df = cfg.df
    np.testing.assert_allclose(Yl, r.freq_response(cfg.ltf_tones, df) * pk.ltf, atol=1e-12)
    np.testing.assert_allclose(Yd, r.freq_response(cfg.plan["occupied"], df) * pk.data, atol=1e-12)


@pytest.mark.parametrize("model", ["D", "E"])
def test_noiseless_y_equals_hx_d_e(model):
    """Modelo E: 730 ns < GI 0.8 us -> sin ISI; Y = H X exacto tambien en D/E."""
    cfg = EhtConfig()
    rng = np.random.default_rng(3)
    r = TGaxChannel(model).realize(rng)
    pk, Yl, Yd = _run(cfg, r, 3, rng)
    np.testing.assert_allclose(Yd, r.freq_response(cfg.plan["occupied"], cfg.df) * pk.data, atol=1e-12)


def test_isi_when_delay_exceeds_gi():
    """Control negativo: un eco a 1.0 us (> GI 0.8 us) rompe Y = H X."""
    cfg = EhtConfig()
    rng = np.random.default_rng(1)
    r = Realization(np.array([0.0, 1.0e-6]), np.array([1.0, 0.5]))
    pk, Yl, Yd = _run(cfg, r, 3, rng)
    err = Yd - r.freq_response(cfg.plan["occupied"], cfg.df) * pk.data
    assert np.mean(abs(err) ** 2) > 1e-3
    # con GI 3.2 us desaparece
    cfg2 = EhtConfig(gi_us=3.2)
    pk, Yl, Yd = _run(cfg2, r, 3, rng)
    np.testing.assert_allclose(Yd, r.freq_response(cfg2.plan["occupied"], cfg2.df) * pk.data, atol=1e-12)


@pytest.mark.parametrize("cfg", [EhtConfig(), EhtConfig(ltf_type=2, gi_us=1.6)])
@pytest.mark.parametrize("snr", [0.0, 20.0, 40.0])
def test_snr_per_tone(cfg, snr):
    """La varianza de ruido medida por tono coincide con 1/SNR (datos) y ltf_noise_var (LTF)."""
    rng = np.random.default_rng(int(snr) + 10 * cfg.ltf_type)
    r = Realization(np.array([0.0]), np.array([1.0]))
    n_sym = 150            # 36300 muestras -> sigma de la estimacion ~0.023 dB
    pk, Yl, Yd = _run(cfg, r, n_sym, rng, snr)
    nd = np.mean(abs(Yd - pk.data) ** 2)
    assert abs(10 * np.log10(nd) + snr) < 0.12
    # LTF: repetir paquetes para tener muestras suficientes
    errs = []
    for _ in range(150):
        pk, Yl, _ = _run(cfg, r, 1, rng, snr)
        errs.append(np.mean(abs(Yl - pk.ltf) ** 2))
    assert abs(10 * np.log10(np.mean(errs) / ltf_noise_var(cfg, snr))) < 0.15


def test_ls_sanity_nmse_equals_noise():
    """Comprobacion de escala (no es el modulo de estimadores): con LTF 4x, |X|=1,
    NMSE(LS) = E|Z|^2 / E|H|^2 = 1/SNR en TGax B."""
    cfg = EhtConfig()
    ch = TGaxChannel("B")
    rng = np.random.default_rng(5)
    for snr in (10.0, 30.0):
        # E|H|^2 = 1 (test_channel); el denominador se toma teorico para no anadir la varianza
        # del desvanecimiento entre paquetes (canal B casi plano a 20 MHz).
        num = 0.0; n = 0
        for _ in range(300):
            r = ch.realize(rng)
            pk, Yl, _ = _run(cfg, r, 1, rng, snr)
            H = r.freq_response(cfg.ltf_tones, cfg.df)
            Hls = Yl[0] / pk.ltf[0]
            num += np.sum(abs(Hls - H) ** 2); n += H.size
        assert abs(10 * np.log10(num / n) + snr) < 0.1


def test_evm_perfect_csi():
    """Igualacion ZF con H perfecto: EVM ~ -SNR en media (Rayleigh: E[1/|H|^2] diverge,
    asi que se mide en canal plano unitario)."""
    cfg = EhtConfig()
    rng = np.random.default_rng(6)
    r = Realization(np.array([0.0]), np.array([np.exp(1j * 0.3)]))
    pk, Yl, Yd = _run(cfg, r, 50, rng, 25.0, M=4096)
    H = r.freq_response(cfg.plan["occupied"], cfg.df)
    assert abs(evm_db(Yd / H, pk.data) + 25.0) < 0.2
