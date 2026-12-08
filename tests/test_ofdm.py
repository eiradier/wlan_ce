import numpy as np
import pytest
from wlanbe import (EhtConfig, build_packet, receive_packet, ofdm_modulate, ofdm_demodulate,
                    qam_mod, qam_demod, tone_plan)

CFGS = [EhtConfig(ltf_type=4, gi_us=0.8), EhtConfig(ltf_type=4, gi_us=3.2),
        EhtConfig(ltf_type=2, gi_us=0.8), EhtConfig(ltf_type=2, gi_us=1.6),
        EhtConfig(ltf_type=1, gi_us=1.6, strict=False), EhtConfig(oversampling=1, n_ltf=2)]


def _data(cfg, n_sym, rng, M=4096):
    return qam_mod(rng.integers(0, M, (n_sym, cfg.plan["data"].size)), M)


@pytest.mark.parametrize("cfg", CFGS)
def test_roundtrip_noiseless(cfg):
    rng = np.random.default_rng(0)
    d = _data(cfg, 3, rng)
    pk = build_packet(cfg, d)
    assert pk.waveform.size == cfg.n_ltf * cfg.ltf_len + 3 * cfg.data_len
    Yl, Yd = receive_packet(pk.waveform, cfg, 3)
    np.testing.assert_allclose(Yl, pk.ltf, atol=1e-12)
    np.testing.assert_allclose(Yd, pk.data, atol=1e-12)


def test_unit_power_and_cp():
    cfg = EhtConfig()
    rng = np.random.default_rng(1)
    x = ofdm_modulate(np.exp(2j * np.pi * rng.random(242)), tone_plan()["occupied"], 256, 5, 1, 80)
    assert abs(np.mean(abs(x[80:]) ** 2) - 1) < 1e-12        # Parseval con la normalizacion
    np.testing.assert_allclose(x[:80], x[-80:])               # prefijo ciclico


def test_oversampling_is_ideal_interpolation():
    """La forma de onda a U*Fs diezmada por U coincide con la generada a Fs (U=1)."""
    rng = np.random.default_rng(2)
    occ = tone_plan()["occupied"]
    X = qam_mod(rng.integers(0, 16, occ.size), 16)
    x1 = ofdm_modulate(X, occ, 256, 1, 1, 16)
    x5 = ofdm_modulate(X, occ, 256, 5, 1, 80)
    np.testing.assert_allclose(x5[::5], x1, atol=1e-12)


def test_compressed_ltf_is_periodic_fraction():
    """Un LTF 2x es la primera mitad del simbolo 4x con los mismos tonos pares (sin GI)."""
    from wlanbe import ltf_tones
    k = ltf_tones(20, 2)
    v = np.random.default_rng(3).choice([-1.0, 1.0], k.size)
    full = ofdm_modulate(v, k, 256, 1, 1)
    half = ofdm_modulate(v, k, 256, 1, 2)
    np.testing.assert_allclose(half, full[:128], atol=1e-12)
    np.testing.assert_allclose(ofdm_demodulate(half, k, 256, 1, 2), v, atol=1e-12)


@pytest.mark.parametrize("M", [2, 4, 16, 64, 256, 1024, 4096])
def test_qam(M):
    rng = np.random.default_rng(M)
    s = rng.integers(0, M, 20000)
    x = qam_mod(s, M)
    assert abs(np.mean(abs(x) ** 2) - 1) < 0.02
    assert np.array_equal(qam_demod(x, M), s)
    if M > 2:   # Gray: vecinos en un eje difieren en 1 bit
        m = int(np.sqrt(M))
        from wlanbe.qam import _levels
        lv = _levels(m); order = np.argsort(lv)
        assert all(bin(order[i] ^ order[i + 1]).count("1") == 1 for i in range(m - 1))
