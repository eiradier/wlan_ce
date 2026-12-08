"""Nivel 1: convenciones de coste y validacion contra Diallo 2013."""
import pytest
import cost as C


def test_diallo_m56():
    assert C.dct_transform_real(56) == (3136, 3080)
    d = C.dct_full(20, transforms=1, iq=1, N=56)
    assert (d.rmults, d.radds) == (3136, 3080)
    assert C.n_dct_blocks(56) == 8


def test_complex_convention():
    c = C.Cost("x", 20, 10, cmults=3, cadds=5, mem_words=0)
    assert (c.rmults, c.radds) == (12, 2 * 3 + 2 * 5)


@pytest.mark.parametrize("bw", [20, 80, 160, 320])
def test_dct_blocks_real_ops_not_inflated(bw):
    c = C.dct_blocks(bw)
    nb = C.n_dct_blocks(C.TONES[bw])
    assert c.rmults == nb * 17 * 2 and c.radds == nb * 40 * 2      # sin sumas espurias
    assert c.cmults == 0


@pytest.mark.parametrize("bw", [20, 320])
def test_dct_full_same_convention_as_blocks(bw):
    N = C.TONES[bw]
    c = C.dct_full(bw)
    assert c.rmults == 2 * 2 * N * N and c.radds == 2 * 2 * N * (N - 1)   # DCT+IDCT, x2 I/Q


def test_ls_eht_ltf_siso():
    assert C.ls_pm1(20).radds == 0                       # 1 EHT-LTF: sin promedio
    assert C.ls_pm1(20, n_ltf=2).radds == 2 * 242        # con 2 simbolos: N sumas complejas


def test_dct_partial_L():
    N = 242
    c = C.dct_full(20, L=31)
    assert c.rmults == 2 * (31 * N + N * 31)
    assert C.dct_full(20, L=N).rmults == C.dct_full(20).rmults      # L=N: igual que completa


def test_dct_blocks_n_blocks_cost():
    assert C.dct_blocks(20, n_blocks=62).rmults == 62 * 17 * 2


def test_sure_costs():
    assert C.dct_sure(20, L_max=16).rmults == 2 * (16 * 242 * 2) + 32
    assert C.dct_blocks_sure(20).rmults == C.dct_blocks(20).rmults + 2 * 3 * C.n_dct_blocks(242)
