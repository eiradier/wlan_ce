"""Conjunto congelado de estimadores del benchmark y metrica de perdida de SNR (nivel 2).

Un unico sitio para el conjunto de estimadores: lo usan los scripts de 20 MHz y lo usaran los de 80/320 MHz.
Los parametros fijados en el dominio del retardo (DFT, DCT completa) se escalan con el ancho de banda para
cubrir el mismo intervalo de tiempo; los fijados en tonos (Wiener K, bloques DCT) no cambian (Delta f fijo).
A 320 MHz (4 RU996 separados por huecos) Wiener, DCT y DCT por bloques se aplican POR SEGMENTO de 80 MHz
(996 tonos): tratar los 3984 tonos como contiguos a traves de los huecos sube su suelo 3-13 dB (docs/LEVEL2.md).
La DFT (sobre la FFT completa, posiciones reales) y el LMMSE (posiciones reales) se aplican a todo el canal.
Requiere `src/` en sys.path (cost.py), como los scripts y los tests.
"""
from __future__ import annotations

import numpy as np

import cost as C
from . import estimators as E
from .ofdm import EhtConfig, ltf_noise_var

# --------------------------------------------------------------------------- conjunto de estimadores
GI_COVER_S = 0.8e-6       # intervalo de retardo que deben cubrir DFT/DCT (GI de 0.8 us)
PRE_S = 0.2e-6            # precursores de la DFT (fuga del canal no muestreado)
WIENER_K = 9
DCT_BLOCK, DCT_BLOCK_L = 8, 2
TABLE_GRID_DB = np.arange(0, 61, 5)   # tabla de coeficientes (LMMSE robusto, Wiener) cada 5 dB


class EstimatorSet:
    """Estimadores del benchmark para una configuracion. Llamar con la sigma^2 verdadera del LTF devuelve
    {nombre: (f(h_ls, s2_hat) -> H_hat, Cost)}; la sigma^2 verdadera solo la usa el LMMSE ideal (cota),
    el resto usa s2_hat (segundas diferencias) a traves de tablas precomputadas o no la usa."""

    def __init__(self, cfg: EhtConfig, model: str = "B", grid_db=TABLE_GRID_DB):
        self.cfg, self.model = cfg, model
        self.k = cfg.ltf_tones
        self.df, self.nt, self.bw = cfg.df, self.k.size, cfg.bw_mhz
        s2_0 = ltf_noise_var(cfg, 0.0)
        # LMMSE por autodescomposicion (misma W que lmmse_matrix; ver estimators.LmmseEig): la tabla guarda
        # las ganancias lam/(lam+s2) de cada punto de SNR en lugar de la matriz N x N.
        self.eig_robust = E.LmmseEig(self.k, self.df, "robust", bw_mhz=self.bw)
        self.eig_ideal = E.LmmseEig(self.k, self.df, "ideal", model=model, bw_mhz=self.bw)
        self.tab_lmmse = E.CoeffTable(self.eig_robust.gains, grid_db, s2_0)
        self.tab_wiener = E.CoeffTable(lambda v: E.wiener_fir_coeffs(WIENER_K, self.df, v, "robust", bw_mhz=self.bw),
                                       grid_db, s2_0)
        bw_hz = self.bw * 1e6
        self.l_dft = int(round(GI_COVER_S * bw_hz))         # 16 a 20 MHz
        self.pre = int(round(PRE_S * bw_hz))                # 4 a 20 MHz
        # segmentos para Wiener/DCT: todo el canal hasta 80 MHz; un RU996 por segmento de 80 MHz a 160/320 MHz
        self.n_seg = max(1, self.bw // 80)
        self.segs = np.array_split(np.arange(self.nt), self.n_seg)
        self.seg_bw = self.bw // self.n_seg
        self.l_dct = E.dct_default_L(self.segs[0].size, self.df, GI_COVER_S)   # 31 a 20 MHz (cubre el GI)
        self.l_dct_half = (self.l_dct + 1) // 2          # 16 a 20 MHz

    def _seg(self, f):
        """Aplica f por segmento y concatena (identidad si hay un solo segmento)."""
        if self.n_seg == 1:
            return f
        return lambda h, v: np.concatenate([f(h[s], v) for s in self.segs])

    def _segcost(self, c):
        return c if self.n_seg == 1 else C.per_segment(c, self.n_seg, self.bw)

    def __call__(self, s2_true: float) -> dict:
        k, df, bw, nfft = self.k, self.df, self.bw, self.cfg.nfft
        g_ideal, er, ei = self.eig_ideal.gains(s2_true), self.eig_robust, self.eig_ideal
        Ld, p, Lc, Lh = self.l_dft, self.pre, self.l_dct, self.l_dct_half
        sb = self.seg_bw                                           # ancho de banda de cada segmento (coste)
        sfx = "" if self.n_seg == 1 else f" x{self.n_seg} seg."
        return {
            "LS": (lambda h, v: h, C.ls_pm1(bw)),
            "LMMSE ideal": (lambda h, v: ei.apply(h, g_ideal), C.lmmse_full(bw)),
            "LMMSE robusto": (lambda h, v: er.apply(h, self.tab_lmmse.select(v)), C.lmmse_full(bw)),
            f"Wiener FIR K={WIENER_K}{sfx}": (self._seg(lambda h, v: E.wiener_fir(h, self.tab_wiener.select(v))),
                                              self._segcost(C.wiener_fir(sb, K=WIENER_K))),
            f"DFT L={Ld} (pre={p})": (lambda h, v: E.dft_truncation(h, k, nfft, Ld, p), C.dft_trunc(bw, L=Ld)),
            f"DFT L={2 * Ld} (pre={p})": (lambda h, v: E.dft_truncation(h, k, nfft, 2 * Ld, p),
                                          C.dft_trunc(bw, L=2 * Ld)),
            f"DCT L={Lh}{sfx}": (self._seg(lambda h, v: E.dct_full(h, Lh)), self._segcost(C.dct_full(sb, L=Lh))),
            f"DCT L={Lc}{sfx}": (self._seg(lambda h, v: E.dct_full(h, Lc)), self._segcost(C.dct_full(sb, L=Lc))),
            f"DCT bloques B={DCT_BLOCK} L={DCT_BLOCK_L}{sfx}": (
                self._seg(lambda h, v: E.dct_blocks(h, DCT_BLOCK, DCT_BLOCK_L)),
                self._segcost(C.dct_blocks(sb, B=DCT_BLOCK))),
        }


# --------------------------------------------------------------------------- metrica (b): perdida de SNR
# EVM objetivo por MCS (limite de EVM del transmisor, 802.11ax/be, tasa 5/6; VERIFICAR contra el estandar).
# Se usa como EVM necesario en recepcion: supuesto declarado, sin LDPC.
EVM_TARGET_DB = {7: -27.0, 9: -32.0, 11: -35.0, 13: -38.0}
MCS_QAM = {7: 64, 9: 256, 11: 1024, 13: 4096}


def evm_zf_expected_db(H: np.ndarray, H_hat: np.ndarray, noise_var: float) -> float:
    """EVM (dB) esperado de la igualacion ZF con H_hat, promediado sobre simbolos de potencia unidad y ruido:
    X_hat = (H/H_hat) X + N/H_hat  ->  EVM^2 = mean_k |H/H_hat - 1|^2 + noise_var / |H_hat|^2.
    noise_var: varianza del ruido por tono de datos (= 1/SNR con la convencion de SNR por tono)."""
    r = H / H_hat
    return float(10 * np.log10(np.mean(np.abs(r - 1) ** 2 + noise_var / np.abs(H_hat) ** 2)))


def required_snr(snr_db: np.ndarray, evm_db: np.ndarray, target_db: float) -> float:
    """SNR minima con EVM medio <= objetivo, interpolando linealmente en la rejilla. NaN si no se alcanza
    (suelo de error del estimador). Se toma el primer cruce por debajo del objetivo."""
    snr_db, evm_db = np.asarray(snr_db, float), np.asarray(evm_db, float)
    ok = np.nonzero(evm_db <= target_db)[0]
    if ok.size == 0:
        return float("nan")
    i = int(ok[0])
    if i == 0:
        return float(snr_db[0])
    x0, x1, y0, y1 = snr_db[i - 1], snr_db[i], evm_db[i - 1], evm_db[i]
    return float(x0 + (target_db - y0) * (x1 - x0) / (y1 - y0))
