"""Nivel 1: coste analitico de estimadores de canal WLAN OFDM.

Convenciones (declaradas, ver SPEC.md):
  - 1 mult. compleja = 4 mult. reales + 2 sumas reales; 1 suma compleja = 2 sumas reales.
  - Operaciones con coeficientes REALES (DCT) se cuentan directamente en reales (campos rmults_x,
    radds_x): real x complejo = 2 mult. reales. No se convierten a "complejas" (eso inflaba las sumas).
  - Coste POR ENLACE SISO y POR ESTIMACION, para N tonos activos. La estimacion usa el EHT-LTF
    (el L-LTF solo cubre 52 tonos); SISO con 1 flujo -> 1 simbolo EHT-LTF, sin promedio.
  - Los filtros (LMMSE, Wiener) se suponen PRECOMPUTADOS: no se cuenta su diseno (se informa aparte).
  - Memoria en palabras complejas (coeficientes almacenados), sin buffers de datos.
"""
from dataclasses import dataclass, asdict
from math import log2, ceil

# Tonos activos por tamano de RU (HE/EHT): 20 MHz=242, 80 MHz=996, 160 MHz=2x996, 320 MHz=4x996
TONES = {20: 242, 40: 484, 80: 996, 160: 1992, 320: 3984}
FFT = {20: 256, 40: 512, 80: 1024, 160: 2048, 320: 4096}

@dataclass
class Cost:
    name: str
    bw_mhz: int
    n_tones: int
    cmults: float      # multiplicaciones complejas (complejo x complejo)
    cadds: float       # sumas complejas
    mem_words: float   # coeficientes almacenados (complejos; reales en la DCT, ver nota)
    note: str = ""
    rmults_x: float = 0  # mult. reales adicionales (coeficientes reales), fuera de cmults
    radds_x: float = 0   # sumas reales adicionales, fuera de cadds
    @property
    def rmults(self): return 4 * self.cmults + self.rmults_x
    @property
    def radds(self): return 2 * self.cmults + 2 * self.cadds + self.radds_x
    def row(self):
        d = asdict(self); d["rmults"] = self.rmults; d["radds"] = self.radds
        d["cmults_per_tone"] = self.cmults / self.n_tones
        d["rmults_per_tone"] = self.rmults / self.n_tones
        return d

def ls_pm1(bw, n_ltf=1):
    """LS con EHT-LTF de simbolos +-1: sin multiplicaciones (cambio de signo).
    SISO, 1 flujo: N_EHT-LTF = 1 -> coste nulo. n_ltf > 1 promedia (N(n_ltf-1) sumas; /n_ltf = desplazamiento
    si n_ltf es potencia de 2). El valor 2 anterior correspondia al L-LTF, que solo cubre 52 tonos."""
    N = TONES[bw]
    return Cost("LS (LTF +-1)", bw, N, 0, N * (n_ltf - 1), 0,
                f"EHT-LTF, {n_ltf} simbolo(s); solo cambios de signo" + ("" if n_ltf == 1 else " y sumas"))

def ls_general(bw):
    """LS con division/multiplicacion por LTF conocida (p. ej. LTF no BPSK, 802.11az Secure-LTF)."""
    N = TONES[bw]
    return Cost("LS (LTF general)", bw, N, N, 0, N, "N mult. complejas con 1/X precalculado")

def lmmse_full(bw):
    """LMMSE con matriz W (N x N) precomputada: H = W * H_LS."""
    N = TONES[bw]
    return Cost("LMMSE completo (W NxN)", bw, N, N * N, N * (N - 1), N * N,
                "W precomputada para un SNR/covarianza; un W por punto de SNR")

def wiener_fir(bw, K=9, shared=True):
    """Smoothing Wiener FIR de K coeficientes (banda), compartido o por subportadora."""
    N = TONES[bw]
    mem = K if shared else N * K
    return Cost(f"Wiener FIR K={K}" + (" (compartido)" if shared else " (por tono)"),
                bw, N, N * K, N * (K - 1), mem, "bordes sin tratar")

def dft_trunc(bw, L=None):
    """Truncacion en tiempo: IFFT -> ventana de L taps -> FFT (radix-2)."""
    N, F = TONES[bw], FFT[bw]
    L = L or max(8, F // 16)  # CP 0.8us a 20MHz = 16 muestras de 256 -> F/16
    cm = 2 * (F / 2) * log2(F) + L
    ca = 2 * F * log2(F)
    return Cost(f"DFT truncacion L={L}", bw, N, cm, ca, L, "2 FFT de tamano FFT; ventana L; efecto de borde sin tratar")

def dct_transform_real(M):
    """Una DCT (o IDCT) directa de M puntos sobre una secuencia REAL: M^2 mult. reales, M(M-1) sumas reales.
    Reproduce Diallo 2013 para M=56: 3136 / 3080."""
    return M * M, M * (M - 1)


def dct_full(bw, transforms=2, iq=2, N=None, L=None):
    """Estimador DCT clasico de tamano M=N: DCT + (truncacion) + IDCT directas.
    Misma convencion que dct_blocks: cifras por secuencia real (dct_transform_real), x2 por I/Q.
    SUPUESTO: IDCT completa (N^2) aunque se anulen coeficientes (cota superior; con L coef. seria N*L).
    VERIFICAR si las 3136/3080 de Diallo son por transformada (aqui) o por DCT+IDCT."""
    N = N or TONES[bw]
    if L is not None:
        # Solo L coeficientes: DCT directa de L salidas (L*N mult., L*(N-1) sumas) + IDCT desde L (N*L, N*(L-1)).
        if transforms != 2:
            raise ValueError("L solo tiene sentido con DCT + IDCT")
        m, a = L * N + N * L, L * (N - 1) + N * (L - 1)
        return Cost(f"DCT clasica L={L}", bw, N, 0, 0, L * N, f"DCT/IDCT parciales (L coef.) x {iq} (I/Q)",
                    rmults_x=iq * m, radds_x=iq * a)
    m, a = dct_transform_real(N)
    return Cost("DCT clasica (M=N)", bw, N, 0, 0, N * N, f"{transforms} transf. x {iq} (I/Q), coef. reales",
                rmults_x=transforms * iq * m, radds_x=transforms * iq * a)

def dct_blocks(bw, B=8, mult_per_block=17, add_per_block=40, iq=2, N=None, n_blocks=None):
    """DCT por bloques de 8 con 'Modified Lee' (Diallo 2013): 17 mult + 40 sumas por bloque (DCT+IDCT).
    Supuesto: n_bloques = ceil(N/B)+1 (Diallo usa 8 bloques solapados para 56 tonos); cifras para secuencia real, x2 por I/Q."""
    N = N or TONES[bw]
    nb = n_blocks or n_dct_blocks(N, B)
    return Cost(f"DCT bloques B={B} (Mod. Lee)", bw, N, 0, 0, 16, f"{nb} bloques; SUPUESTO de solape e I/Q x2",
                rmults_x=nb * mult_per_block * iq, radds_x=nb * add_per_block * iq)


def n_dct_blocks(N, B=8):
    """SUPUESTO: ceil(N/B)+1 bloques solapados (Diallo: 8 bloques para 56 tonos)."""
    return ceil(N / B) + 1

def dct_sure(bw, L_max=16, iq=2):
    """DCT con L adaptativa por paquete (SURE): DCT directa de L_max coef. + IDCT desde L <= L_max (peor caso
    L = L_max) + |c_m|^2 y acumulado de L_max coef. complejos. Requiere sigma^2 estimada (noise_var_diff2)."""
    N = TONES[bw]
    m = iq * (L_max * N + N * L_max) + 2 * L_max
    a = iq * (L_max * (N - 1) + N * (L_max - 1)) + 3 * L_max
    return Cost(f"DCT L adaptativa SURE (L_max={L_max})", bw, N, 0, 0, L_max * N, "peor caso L = L_max; + sigma^2",
                rmults_x=m, radds_x=a)


def dct_blocks_sure(bw, B=8, n_cand=3, **kw):
    """DCT por bloques con L comun adaptativa (SURE): + |c|^2 de n_cand coef. por bloque (2 mult., 3 sumas)."""
    c = dct_blocks(bw, B=B, **kw)
    nb = n_dct_blocks(c.n_tones, B)
    return Cost(f"DCT bloques B={B} L adaptativa SURE", bw, c.n_tones, 0, 0, c.mem_words, c.note + "; + sigma^2",
                rmults_x=c.rmults_x + 2 * n_cand * nb, radds_x=c.radds_x + 3 * n_cand * nb)


def noise_var_diff2(bw):
    """Estimacion de sigma^2 por segundas diferencias (un LTF): ~N ternas; 2 sumas complejas por terna
    (el x2 es desplazamiento), |d|^2 = 2 mult. + 1 suma reales, acumulado N sumas; /6 precalculado (1 mult.)."""
    N = TONES[bw]
    return Cost("sigma^2 por 2as diferencias", bw, N, 0, 2 * N, 0, "aux. para LMMSE/Wiener con tabla por SNR",
                rmults_x=2 * N + 1, radds_x=2 * N)

CLASSICAL = [ls_pm1, ls_general, lmmse_full, wiener_fir, dft_trunc, dct_full, dct_blocks]

# Cifras PUBLICADAS de DL (no calculadas aqui). Unidades tal como las reportan los autores.
DL_PUBLISHED = [
 dict(work="Ghost-LSNet (ICC 2026)", bw_mhz=80, n_tones=996, params=None, flops_g=1.922, note="LSNet 4.049G; DNCNN 4.045G; Wiener no reportado"),
 dict(work="AdaSwinTran (IWS 2026)", bw_mhz=320, n_tones=3984, params=1.35e6, flops_g=1.8, note="LMMSE ~0.2G; LS ~0.01G (aprox.)"),
 dict(work="Soltani IoT (IEEE IoT Mag 2022)", bw_mhz=20, n_tones=52, params=450e3, flops_g=4.6e5/1e9, note="802.11a; FLOPs 4.6e5->2.2e5 comprimido (verificar: coincide con ~1 MLP)"),
 dict(work="RG-BRN (arXiv 2611.38734)", bw_mhz=20, n_tones=52, params=None, flops_g=None, note="11.0M productos binarios; 61.34 KiB; 7.09 us; 179,189 LUT (FPGA)"),
 dict(work="DPA-TCN (WAC 2025)", bw_mhz=10, n_tones=52, params=None, flops_g=43472/1e9, note="802.11p; ops reales 43,472 (revisar incoherencia con Ec.10)"),
]
