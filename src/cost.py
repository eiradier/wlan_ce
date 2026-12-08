"""Nivel 1: coste analitico de estimadores de canal WLAN OFDM.

Convenciones (declaradas, ver SPEC.md):
  - 1 mult. compleja = 4 mult. reales + 2 sumas reales; 1 suma compleja = 2 sumas reales.
  - Coste POR ENLACE SISO y POR ESTIMACION (un simbolo LTF promediado), para N tonos activos.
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
    cmults: float      # multiplicaciones complejas
    cadds: float       # sumas complejas
    mem_words: float   # coeficientes complejos almacenados
    note: str = ""
    @property
    def rmults(self): return 4 * self.cmults
    @property
    def radds(self): return 2 * self.cmults + 2 * self.cadds
    def row(self):
        d = asdict(self); d["rmults"] = self.rmults; d["radds"] = self.radds
        d["cmults_per_tone"] = self.cmults / self.n_tones
        return d

def ls_pm1(bw, n_ltf=2):
    """LS con LTF de simbolos +-1/0: sin multiplicaciones (cambio de signo); promedio de n_ltf simbolos."""
    N = TONES[bw]
    return Cost("LS (LTF +-1)", bw, N, 0, N * (n_ltf - 1), 0, "promedio de LTF; solo sumas")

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

def dct_full(bw):
    """DCT clasica de tamano M=N: N^2 mult y N(N-1) sumas (reproduce Diallo 2013: 3136/3080 para M=56)."""
    N = TONES[bw]
    return Cost("DCT clasica (M=N)", bw, N, N * N, N * (N - 1), N * N,
                "valores reales por secuencia real; ver SPEC (supuesto I/Q)")

def dct_blocks(bw, B=8, mult_per_block=17, add_per_block=40, iq=2):
    """DCT por bloques de 8 con 'Modified Lee' (Diallo 2013): 17 mult + 40 sumas por bloque (DCT+IDCT).
    Supuesto: n_bloques = ceil(N/B)+1 (Diallo usa 8 bloques solapados para 56 tonos); cifras para secuencia real, x2 por I/Q."""
    N = TONES[bw]
    nb = ceil(N / B) + 1
    rm, ra = nb * mult_per_block * iq, nb * add_per_block * iq
    return Cost(f"DCT bloques B={B} (Mod. Lee)", bw, N, rm / 4, ra / 2, 16, f"{nb} bloques; SUPUESTO de solape e I/Q x2")

CLASSICAL = [ls_pm1, ls_general, lmmse_full, wiener_fir, dft_trunc, dct_full, dct_blocks]

# Cifras PUBLICADAS de DL (no calculadas aqui). Unidades tal como las reportan los autores.
DL_PUBLISHED = [
 dict(work="Ghost-LSNet (ICC 2026)", bw_mhz=80, n_tones=996, params=None, flops_g=1.922, note="LSNet 4.049G; DNCNN 4.045G; Wiener no reportado"),
 dict(work="AdaSwinTran (IWS 2026)", bw_mhz=320, n_tones=3984, params=1.35e6, flops_g=1.8, note="LMMSE ~0.2G; LS ~0.01G (aprox.)"),
 dict(work="Soltani IoT (IEEE IoT Mag 2022)", bw_mhz=20, n_tones=52, params=450e3, flops_g=4.6e5/1e9, note="802.11a; FLOPs 4.6e5->2.2e5 comprimido (verificar: coincide con ~1 MLP)"),
 dict(work="RG-BRN (arXiv 2611.38734)", bw_mhz=20, n_tones=52, params=None, flops_g=None, note="11.0M productos binarios; 61.34 KiB; 7.09 us; 179,189 LUT (FPGA)"),
 dict(work="DPA-TCN (WAC 2025)", bw_mhz=10, n_tones=52, params=None, flops_g=43472/1e9, note="802.11p; ops reales 43,472 (revisar incoherencia con Ec.10)"),
]
