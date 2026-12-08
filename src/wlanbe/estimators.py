"""Nivel 2: estimadores de canal clasicos (SISO, 20 MHz, EHT-LTF 4x).

Todos reciben la estimacion LS en los tonos del LTF (vector de longitud N, tonos `tones`) y devuelven
la estimacion en esos mismos tonos. Coste: ver src/cost.py (misma estructura de calculo).

Supuestos (declarados):
  - Varianza de ruido: conocida (genie) o estimada con noise_var_diff2 (un solo LTF). Con sigma^2 estimada,
    los coeficientes se toman de una tabla precomputada por punto de SNR (CoeffTable), como en cost.py.
  - Estadistica del canal para el diseno:
      'ideal'  -> PDP verdadero del modelo (cota: LMMSE ideal).
      'robust' -> PDP uniforme en [tau_min, tau_max], tau_max = GI (Edfors et al. 1998), sin conocer el modelo.
                  tau_min = -50 ns (una muestra a 20 MHz) por defecto: el camino principal esta en tau = 0 y su
                  respuesta discreta (sinc) tiene energia en retardos negativos; con tau_min = 0 la sigma^2
                  verdadera da peor NMSE que una sobreestimada y se pierden 1.4-2 dB (docs/LEVEL2.md).
  - Hueco DC (tonos -1,0,1 nulos): LMMSE usa las posiciones reales; Wiener FIR, DCT y DCT por bloques tratan
    los 242 tonos como contiguos (SUPUESTO; con sigma_tau = 15 ns la fase gira ~0.01 rad por tono).
  - Truncacion DFT: sin tratamiento de bordes ni del hueco DC (fuga por tonos nulos); ventana de L taps
    con `pre` precursores (ver dft_truncation).
"""
from __future__ import annotations

import numpy as np
from scipy.fft import dct, idct
from scipy.linalg import solve, toeplitz

from .channel import pdp


# --------------------------------------------------------------------------- estadistica para diseno
def design_pdp(kind: str, model: str = "B", tau_max: float = 0.8e-6, n: int = 64,
               tau_min: float = -50e-9):
    """(retardos s, potencias) para disenar LMMSE/Wiener."""
    if kind == "ideal":
        return pdp(model)
    if kind == "robust":
        d = tau_min + (np.arange(n) + 0.5) * (tau_max - tau_min) / n
        return d, np.full(n, 1.0 / n)
    raise ValueError(kind)


def freq_cov(tones_a: np.ndarray, tones_b: np.ndarray, df: float, delays: np.ndarray,
             powers: np.ndarray) -> np.ndarray:
    """R_ab[i,j] = E[H(k_a_i) H*(k_b_j)] = sum_l p_l exp(-j2pi (k_a_i - k_b_j) df tau_l)."""
    dk = np.subtract.outer(np.asarray(tones_a), np.asarray(tones_b)).astype(float)
    return np.tensordot(np.exp(-2j * np.pi * dk[..., None] * df * delays), powers, axes=([2], [0]))


# --------------------------------------------------------------------------- LS
def ls(Y: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Y, X: (n_ltf, N). Promedio de Y/X sobre los simbolos LTF (con X = +-1: cambio de signo)."""
    return np.mean(np.atleast_2d(Y) / np.atleast_2d(X), axis=0)


# --------------------------------------------------------------------------- LMMSE completo
def lmmse_matrix(tones: np.ndarray, df: float, noise_var: float, kind: str = "ideal",
                 tones_out: np.ndarray | None = None, **kw) -> np.ndarray:
    """W = R_oh (R_hh + s2 I)^-1 (precomputada por punto de SNR). tones_out permite interpolar (LTF 2x)."""
    d, p = design_pdp(kind, **kw)
    to = tones if tones_out is None else tones_out
    Rhh = freq_cov(tones, tones, df, d, p)
    Roh = freq_cov(to, tones, df, d, p)
    return solve(Rhh + noise_var * np.eye(tones.size), Roh.conj().T, assume_a="her").conj().T


def lmmse_theoretical_nmse(tones: np.ndarray, df: float, noise_var: float, model: str = "B") -> float:
    """NMSE teorico del LMMSE ideal: tr(R - R (R + s2 I)^-1 R) / tr(R)."""
    d, p = pdp(model)
    R = freq_cov(tones, tones, df, d, p)
    E = R - R @ solve(R + noise_var * np.eye(tones.size), R, assume_a="her")
    return float(np.real(np.trace(E)) / np.real(np.trace(R)))


# --------------------------------------------------------------------------- Wiener FIR compartido
def wiener_fir_coeffs(K: int, df: float, noise_var: float, kind: str = "robust", **kw) -> np.ndarray:
    """K coeficientes (K impar) para el tono central de una ventana de K tonos contiguos."""
    if K % 2 == 0:
        raise ValueError("K impar")
    d, p = design_pdp(kind, **kw)
    k = np.arange(K) - K // 2
    R = freq_cov(k, k, df, d, p)
    r = freq_cov(np.array([0]), k, df, d, p)[0]       # E[H_0 H_j*]
    return solve(R + noise_var * np.eye(K), r.conj(), assume_a="her").conj()


def wiener_fir_theoretical_mse(w: np.ndarray, df: float, noise_var: float, model: str = "B") -> float:
    """MSE del tono central con coeficientes w y canal verdadero `model` (tonos interiores)."""
    K = w.size
    d, p = pdp(model)
    k = np.arange(K) - K // 2
    R = freq_cov(k, k, df, d, p)
    r = freq_cov(np.array([0]), k, df, d, p)[0]
    return float(np.real(1 - 2 * np.real(w @ r.conj()) + w @ (R + noise_var * np.eye(K)) @ w.conj()))


def wiener_fir(H_ls: np.ndarray, w: np.ndarray, edge: str = "ls") -> np.ndarray:
    """Filtro FIR compartido a lo largo de la frecuencia (tonos tratados como contiguos).
    edge='ls': los (K-1)/2 tonos de cada borde de banda conservan LS ("bordes sin tratar", como cost.py)."""
    K, h = w.size, w.size // 2
    out = H_ls.copy()
    # correlacion: out[i] = sum_j w[j] H_ls[i - h + j]
    out[h:H_ls.size - h] = np.convolve(H_ls, w[::-1], mode="valid")
    if edge != "ls":
        raise ValueError("solo edge='ls' implementado")
    return out


# --------------------------------------------------------------------------- truncacion DFT
def dft_truncation(H_ls: np.ndarray, tones: np.ndarray, nfft: int, L: int, pre: int = 0) -> np.ndarray:
    """IFFT de nfft puntos (ceros en tonos nulos) -> conservar L taps: los `pre` ultimos de la IFFT
    (precursores, retardo negativo) y 0..L-pre-1 -> FFT -> tonos. Coste identico para cualquier `pre`.

    Con retardos no multiplos de 1/Fs (TGax: rejilla de 10 ns frente a 50 ns a 20 MHz) la respuesta discreta
    es una suma de sincs que se extienden tambien hacia retardos negativos: pre=0 (forma clasica) deja un
    suelo de NMSE de unos -13.5 dB en TGax B con L=16; pre=4 lo baja a unos -18.7 dB (ver docs/LEVEL2.md)."""
    if not 0 <= pre < L <= nfft:
        raise ValueError("se requiere 0 <= pre < L <= nfft")
    G = np.zeros(nfft, complex)
    G[np.asarray(tones) % nfft] = H_ls
    g = np.fft.ifft(G)
    g[L - pre:nfft - pre] = 0
    return np.fft.fft(g)[np.asarray(tones) % nfft]


# --------------------------------------------------------------------------- DCT
def dct_default_L(n_tones: int, df: float, tau_max: float = 0.8e-6) -> int:
    """Coeficientes DCT-II equivalentes a un retardo tau_max: la componente de fase 2pi df tau por tono
    corresponde al indice m = 2 N df tau (extension simetrica de periodo 2N)."""
    return int(np.ceil(2 * n_tones * df * tau_max))


def dct_full(H_ls: np.ndarray, L: int) -> np.ndarray:
    """DCT-II ortonormal de los N tonos (parte real e imaginaria, misma matriz real), conservar L, IDCT."""
    c = dct(H_ls, type=2, norm="ortho")
    c[L:] = 0
    return idct(c, type=2, norm="ortho")


def dct_blocks(H_ls: np.ndarray, B: int = 8, L: int = 2, n_blocks: int | None = None) -> np.ndarray:
    """DCT por bloques de B tonos solapados (interpretacion PROPIA de Diallo 2013, VERIFICAR):
    n_bloques = ceil(N/B)+1 (como cost.n_dct_blocks), inicios equiespaciados (redondeados) entre 0 y N-B;
    en cada bloque DCT-II de B puntos, conservar L coeficientes, IDCT; los tonos cubiertos por varios
    bloques se promedian."""
    N = H_ls.size
    nb = n_blocks or int(np.ceil(N / B)) + 1
    if nb < int(np.ceil(N / B)):
        raise ValueError("bloques insuficientes para cubrir N tonos")
    starts = np.round(np.linspace(0, N - B, nb)).astype(int)
    acc = np.zeros(N, complex)
    cnt = np.zeros(N)
    for s in starts:
        c = dct(H_ls[s:s + B], type=2, norm="ortho")
        c[L:] = 0
        acc[s:s + B] += idct(c, type=2, norm="ortho")
        cnt[s:s + B] += 1
    return acc / cnt


# --------------------------------------------------------------------------- L adaptativa (DCT)
def linear_estimator_matrix(f, n: int) -> np.ndarray:
    """Matriz P de un estimador lineal f (h_ls -> h_hat) de n tonos: columnas f(e_i)."""
    return np.column_stack([f(e) for e in np.eye(n, dtype=complex)])


def linear_estimator_nmse(P: np.ndarray, R: np.ndarray, noise_var: float) -> float:
    """NMSE esperado de h_hat = P h_ls, h_ls = h + z: [tr((P-I)R(P-I)^H) + s2 tr(P P^H)] / tr(R)."""
    D = P - np.eye(P.shape[0])
    return float(np.real(np.trace(D @ R @ D.conj().T) + noise_var * np.sum(np.abs(P) ** 2)) / np.real(np.trace(R)))


def dct_coeff_energy(tones: np.ndarray, df: float, kind: str = "robust", **kw) -> np.ndarray:
    """e_m = d_m^T R d_m: energia esperada del coeficiente DCT-II m (R de diseno). Como P_L es una proyeccion,
    MSE(L) = tr(R) - sum_{m<L} e_m + s2 * L: conviene conservar el coeficiente m si e_m > s2."""
    d, p = design_pdp(kind, **kw)
    R = freq_cov(tones, tones, df, d, p)
    D = dct(np.eye(tones.size), type=2, norm="ortho", axis=0)      # filas = funciones base
    return np.real(np.einsum("mi,ij,mj->m", D, R, D))


def dct_best_L(energy: np.ndarray, noise_var: float, L_max: int | None = None) -> int:
    """argmin_L tr(R) - cumsum(e)[L-1] + s2 L, con L en 1..L_max."""
    L_max = L_max or energy.size
    mse = -np.cumsum(energy[:L_max]) + noise_var * np.arange(1, L_max + 1)
    return int(np.argmin(mse)) + 1


def dct_blocks_best_L(tones: np.ndarray, df: float, noise_var: float, B: int = 8,
                      candidates=(1, 2, 3, 4), kind: str = "robust", **kw) -> int:
    """L por bloque que minimiza el NMSE esperado (formula general: no es una proyeccion por el promedio)."""
    d, p = design_pdp(kind, **kw)
    R = freq_cov(tones, tones, df, d, p)
    n = [linear_estimator_nmse(linear_estimator_matrix(lambda h: dct_blocks(h, B, L), tones.size), R, noise_var)
         for L in candidates]
    return int(candidates[int(np.argmin(n))])


def dct_sure_L(H_ls: np.ndarray, noise_var: float, L_max: int = 64) -> int:
    """L por paquete a partir de los datos (sin modelo de canal): con c = DCT(H_ls) ortonormal,
    E|c_m|^2 = e_m + s2, asi que e_m se estima sin sesgo con |c_m|^2 - s2 y
    MSE(L) ~ cte - sum_{m<L} (|c_m|^2 - 2 s2)  (riesgo insesgado, idea de SURE).
    Solo necesita los L_max primeros coeficientes (DCT directa parcial)."""
    c = dct(H_ls, type=2, norm="ortho")[:L_max]
    return int(np.argmax(np.cumsum(np.abs(c) ** 2 - 2 * noise_var))) + 1


def dct_adaptive_sure(H_ls: np.ndarray, noise_var: float, L_max: int = 64) -> tuple[np.ndarray, int]:
    L = dct_sure_L(H_ls, noise_var, L_max)
    return dct_full(H_ls, L), L


def dct_blocks_sure_L(H_ls: np.ndarray, noise_var: float, B: int = 8, candidates=(1, 2, 3, 4)) -> int:
    """L comun a todos los bloques, por paquete: misma regla de riesgo insesgado que dct_sure_L, sumando
    |c_bm|^2 - 2 s2 sobre los bloques (los coeficientes de cada bloque ya se calculan; coste extra ~2 mult.
    por coeficiente candidato). Aproximacion: ignora el promedio en los solapes."""
    N = H_ls.size
    nb = int(np.ceil(N / B)) + 1
    starts = np.round(np.linspace(0, N - B, nb)).astype(int)
    c = np.array([dct(H_ls[s:s + B], type=2, norm="ortho") for s in starts])     # (nb, B)
    gain = np.cumsum(np.sum(np.abs(c) ** 2, axis=0) - 2 * nb * noise_var)
    cand = np.asarray(candidates)
    return int(cand[int(np.argmax(gain[cand - 1]))])


# --------------------------------------------------------------------------- sigma^2 estimada
def noise_var_diff2(H_ls: np.ndarray, tones: np.ndarray) -> float:
    """sigma^2 a partir de un solo LTF: d_k = H_ls[k+1] - 2 H_ls[k] + H_ls[k-1] sobre ternas de tonos contiguos
    (se salta el hueco DC); E|d|^2 = 6 sigma^2 + residuo del canal. TGax B a 20 MHz: residuo -81 dB (sin sesgo
    practico hasta 50 dB); crece con la dispersion de retardo (modelos D/E: comprobar).
    Coste: ~N sumas complejas x2 y N |.|^2 (2 mult. reales) por estimacion."""
    tones = np.asarray(tones)
    i = np.where(np.isin(tones - 1, tones) & np.isin(tones + 1, tones))[0]
    d = H_ls[i + 1] - 2 * H_ls[i] + H_ls[i - 1]
    return float(np.mean(np.abs(d) ** 2) / 6)


class CoeffTable:
    """Coeficientes precomputados en una rejilla de SNR de diseno (dB); select() toma el punto mas cercano
    a la SNR estimada (en dB). factory(s2) -> coeficientes. Memoria = n_puntos x coeficientes."""

    def __init__(self, factory, snr_grid_db, ref_noise_var_at_0db: float = 1.0):
        self.grid = np.asarray(snr_grid_db, float)
        self.ref = ref_noise_var_at_0db          # sigma^2 por tono a SNR = 0 dB (ver ofdm.ltf_noise_var)
        self.coeffs = [factory(self.ref * 10 ** (-g / 10)) for g in self.grid]

    def select(self, noise_var: float):
        snr_db = 10 * np.log10(self.ref / noise_var)
        return self.coeffs[int(np.argmin(np.abs(self.grid - snr_db)))]


# --------------------------------------------------------------------------- utilidades
def interpolate_linear(H: np.ndarray, tones_in: np.ndarray, tones_out: np.ndarray) -> np.ndarray:
    """Interpolacion lineal (re/im) a otros tonos, p. ej. LTF 2x -> tonos ocupados (extrapola constante)."""
    return np.interp(tones_out, tones_in, H.real) + 1j * np.interp(tones_out, tones_in, H.imag)


def nmse(H_hat: np.ndarray, H: np.ndarray) -> float:
    return float(np.sum(np.abs(H_hat - H) ** 2) / np.sum(np.abs(H) ** 2))
