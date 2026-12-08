"""QAM cuadrada con codificacion Gray y potencia media unidad (BPSK .. 4096-QAM).
Orden de bits/escala de 802.11 (Tabla 27-xx de mapeo) NO reproducido: solo se usa para EVM/validacion
de la cadena OFDM (PENDIENTE para PER, junto con LDPC)."""
import numpy as np


def _levels(m: int) -> np.ndarray:
    """Niveles PAM de m puntos en orden Gray: indice Gray -> nivel."""
    lv = np.arange(-(m - 1), m, 2, dtype=float)
    gray = np.arange(m) ^ (np.arange(m) >> 1)
    out = np.empty(m)
    out[gray] = lv
    return out


def qam_mod(symbols: np.ndarray, M: int) -> np.ndarray:
    if M == 2:
        return 2.0 * np.asarray(symbols) - 1 + 0j
    m = int(round(np.sqrt(M)))
    if m * m != M:
        raise ValueError("M debe ser 2 o cuadrado")
    s = np.asarray(symbols)
    lv = _levels(m)
    x = lv[s % m] + 1j * lv[s // m]
    return x / np.sqrt(2 * (M - 1) / 3)


def qam_demod(y: np.ndarray, M: int) -> np.ndarray:
    """Decision dura (minima distancia por eje)."""
    if M == 2:
        return (np.real(y) > 0).astype(int)
    m = int(round(np.sqrt(M)))
    y = np.asarray(y) * np.sqrt(2 * (M - 1) / 3)
    lv = _levels(m)
    order = np.argsort(lv)                      # nivel ordenado -> indice Gray
    def axis(v):
        i = np.clip(np.round((v + (m - 1)) / 2), 0, m - 1).astype(int)
        return order[i]
    return axis(y.real) + m * axis(y.imag)


def evm_db(y: np.ndarray, x: np.ndarray) -> float:
    """EVM RMS (dB) respecto a la potencia de la referencia."""
    return float(10 * np.log10(np.mean(np.abs(y - x) ** 2) / np.mean(np.abs(x) ** 2)))
