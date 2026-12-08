"""Nivel 2: canal TGax (SISO), estatico por paquete.

Estado: modelos B, D y E a 20, 80 y 320 MHz.

Fuente del perfil: TGn 802.11-03/940r4 (Erceg et al.), que TGax (802.11-14/0882) reutiliza para los
modelos B-F. VERIFICAR tabla y version de 14/0882. Hasta 40 MHz la resolucion de taps es 10 ns.

Anchos > 40 MHz (modificacion TGac, 802.11-09/0308r12 y 09/0575): el espaciado de taps se reduce a 10/k ns
(k = 2 a 80 MHz, 4 a 160 MHz). Tras cada tap TGn de un cluster se anaden k-1 taps cada 10/k ns, con potencia
interpolada linealmente en dB entre ese tap y el siguiente del mismo cluster, en proporcion al retardo; no se
anaden taps tras el ultimo tap de cada cluster. Fuentes: descripcion de 09/0575 y tabla de espaciados de la
documentacion de wlanTGacChannel (MathWorks); el texto final de 09/0308r12 no se ha podido leer: VERIFICAR.
320 MHz: SUPUESTO k = 8 (1.25 ns), extension de la misma regla. VERIFICAR con wlanTGaxChannel (CBW320).

Supuestos (declarados):
  - SISO: las propiedades angulares (AoA/AoD, correlacion espacial) no intervienen.
  - Bloque estatico por paquete (sin Doppler dentro del paquete); taps independientes entre paquetes.
  - Cada tap es la suma de las contribuciones de los clusters en ese retardo; potencia total media 1.
  - NLOS por defecto (Rayleigh). LOS opcional: factor K en el primer tap (modelo B: K = 0 dB),
    con fase LOS uniforme por paquete (SUPUESTO; TGn la fija por geometria). VERIFICAR.
  - Sin perdidas de trayecto: la SNR se fija por tono en el receptor (ver ofdm.add_awgn).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TAP_GRID_NS = 10.0
TAP_EXPANSION = {20: 1, 40: 1, 80: 2, 160: 4, 320: 8}   # k (ver docstring)

# Clusters: (retardos ns, potencias dB). TGn 03/940r4 (Erceg et al., Apendice C).
# B: coincide (<= 0.03 dB) con los totales por tap de una fuente independiente (ver docs/LEVEL2.md).
# D y E: transcritas de dos implementaciones abiertas independientes (D: modelo de referencia 802.11n del File
# Exchange de MathWorks, tgn_model.m, y tap_tgn.m; E: channel_tgn_e.m) y contrastadas con los totales por tap
# de una tercera (<= 0.1 dB, redondeo a 1 decimal). No se ha podido leer el documento IEEE desde esta sesion.
# K (LOS, primer tap): B 0 dB, D 3 dB, E 6 dB.
MODELS = {
    "B": dict(
        clusters=[
            (np.arange(0, 50, 10), [0.0, -5.4, -10.8, -16.2, -21.7]),
            (np.arange(20, 90, 10), [-3.2, -6.3, -9.4, -12.5, -15.6, -18.7, -21.8]),
        ],
        k_factor_db=0.0,          # LOS, primer tap
        rms_delay_spread_ns=15.0,  # valor nominal del documento (comprobacion)
    ),
    "D": dict(  # oficina tipica; 3 clusters, 18 taps
        clusters=[
            (np.array([0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 110, 140, 170, 200, 240, 290]),
             [0, -0.9, -1.7, -2.6, -3.5, -4.3, -5.2, -6.1, -6.9, -7.8, -9, -11.1, -13.7, -16.3, -19.3, -23.2]),
            (np.array([110, 140, 170, 200, 240, 290, 340]),
             [-6.6, -9.5, -12.1, -14.7, -17.4, -21.9, -25.5]),
            (np.array([240, 290, 340, 390]),
             [-18.8, -23.2, -25.2, -26.7]),
        ],
        k_factor_db=3.0,
        rms_delay_spread_ns=50.0,
    ),
    "E": dict(  # oficina grande; 4 clusters, 18 taps
        clusters=[
            (np.array([0, 10, 20, 30, 50, 80, 110, 140, 180, 230, 280, 330, 380, 430, 490]),
             [-2.6, -3, -3.5, -3.9, -4.5, -5.6, -6.9, -8.2, -9.8, -11.7, -13.9, -16.1, -18.3, -20.5, -22.9]),
            (np.array([50, 80, 110, 140, 180, 230, 280, 330, 380, 430, 490, 560]),
             [-1.8, -3.2, -4.5, -5.8, -7.1, -9.9, -10.3, -14.3, -14.7, -18.7, -19.9, -22.4]),
            (np.array([180, 230, 280, 330, 380, 430, 490]),
             [-7.9, -9.6, -14.2, -13.8, -18.6, -18.1, -22.8]),
            (np.array([490, 560, 640, 730]),
             [-20.6, -20.5, -20.7, -24.6]),
        ],
        k_factor_db=6.0,
        rms_delay_spread_ns=100.0,
    ),
}


def _cluster_taps(delays: np.ndarray, pw_db, k: int):
    """Taps de un cluster con el espaciado reducido 10/k ns (interpolacion lineal en dB; regla TGac)."""
    d, p = np.asarray(delays, float), np.asarray(pw_db, float)
    out_d, out_p = [], []
    for i in range(d.size):
        out_d.append(d[i]); out_p.append(p[i])
        if i + 1 < d.size:
            for j in range(1, k):
                t = j * TAP_GRID_NS / k
                out_d.append(d[i] + t)
                out_p.append(p[i] + (p[i + 1] - p[i]) * t / (d[i + 1] - d[i]))
    return np.array(out_d), np.array(out_p)


def pdp(model: str = "B", bw_mhz: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """Perfil potencia-retardo SISO: (retardos en s, potencias lineales normalizadas a suma 1)."""
    if model not in MODELS:
        raise NotImplementedError(f"modelo {model} pendiente (implementado: {list(MODELS)})")
    if bw_mhz not in TAP_EXPANSION:
        raise ValueError(f"ancho de banda no valido: {bw_mhz}")
    k = TAP_EXPANSION[bw_mhz]
    acc: dict[float, float] = {}
    for delays, pw_db in MODELS[model]["clusters"]:
        for d, p in zip(*_cluster_taps(delays, pw_db, k)):
            key = round(float(d), 6)
            acc[key] = acc.get(key, 0.0) + 10 ** (p / 10)
    d = np.array(sorted(acc))
    p = np.array([acc[x] for x in d])
    return d * 1e-9, p / p.sum()


def rms_delay_spread(delays: np.ndarray, powers: np.ndarray) -> float:
    p = powers / powers.sum()
    m = np.sum(p * delays)
    return float(np.sqrt(np.sum(p * delays ** 2) - m ** 2))


def freq_correlation(model: str, dfreq: np.ndarray, bw_mhz: int = 20) -> np.ndarray:
    """Correlacion en frecuencia teorica R(df) = E[H(f+df) H*(f)] = sum_l p_l exp(-j2pi df tau_l)
    (NLOS; con LOS se suma la componente del primer tap, que es tau=0 y no cambia R)."""
    d, p = pdp(model, bw_mhz)
    return np.exp(-2j * np.pi * np.outer(np.asarray(dfreq), d)) @ p


@dataclass
class Realization:
    delays: np.ndarray   # s
    gains: np.ndarray    # complejas

    def freq_response(self, tones: np.ndarray, df: float) -> np.ndarray:
        """H_k = sum_l g_l exp(-j 2 pi k df tau_l) en los tonos k (referencia de tiempo: primer tap)."""
        return np.exp(-2j * np.pi * np.outer(np.asarray(tones) * df, self.delays)) @ self.gains

    def impulse_response(self, fs_sim: float) -> np.ndarray:
        """Respuesta discreta a fs_sim. Exige que todos los retardos caigan en la rejilla (sin
        interpolacion fraccionaria: ver docstring de ofdm.py sobre el sobremuestreo)."""
        n = self.delays * fs_sim
        if np.any(np.abs(n - np.round(n)) > 1e-6):
            raise ValueError(f"retardos fuera de la rejilla a {fs_sim/1e6:g} MHz; aumentar el sobremuestreo")
        n = np.round(n).astype(int)
        h = np.zeros(n.max() + 1, complex)
        np.add.at(h, n, self.gains)
        return h

    def apply(self, x: np.ndarray, fs_sim: float) -> np.ndarray:
        """Convolucion lineal (salida de longitud len(x) + L - 1). Se suma tap a tap (el canal es disperso:
        137 taps en 1169 muestras a 320 MHz con U=5); mismo resultado que np.convolve."""
        h = self.impulse_response(fs_sim)
        y = np.zeros(x.size + h.size - 1, complex)
        for n in np.nonzero(h)[0]:
            y[n:n + x.size] += h[n] * x
        return y


class TGaxChannel:
    def __init__(self, model: str = "B", bw_mhz: int = 20, los: bool = False,
                 k_factor_db: float | None = None):
        self.model, self.los, self.bw_mhz = model, los, bw_mhz
        self.delays, self.powers = pdp(model, bw_mhz)
        self.k_db = MODELS[model]["k_factor_db"] if k_factor_db is None else k_factor_db

    def realize(self, rng: np.random.Generator) -> Realization:
        L = self.delays.size
        g = np.sqrt(self.powers / 2) * (rng.standard_normal(L) + 1j * rng.standard_normal(L))
        if self.los:
            K = 10 ** (self.k_db / 10)
            phi = rng.uniform(0, 2 * np.pi)
            g[0] = np.sqrt(self.powers[0]) * (np.sqrt(K / (K + 1)) * np.exp(1j * phi)
                                              + np.sqrt(1 / (K + 1)) * g[0] / np.sqrt(self.powers[0]))
        return Realization(self.delays.copy(), g)
