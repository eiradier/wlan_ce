"""Nivel 2: canal TGax (SISO), estatico por paquete.

Estado: modelo B a 20 MHz. D/E y anchos > 20 MHz pendientes.

Fuente del perfil: TGn 802.11-03/940r4 (Erceg et al.), que TGax (802.11-14/0882) reutiliza para los
modelos B-F. VERIFICAR tabla y version de 14/0882. Para 20 MHz la resolucion de taps es 10 ns
(la modificacion TGac 802.11-09/0308 reduce el espaciado solo para > 40 MHz; VERIFICAR para TGax).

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

# Clusters: (retardos ns, potencias dB). TGn 03/940r4, VERIFICAR.
MODELS = {
    "B": dict(
        clusters=[
            (np.arange(0, 50, 10), [0.0, -5.4, -10.8, -16.2, -21.7]),
            (np.arange(20, 90, 10), [-3.2, -6.3, -9.4, -12.5, -15.6, -18.7, -21.8]),
        ],
        k_factor_db=0.0,          # LOS, primer tap
        rms_delay_spread_ns=15.0,  # valor nominal del documento (comprobacion)
    ),
}


def pdp(model: str = "B") -> tuple[np.ndarray, np.ndarray]:
    """Perfil potencia-retardo SISO: (retardos en s, potencias lineales normalizadas a suma 1)."""
    if model not in MODELS:
        raise NotImplementedError(f"modelo {model} pendiente (implementado: {list(MODELS)})")
    acc: dict[float, float] = {}
    for delays, pw_db in MODELS[model]["clusters"]:
        for d, p in zip(delays, pw_db):
            acc[float(d)] = acc.get(float(d), 0.0) + 10 ** (p / 10)
    d = np.array(sorted(acc))
    p = np.array([acc[k] for k in d])
    return d * 1e-9, p / p.sum()


def rms_delay_spread(delays: np.ndarray, powers: np.ndarray) -> float:
    p = powers / powers.sum()
    m = np.sum(p * delays)
    return float(np.sqrt(np.sum(p * delays ** 2) - m ** 2))


def freq_correlation(model: str, dfreq: np.ndarray) -> np.ndarray:
    """Correlacion en frecuencia teorica R(df) = E[H(f+df) H*(f)] = sum_l p_l exp(-j2pi df tau_l)
    (NLOS; con LOS se suma la componente del primer tap, que es tau=0 y no cambia R)."""
    d, p = pdp(model)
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
        """Convolucion lineal (salida de longitud len(x) + L - 1)."""
        return np.convolve(x, self.impulse_response(fs_sim))


class TGaxChannel:
    def __init__(self, model: str = "B", bw_mhz: int = 20, los: bool = False,
                 k_factor_db: float | None = None):
        if bw_mhz != 20:
            raise NotImplementedError("canal TGax solo a 20 MHz por ahora (resolucion de taps > 40 MHz pendiente)")
        self.model, self.los = model, los
        self.delays, self.powers = pdp(model)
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
