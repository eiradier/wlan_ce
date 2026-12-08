"""Nivel 2: capa OFDM de 802.11be (EHT), SISO.

Estado: 20, 80 y 320 MHz (RU de todo el canal: 242, 996 y 4x996 tonos). 40 y 160 MHz no se usan en
el benchmark (160 MHz sale de la misma regla que 320, pero no se ha validado).

Convenciones (declaradas):
  - Indices de tono k = -N/2 .. N/2-1 (DC en k=0); espaciado df = Fs/N = 78.125 kHz.
  - Normalizacion: cada simbolo OFDM tiene potencia media temporal 1 (E|x[n]|^2 = 1) con
    simbolos de tono de potencia unidad: x[n] = (1/sqrt(Ntonos)) * sum_k X_k exp(j2pi k n / N).
    El demodulador invierte exactamente esta escala, de modo que Y_k = H_k X_k + Z_k.
  - SNR definida POR TONO ACTIVO tras la demodulacion (como en los ejemplos de MATLAB WLAN Toolbox:
    SNR_tiempo = SNR_tono - 10 log10(Nfft/Ntonos)). Ver add_awgn().
  - Sobremuestreo U (por defecto 5): la forma de onda se genera a U*Fs por IFFT con relleno de ceros
    (interpolacion ideal de banda limitada). Con U=5 a 20 MHz la rejilla es de 10 ns, la de los taps
    TGn/TGax, de modo que el canal multicamino tiene retardos ENTEROS y su respuesta en los tonos es la
    analitica sin error de interpolacion. El receptor hace FFT de N*U puntos y se queda con los tonos de
    la banda (filtro ideal + diezmado).
  - Sincronismo perfecto (tiempo y frecuencia), sin CFO ni ruido de fase. Paquete reducido: solo
    EHT-LTF + simbolos de datos (los campos pre-EHT no intervienen en la estimacion SISO del campo de datos).
  - LTF de compresion c = 4/tipo: 4x -> todos los tonos, simbolo de 12.8 us; 2x -> tonos multiplo de 2,
    6.4 us; 1x -> multiplo de 4, 3.2 us. La IFFT/FFT se hace de N*U/c puntos.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import os
import warnings

import numpy as np

# Frecuencia de muestreo nominal (MHz) = ancho de banda; FFT por ancho de banda (802.11ax/be, df = 78.125 kHz)
FFT_SIZE = {20: 256, 40: 512, 80: 1024, 160: 2048, 320: 4096}
VALIDATED_BW = (20, 80, 320)

# GI permitidos en el campo de datos EHT (us)
DATA_GI_US = (0.8, 1.6, 3.2)
# Combinaciones (tipo LTF, GI) de EHT-LTF. VERIFICAR contra 802.11be-2024, 36.3.12.10.
# 1x es de HE (802.11ax); en EHT se entiende que no existe -> solo con strict=False.
EHT_LTF_GI_ALLOWED = {(2, 0.8), (2, 1.6), (4, 0.8), (4, 3.2)}

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data")


def _check_bw(bw: int) -> None:
    if bw not in FFT_SIZE:
        raise ValueError(f"ancho de banda no valido: {bw}")
    if bw not in VALIDATED_BW:
        raise NotImplementedError(
            f"{bw} MHz no implementado en el benchmark (validados: {VALIDATED_BW})")


# --------------------------------------------------------------------------- plan de tonos
def _ru996(offset: int = 0) -> np.ndarray:
    """RU de 996 tonos de un segmento de 80 MHz centrado en `offset`: offset + (-500..-3, 3..500)."""
    return offset + np.r_[-500:-2, 3:501]


# Pilotos del RU996 (802.11ax/be; son los pilotos de los RU242 que lo forman). VERIFICAR contra la norma:
# una fuente de patente da +-18, +-86, +-152, +-220 en lugar de +-24, +-92, +-158, +-226. Solo cambia que
# 8 de los 996 tonos cuenten como datos o como pilotos (no afecta a la estimacion: se estima en el LTF).
_P996 = np.array([24, 92, 158, 226, 266, 334, 400, 468])
_P996 = np.r_[-_P996[::-1], _P996]
_SEG80 = {80: (0,), 160: (-512, 512), 320: (-1536, -512, 512, 1536)}


def tone_plan(bw: int = 20) -> dict:
    """Plan de tonos del RU que ocupa todo el canal (SISO, SU). VERIFICAR numeracion de tablas.

    20 MHz, RU242 (802.11ax 27.3.2.2 / 802.11be 36.3.2):
      ocupados -122..-2, 2..122 (242); nulos DC -1,0,1; guardas -128..-123 (6) y 123..127 (5);
      pilotos +-22, +-48, +-90, +-116 (8); datos 234.
    80 MHz, RU996: ocupados -500..-3, 3..500 (996); DC -2..2; guardas 12/11; 16 pilotos; datos 980.
    160/320 MHz, 2x996 / 4x996: un RU996 por segmento de 80 MHz desplazado +-512 (160) o +-512, +-1536 (320);
      pilotos = pilotos del RU996 desplazados igual. 320 MHz: 3984 ocupados, 64 pilotos, 3920 datos;
      DC -11..11 y huecos de 5 tonos entre segmentos.
    """
    _check_bw(bw)
    if bw == 20:
        occupied = np.r_[-122:-1, 2:123]
        pilots = np.array([-116, -90, -48, -22, 22, 48, 90, 116])
    else:
        occupied = np.concatenate([_ru996(o) for o in _SEG80[bw]])
        pilots = np.concatenate([o + _P996 for o in _SEG80[bw]])
    data = np.setdiff1d(occupied, pilots)
    return dict(nfft=FFT_SIZE[bw], occupied=occupied, pilots=pilots, data=data)


def ltf_tones(bw: int = 20, ltf_type: int = 4) -> np.ndarray:
    """Tonos con energia en el EHT-LTF: los ocupados que son multiplo de c = 4/ltf_type.
    20 MHz: 4x -> 242 tonos; 2x -> 122 (pares); 1x -> 60 (multiplos de 4). 4x a 80/320 MHz: los 996/3984
    ocupados. VERIFICAR bordes en la norma."""
    c = _compression(ltf_type)
    occ = tone_plan(bw)["occupied"]
    return occ[occ % c == 0]


def _compression(ltf_type: int) -> int:
    if ltf_type not in (1, 2, 4):
        raise ValueError("ltf_type debe ser 1, 2 o 4")
    return 4 // ltf_type


def ltf_sequence(bw: int = 20, ltf_type: int = 4) -> np.ndarray:
    """Valores +-1 del EHT-LTF en ltf_tones().

    PENDIENTE: la secuencia de la norma (EHT-LTF = HE-LTF para 20 MHz, 802.11ax Ec. 27-xx) no esta
    transcrita. Si existe data/eht_ltf_{bw}mhz_{ltf_type}x.npy (vector +-1 en el orden de ltf_tones)
    se usa ese fichero; si no, una secuencia +-1 pseudoaleatoria DETERMINISTA (semilla fija) y se avisa.
    Para LS/LMMSE/NMSE con |X_k| = 1 los valores concretos no afectan; solo cambian el PAPR.
    """
    tones = ltf_tones(bw, ltf_type)
    path = os.path.join(DATA_DIR, f"eht_ltf_{bw}mhz_{ltf_type}x.npy")
    if os.path.exists(path):
        seq = np.load(path).astype(complex)
        if seq.shape != tones.shape or not np.allclose(np.abs(seq), 1):
            raise ValueError(f"{path}: se esperaban {tones.size} valores +-1")
        return seq
    warnings.warn(f"EHT-LTF {ltf_type}x {bw} MHz: secuencia de sustitucion (no la de la norma)",
                  stacklevel=2)
    rng = np.random.default_rng(1000 * bw + ltf_type)
    return rng.choice([-1.0, 1.0], size=tones.size).astype(complex)


# --------------------------------------------------------------------------- configuracion
@dataclass(frozen=True)
class EhtConfig:
    bw_mhz: int = 20
    gi_us: float = 0.8          # GI de los simbolos de datos
    ltf_type: int = 4           # 4x, 2x (1x solo HE, strict=False)
    ltf_gi_us: float | None = None   # None -> igual que gi_us
    n_ltf: int = 1              # simbolos EHT-LTF (SISO: 1; >1 permite promediar)
    oversampling: int = 5       # U; 5 -> rejilla de 10 ns a 20 MHz
    strict: bool = True

    def __post_init__(self):
        _check_bw(self.bw_mhz)
        if self.gi_us not in DATA_GI_US:
            raise ValueError(f"GI de datos {self.gi_us} us no valido {DATA_GI_US}")
        _compression(self.ltf_type)
        if self.strict and (self.ltf_type, self.ltf_gi) not in EHT_LTF_GI_ALLOWED:
            raise ValueError(f"EHT-LTF {self.ltf_type}x con GI {self.ltf_gi} us no permitido en EHT")
        if self.oversampling < 1 or self.n_ltf < 1:
            raise ValueError("oversampling y n_ltf deben ser >= 1")

    @property
    def ltf_gi(self) -> float:
        return self.gi_us if self.ltf_gi_us is None else self.ltf_gi_us

    @property
    def nfft(self) -> int:
        return FFT_SIZE[self.bw_mhz]

    @property
    def fs(self) -> float:
        """Frecuencia de muestreo nominal (Hz)."""
        return self.bw_mhz * 1e6

    @property
    def fs_sim(self) -> float:
        """Frecuencia de la forma de onda simulada (Hz) = U * Fs."""
        return self.fs * self.oversampling

    @property
    def df(self) -> float:
        return self.fs / self.nfft

    def gi_samples(self, gi_us: float) -> int:
        """Muestras de GI a la tasa simulada."""
        n = gi_us * 1e-6 * self.fs_sim
        if abs(n - round(n)) > 1e-9:
            raise ValueError("GI no entero en muestras")
        return int(round(n))

    @property
    def plan(self) -> dict:
        return tone_plan(self.bw_mhz)

    @property
    def ltf_tones(self) -> np.ndarray:
        return ltf_tones(self.bw_mhz, self.ltf_type)

    @property
    def ltf_len(self) -> int:
        return self.nfft * self.oversampling // _compression(self.ltf_type) + self.gi_samples(self.ltf_gi)

    @property
    def data_len(self) -> int:
        return self.nfft * self.oversampling + self.gi_samples(self.gi_us)


# --------------------------------------------------------------------------- (de)modulacion
def ofdm_modulate(values: np.ndarray, tones: np.ndarray, nfft: int, U: int = 1, c: int = 1,
                  n_gi: int = 0) -> np.ndarray:
    """Un simbolo OFDM. values[i] va al tono tones[i] (multiplo de c). Devuelve GI + simbolo
    de longitud nfft*U/c muestras, potencia media 1 si |values| = 1."""
    tones = np.asarray(tones)
    if np.any(tones % c):
        raise ValueError("tonos no multiplo de la compresion")
    M = nfft * U // c
    X = np.zeros(M, complex)
    X[(tones // c) % M] = values
    x = np.fft.ifft(X) * M / np.sqrt(tones.size)
    return np.concatenate([x[M - n_gi:], x]) if n_gi else x


def ofdm_demodulate(y: np.ndarray, tones: np.ndarray, nfft: int, U: int = 1, c: int = 1,
                    n_gi: int = 0) -> np.ndarray:
    """Inversa de ofdm_modulate: quita el GI, FFT de nfft*U/c y devuelve los tonos pedidos."""
    tones = np.asarray(tones)
    M = nfft * U // c
    if y.size != M + n_gi:
        raise ValueError(f"longitud {y.size} != {M + n_gi}")
    Y = np.fft.fft(y[n_gi:]) * np.sqrt(tones.size) / M
    return Y[(tones // c) % M]


@dataclass
class Packet:
    waveform: np.ndarray        # a U*Fs
    ltf: np.ndarray             # (n_ltf, n_ltf_tones) simbolos transmitidos
    data: np.ndarray            # (n_sym, n_occupied) simbolos transmitidos (datos + pilotos)
    cfg: EhtConfig = field(repr=False)


def build_packet(cfg: EhtConfig, data_syms: np.ndarray, pilot_value: complex = 1.0) -> Packet:
    """EHT-LTF x n_ltf + simbolos de datos.

    data_syms: (n_sym, n_data_tones) en el orden de plan['data'].
    Pilotos: valor fijo pilot_value. SIMPLIFICACION (PENDIENTE): sin secuencia de pilotos ni polaridad
    de la norma; irrelevante con canal estatico y sin CFO/ruido de fase.
    """
    plan = cfg.plan
    data_syms = np.atleast_2d(data_syms)
    if data_syms.shape[1] != plan["data"].size:
        raise ValueError(f"se esperaban {plan['data'].size} tonos de datos")
    occ = plan["occupied"]
    pos_data = np.searchsorted(occ, plan["data"])
    pos_pil = np.searchsorted(occ, plan["pilots"])
    full = np.empty((data_syms.shape[0], occ.size), complex)
    full[:, pos_data] = data_syms
    full[:, pos_pil] = pilot_value

    U, N, c = cfg.oversampling, cfg.nfft, _compression(cfg.ltf_type)
    seq = ltf_sequence(cfg.bw_mhz, cfg.ltf_type)
    ltf = np.tile(seq, (cfg.n_ltf, 1))
    parts = [ofdm_modulate(s, cfg.ltf_tones, N, U, c, cfg.gi_samples(cfg.ltf_gi)) for s in ltf]
    parts += [ofdm_modulate(s, occ, N, U, 1, cfg.gi_samples(cfg.gi_us)) for s in full]
    return Packet(np.concatenate(parts), ltf, full, cfg)


def receive_packet(y: np.ndarray, cfg: EhtConfig, n_sym: int) -> tuple[np.ndarray, np.ndarray]:
    """Demodula un paquete (tiempo perfecto: la ventana FFT empieza al final de cada GI).
    Devuelve (Y_ltf (n_ltf, n_ltf_tones), Y_data (n_sym, n_occupied)). Ignora muestras sobrantes
    al final (cola del canal)."""
    U, N, c = cfg.oversampling, cfg.nfft, _compression(cfg.ltf_type)
    need = cfg.n_ltf * cfg.ltf_len + n_sym * cfg.data_len
    if y.size < need:
        raise ValueError("forma de onda demasiado corta")
    Yl, Yd, p = [], [], 0
    for _ in range(cfg.n_ltf):
        Yl.append(ofdm_demodulate(y[p:p + cfg.ltf_len], cfg.ltf_tones, N, U, c,
                                  cfg.gi_samples(cfg.ltf_gi)))
        p += cfg.ltf_len
    for _ in range(n_sym):
        Yd.append(ofdm_demodulate(y[p:p + cfg.data_len], cfg.plan["occupied"], N, U, 1,
                                  cfg.gi_samples(cfg.gi_us)))
        p += cfg.data_len
    return np.array(Yl), np.array(Yd).reshape(n_sym, -1)


# --------------------------------------------------------------------------- ruido
def noise_var_sim(cfg: EhtConfig, snr_db: float) -> float:
    """Varianza por muestra (a U*Fs) que da SNR = snr_db POR TONO ACTIVO en los simbolos de datos.
    Con la escala del demodulador, var_tono = Ntonos * sigma^2 / (N*U) = 1/SNR."""
    n_occ = cfg.plan["occupied"].size
    return cfg.nfft * cfg.oversampling / (n_occ * 10 ** (snr_db / 10))


def add_awgn(y: np.ndarray, cfg: EhtConfig, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """AWGN complejo blanco a la tasa simulada. En los tonos del EHT-LTF la varianza resultante es
    (c * n_ltf_tones / n_occupied) / SNR (= 1/SNR en 4x; 122*2/242 en 2x)."""
    s2 = noise_var_sim(cfg, snr_db)
    return y + np.sqrt(s2 / 2) * (rng.standard_normal(y.shape) + 1j * rng.standard_normal(y.shape))


def ltf_noise_var(cfg: EhtConfig, snr_db: float) -> float:
    """Varianza de ruido por tono en el EHT-LTF demodulado (util para estimadores/validacion)."""
    c = _compression(cfg.ltf_type)
    return c * cfg.ltf_tones.size / cfg.plan["occupied"].size / 10 ** (snr_db / 10)
