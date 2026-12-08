"""Validacion del nivel 2 (OFDM EHT SISO + TGax B/D/E; variables MODEL y BW=20|80|320). Sin estimadores.
Salidas: outputs/level2_{BW}mhz_validation_{MODEL}.{csv,png} (MODEL=B|D|E)"""
import csv, os, sys, warnings
sys.path.insert(0, os.path.dirname(__file__))
warnings.filterwarnings("ignore", message="EHT-LTF .*secuencia de sustitucion")
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from wlanbe import (EhtConfig, TGaxChannel, Realization, pdp, rms_delay_spread, freq_correlation,
                    build_packet, receive_packet, add_awgn, ltf_noise_var, qam_mod)

MODEL = os.environ.get("MODEL", "B")   # TGax B, D o E
BW = int(os.environ.get("BW", 20))   # 20, 80 o 320 MHz

out = os.path.join(os.path.dirname(__file__), "..", "outputs"); os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(2026)
cfg = EhtConfig(bw_mhz=BW)
k = cfg.plan["occupied"]
rows = []

# 1) PDP y dispersion de retardo
d, p = pdp(MODEL, BW)
tau = rms_delay_spread(d, p) * 1e9
NOMINAL = {"B": 15, "D": 50, "E": 100}
rows.append(dict(check=f"sigma_tau TGax {MODEL} {BW} MHz (ns)", value=round(tau, 2), reference=f"{NOMINAL[MODEL]} (TGn 03/940r4)"))

# 2) Estadistica del canal en frecuencia (5000 realizaciones)
ch = TGaxChannel(MODEL, bw_mhz=BW)
H = np.array([ch.realize(rng).freq_response(k, cfg.df) for _ in range(5000)])
rows.append(dict(check="E|H|^2", value=round(float(np.mean(abs(H) ** 2)), 4), reference="1"))
lags = np.arange(0, 121)
emp = np.array([np.mean(H[:, L:] * H[:, :H.shape[1] - L].conj()) for L in lags])
th = freq_correlation(MODEL, lags * cfg.df, BW)
rows.append(dict(check="max |R_emp - R_teo|", value=round(float(np.max(abs(emp - th))), 4), reference="~0 (5000 real.)"))

# 3) Y = H X exacto sin ruido (GI 0.8 us)
r = ch.realize(rng)
dsym = qam_mod(rng.integers(0, 4096, (4, cfg.plan["data"].size)), 4096)
pk = build_packet(cfg, dsym)
Yl, Yd = receive_packet(r.apply(pk.waveform, cfg.fs_sim), cfg, 4)
err = np.max(abs(Yd - r.freq_response(k, cfg.df) * pk.data))
rows.append(dict(check="max |Y - HX| sin ruido", value=f"{err:.1e}", reference="< 1e-12"))

# 4) Escala de ruido por tono (datos y LTF 4x/2x) frente a la SNR fijada
snrs = np.arange(0, 41, 5)
flat = Realization(np.array([0.0]), np.array([1.0]))
meas = {}
for name, c in (("datos", cfg), ("LTF 4x", cfg), ("LTF 2x", EhtConfig(bw_mhz=BW, ltf_type=2, gi_us=1.6))):
    m = []
    for snr in snrs:
        e = []
        for _ in range(60):
            pk = build_packet(c, qam_mod(rng.integers(0, 16, (2, c.plan["data"].size)), 16))
            Yl, Yd = receive_packet(add_awgn(flat.apply(pk.waveform, c.fs_sim), c, snr, rng), c, 2)
            e.append(np.mean(abs(Yd - pk.data) ** 2) if name == "datos"
                     else np.mean(abs(Yl - pk.ltf) ** 2) / (ltf_noise_var(c, snr) * 10 ** (snr / 10)))
        m.append(-10 * np.log10(np.mean(e)))
    meas[name] = np.array(m)
    rows.append(dict(check=f"max |SNR_med - SNR| {name} (dB)",
                     value=round(float(np.max(abs(meas[name] - snrs))), 3), reference="< 0.1"))

with open(os.path.join(out, f"level2_{BW}mhz_validation_{MODEL}.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["check", "value", "reference"]); w.writeheader(); w.writerows(rows)
for rw in rows:
    print(f"{rw['check']:<36} {rw['value']!s:>10}   ref: {rw['reference']}")

fig, ax = plt.subplots(2, 2, figsize=(10, 7))
ax[0, 0].stem(d * 1e9, 10 * np.log10(p), bottom=-30); ax[0, 0].set(xlabel="retardo (ns)", ylabel="potencia (dB)",
                                                      title=f"PDP TGax {MODEL} SISO, $\\sigma_\\tau$={tau:.1f} ns")
for i in range(3):
    ax[0, 1].plot(k, 20 * np.log10(abs(H[i])), lw=1)
ax[0, 1].set(xlabel="tono k", ylabel="|H| (dB)", title=f"Realizaciones ({BW} MHz, {k.size} tonos)")
ax[1, 0].plot(lags * cfg.df / 1e6, abs(emp), "o", ms=3, label="empirica")
ax[1, 0].plot(lags * cfg.df / 1e6, abs(th), "-", label="teorica")
ax[1, 0].set(xlabel="$\\Delta f$ (MHz)", ylabel="|R($\\Delta f$)|", title="Correlacion en frecuencia"); ax[1, 0].legend()
for name, m in meas.items():
    ax[1, 1].plot(snrs, m - snrs, "o-", label=name)
ax[1, 1].set(xlabel="SNR fijada (dB)", ylabel="SNR medida - fijada (dB)", ylim=(-0.5, 0.5),
             title="Escala de ruido por tono"); ax[1, 1].legend()
for a in ax.flat: a.grid(alpha=.3)
fig.tight_layout(); fig.savefig(os.path.join(out, f"level2_{BW}mhz_validation_{MODEL}.png"), dpi=150)
