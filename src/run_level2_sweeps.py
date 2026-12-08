"""Nivel 2, 20 MHz: barridos de parametros de los estimadores clasicos y efecto de sigma^2 estimada.
TGax {B,D,E} NLOS (variable MODEL), EHT-LTF 4x (1 simbolo). Evaluacion en frecuencia: H_LS = H + Z, Z ~ CN(0, sigma^2), equivalente
exacto a la cadena temporal (tests/test_link.py). Salidas: outputs/level2_20mhz_sweeps_{MODEL}.{csv,png} (MODEL=B|D|E)
"""
import csv, os, sys, time, warnings
sys.path.insert(0, os.path.dirname(__file__))
warnings.filterwarnings("ignore", message="EHT-LTF .*secuencia de sustitucion")
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cost as C
from wlanbe import EhtConfig, TGaxChannel, ltf_noise_var
from wlanbe import estimators as E

MODEL = os.environ.get("MODEL", "B")   # TGax B, D o E

N_REAL = int(os.environ.get("N_REAL", 2000))
SNRS = [10.0, 20.0, 30.0, 40.0]
cfg = EhtConfig()
k, DF, NT = cfg.ltf_tones, cfg.df, cfg.ltf_tones.size
S2_0 = ltf_noise_var(cfg, 0.0)

rng = np.random.default_rng(2027)
ch = TGaxChannel(MODEL)
H = np.array([ch.realize(rng).freq_response(k, DF) for _ in range(N_REAL)])
Zn = (rng.standard_normal(H.shape) + 1j * rng.standard_normal(H.shape)) / np.sqrt(2)   # ruido unitario
P_H = np.sum(abs(H) ** 2)


def nmse_db(f, snr, per_packet=False):
    """f(h_ls) -> h_hat (o f(h_ls, s2_hat) si per_packet)."""
    Hls = H + np.sqrt(S2_0 * 10 ** (-snr / 10)) * Zn
    if per_packet:
        Hh = np.array([f(h, E.noise_var_diff2(h, k)) for h in Hls])
    else:
        Hh = np.array([f(h) for h in Hls]) if not hasattr(f, "matrix") else Hls @ f.matrix.T
    return 10 * np.log10(np.sum(abs(Hh - H) ** 2) / P_H)


class Mat:   # envoltorio para aplicar una matriz a todas las realizaciones de golpe
    def __init__(self, W): self.matrix = W


rows = []
def add(family, param, value, snr, nmse, cost):
    rows.append(dict(familia=family, parametro=param, valor=value, snr_db=snr, nmse_db=round(nmse, 2),
                     rmults=cost.rmults if cost else "", radds=cost.radds if cost else "",
                     mem_words=cost.mem_words if cost else ""))

t0 = time.time()
# ---------------------------------------------------------------- barridos (sigma^2 conocida)
for snr in SNRS:
    s2 = S2_0 * 10 ** (-snr / 10)
    add("LS", "-", 0, snr, nmse_db(lambda h: h, snr), C.ls_pm1(20))
    add("LMMSE ideal", "-", 0, snr, nmse_db(Mat(E.lmmse_matrix(k, DF, s2, "ideal", model=MODEL)), snr), C.lmmse_full(20))
    for tm in (0.4, 0.8, 1.6):
        add("LMMSE robusto", "tau_max_us", tm, snr,
            nmse_db(Mat(E.lmmse_matrix(k, DF, s2, "robust", tau_max=tm * 1e-6)), snr), C.lmmse_full(20))
    for tmin in (0, -25, -50, -100):
        add("LMMSE robusto tau_max 0.8 us", "tau_min_ns", tmin, snr,
            nmse_db(Mat(E.lmmse_matrix(k, DF, s2, "robust", tau_min=tmin * 1e-9)), snr), C.lmmse_full(20))
    for K in (3, 5, 7, 9, 13, 17, 25, 33):
        w = E.wiener_fir_coeffs(K, DF, s2, "robust")
        add("Wiener FIR", "K", K, snr, nmse_db(lambda h: E.wiener_fir(h, w), snr), C.wiener_fir(20, K=K))
    for L in (8, 12, 16, 24, 32, 48, 64):
        add("DFT", "L (pre=L/4)", L, snr, nmse_db(lambda h: E.dft_truncation(h, k, 256, L, L // 4), snr),
            C.dft_trunc(20, L=L))
    for pre in (0, 1, 2, 4, 6, 8):
        add("DFT L=16", "pre", pre, snr, nmse_db(lambda h: E.dft_truncation(h, k, 256, 16, pre), snr),
            C.dft_trunc(20, L=16))
    for L in (8, 12, 16, 24, 31, 48, 64, 96):
        add("DCT", "L", L, snr, nmse_db(lambda h: E.dct_full(h, L), snr), C.dct_full(20, L=L))
    nb0 = C.n_dct_blocks(NT)
    for L in (1, 2, 3, 4):
        for nb, tag in ((nb0, "min"), (2 * int(np.ceil(NT / 8)), "50%")):
            add(f"DCT bloques B=8 solape {tag}", "L", L, snr,
                nmse_db(lambda h: E.dct_blocks(h, 8, L, nb), snr), C.dct_blocks(20, n_blocks=nb))
    for B in (4, 16):   # coste de Mod. Lee solo conocido para B=8 -> sin coste
        for L in (1, 2, 4):
            if L <= B:
                add(f"DCT bloques B={B} solape min", "L", L, snr,
                    nmse_db(lambda h: E.dct_blocks(h, B, L), snr), None)
    print(f"barridos {snr:.0f} dB ({time.time() - t0:.0f} s)")

# ---------------------------------------------------------------- sigma^2 estimada (tabla por SNR)
# Rejilla fina de SNR (paso 2.5 dB): con las SNR de la tabla (multiplos de 5/10 dB) la seleccion seria siempre
# exacta y no se veria el efecto del paso; el peor caso es a mitad de camino entre puntos.
SNRS_FINE = np.arange(10.0, 40.01, 2.5)


def nmse_table(apply, tab, snr):
    Hls = H + np.sqrt(S2_0 * 10 ** (-snr / 10)) * Zn
    idx = np.array([id(tab.select(E.noise_var_diff2(h, k))) for h in Hls])
    Hh = np.empty_like(Hls)
    for c in tab.coeffs:
        m = idx == id(c)
        if m.any():
            Hh[m] = apply(c, Hls[m])
    return 10 * np.log10(np.sum(abs(Hh - H) ** 2) / P_H)


for name, fac, cst, apply in (
    ("LMMSE robusto", lambda v: E.lmmse_matrix(k, DF, v, "robust"), C.lmmse_full(20),
     lambda W, X: X @ W.T),
    ("Wiener FIR K=9", lambda v: E.wiener_fir_coeffs(9, DF, v, "robust"), C.wiener_fir(20, K=9),
     lambda w, X: np.array([E.wiener_fir(h, w) for h in X])),
):
    tabs = {step: E.CoeffTable(fac, np.arange(0, 41, step), S2_0) for step in (1, 5, 10)}
    fixed = {ds: fac(S2_0 * 10 ** (-ds / 10)) for ds in (20, 30, 40)}
    for snr in SNRS_FINE:
        Hls = H + np.sqrt(S2_0 * 10 ** (-snr / 10)) * Zn
        g = fac(S2_0 * 10 ** (-snr / 10))
        add(f"{name} sigma2", "genie", 0, snr, 10 * np.log10(np.sum(abs(apply(g, Hls) - H) ** 2) / P_H), cst)
        for step, tab in tabs.items():
            add(f"{name} sigma2", "estimada, paso tabla dB", step, snr, nmse_table(apply, tab, snr), cst)
        for ds, f in fixed.items():
            add(f"{name} sigma2", "fija, SNR diseno dB", ds, snr,
                10 * np.log10(np.sum(abs(apply(f, Hls) - H) ** 2) / P_H), cst)
    print(f"sigma2 {name} ({time.time() - t0:.0f} s)")

out = os.path.join(os.path.dirname(__file__), "..", "outputs"); os.makedirs(out, exist_ok=True)
with open(os.path.join(out, f"level2_20mhz_sweeps_{MODEL}.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def sel(fam, param=None):
    return [r for r in rows if r["familia"] == fam and (param is None or r["parametro"] == param)]


def curve(ax, fam, param, label=None):
    for snr in SNRS:
        rr = [r for r in sel(fam, param) if r["snr_db"] == snr]
        ax.plot([r["valor"] for r in rr], [r["nmse_db"] for r in rr], "o-", ms=3, label=f"{snr:.0f} dB")
    ax.set(xlabel=param, ylabel="NMSE (dB)", title=label or fam)


fig, ax = plt.subplots(2, 3, figsize=(16, 9))
curve(ax[0, 0], "Wiener FIR", "K", "Wiener FIR (diseno robusto)")
curve(ax[0, 1], "DFT", "L (pre=L/4)", "Truncacion DFT")
curve(ax[0, 2], "DCT", "L", "DCT clasica")
curve(ax[1, 0], "DCT bloques B=8 solape min", "L", "DCT bloques B=8 (solape minimo)")
for a in ax[0, :].tolist() + [ax[1, 0]]:
    a.legend(fontsize=7, title="SNR", title_fontsize=7)
# sigma^2 estimada: perdida respecto a sigma^2 conocida
a = ax[1, 1]
for fam, m in (("LMMSE robusto sigma2", "o"), ("Wiener FIR K=9 sigma2", "s")):
    g = {r["snr_db"]: r["nmse_db"] for r in sel(fam, "genie")}
    for param, vals, ls_ in (("estimada, paso tabla dB", (1, 5, 10), "--"), ("fija, SNR diseno dB", (30,), ":")):
        for v in vals:
            rr = [r for r in sel(fam, param) if r["valor"] == v]
            a.plot([r["snr_db"] for r in rr], [r["nmse_db"] - g[r["snr_db"]] for r in rr], marker=m, ls=ls_, ms=3,
                   label=f"{fam.split(' sigma2')[0]}: {param} {v:g}")
a.set(xlabel="SNR (dB)", ylabel="NMSE - NMSE(sigma^2 conocida) (dB)", title="Coste de no conocer sigma^2")
a.legend(fontsize=6)
# Pareto a 30 dB
a = ax[1, 2]
# El LMMSE ideal (canal y sigma^2 verdaderos) es una cota, no un estimador realizable: va como referencia,
# fuera de la frontera (si no, "domina" al LMMSE robusto, que tiene el mismo coste).
ideal30 = [r["nmse_db"] for r in rows if r["familia"] == "LMMSE ideal" and r["snr_db"] == 30.0][0]
a.axhline(ideal30, color="k", ls=":", lw=1, label="LMMSE ideal (cota)")
pts = [r for r in rows if r["snr_db"] == 30.0 and r["rmults"] != "" and "sigma2" not in r["familia"]
       and r["familia"] not in ("DFT L=16", "LMMSE ideal")]
fams = sorted({r["familia"] for r in pts})
for fam in fams:
    rr = [r for r in pts if r["familia"] == fam]
    a.plot([max(r["rmults"], 1) for r in rr], [r["nmse_db"] for r in rr], "o", ms=4, label=fam)
pts.sort(key=lambda r: (r["rmults"], r["nmse_db"]))
front, best = [], np.inf
for r in pts:
    if r["nmse_db"] < best:
        front.append(r); best = r["nmse_db"]
a.step([max(r["rmults"], 1) for r in front], [r["nmse_db"] for r in front], "k--", where="post", lw=1,
       label="frontera")
a.set(xscale="log", xlabel="mult. reales por estimacion", ylabel="NMSE (dB)", title="Pareto a 30 dB (sigma^2 conocida)")
a.legend(fontsize=6)
for a in ax.flat: a.grid(alpha=.3, which="both")
fig.tight_layout(); fig.savefig(os.path.join(out, f"level2_20mhz_sweeps_{MODEL}.png"), dpi=150)

print(f"\nFrontera de Pareto a 30 dB (estimadores realizables; LMMSE ideal = cota {ideal30:.1f} dB):")
for r in front:
    print(f"  {r['familia']:<30} {r['parametro']}={r['valor']:<6} {r['rmults']:>9,} mult.  {r['nmse_db']:6.1f} dB")
