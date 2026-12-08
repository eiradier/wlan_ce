"""Nivel 2, 20 MHz: L adaptativa para la DCT clasica y la DCT por bloques, con sigma^2 estimada.
TGax {B,D,E} NLOS (variable MODEL), EHT-LTF 4x. Evaluacion en frecuencia (H_LS = H + Z, equivalente exacto a la cadena temporal).
Reglas comparadas:
  - tabla SNR -> L con estadistica ROBUSTA (PDP uniforme [-50 ns, 0.8 us]); sin conocer el canal.
  - tabla SNR -> L ORACULO (PDP verdadero del modelo): cota, usa el canal de prueba.
  - SURE por paquete (solo DCT clasica): L a partir de los propios coeficientes y de sigma^2 estimada.
  - L fija (referencia).
Tablas cada 5 dB (0..40), seleccion por la sigma^2 estimada (segundas diferencias).
Salidas: outputs/level2_20mhz_dct_adaptive_{MODEL}.{csv,png} (MODEL=B|D|E)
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
SNRS = np.arange(0.0, 40.01, 2.5)
GRID = np.arange(0, 41, 5)
L_MAX = 32          # valor recomendado (ver barrido L_MAXES)
L_MAXES = (16, 24, 32, 64)


def sure_cost(lm):
    """Mult. reales en el peor caso (cost.dct_sure); el valor medio (IDCT con la L elegida) es menor."""
    return C.dct_sure(20, L_max=lm).rmults
cfg = EhtConfig()
k, DF, NT = cfg.ltf_tones, cfg.df, cfg.ltf_tones.size
S2_0 = ltf_noise_var(cfg, 0.0)

rng = np.random.default_rng(2028)
ch = TGaxChannel(MODEL)
H = np.array([ch.realize(rng).freq_response(k, DF) for _ in range(N_REAL)])
Zn = (rng.standard_normal(H.shape) + 1j * rng.standard_normal(H.shape)) / np.sqrt(2)
P_H = np.sum(abs(H) ** 2)

# tablas SNR -> L (offline)
e_rob, e_ora = E.dct_coeff_energy(k, DF, "robust"), E.dct_coeff_energy(k, DF, "ideal", model=MODEL)
tab_dct = {name: E.CoeffTable(lambda v, e=e: E.dct_best_L(e, v), GRID, S2_0) for name, e in
           (("robusta", e_rob), ("oraculo", e_ora))}
tab_blk = {name: E.CoeffTable(lambda v, kd=kd: E.dct_blocks_best_L(k, DF, v, kind=kd, **({'model': MODEL} if kd == 'ideal' else {})), GRID, S2_0)
           for name, kd in (("robusta", "robust"), ("oraculo", "ideal"))}
for name in tab_dct:
    print(f"tabla DCT {name}:    ", dict(zip(GRID.tolist(), tab_dct[name].coeffs)))
    print(f"tabla bloques {name}:", dict(zip(GRID.tolist(), tab_blk[name].coeffs)))

# matrices de los estimadores lineales (para aplicar a todos los paquetes de golpe)
Pd = {}
def P_dct(L):
    if L not in Pd:
        Pd[L] = E.linear_estimator_matrix(lambda h: E.dct_full(h, L), NT)
    return Pd[L]
Pb = {L: E.linear_estimator_matrix(lambda h: E.dct_blocks(h, 8, L), NT) for L in (1, 2, 3, 4)}


def nmse_by_L(Hls, Ls, mats):
    Hh = np.empty_like(Hls)
    for L in np.unique(Ls):
        m = Ls == L
        Hh[m] = Hls[m] @ mats(L).T
    return 10 * np.log10(np.sum(abs(Hh - H) ** 2) / P_H)


rows = []
def add(est, rule, snr, nmse, Ls, cst):
    rows.append(dict(estimador=est, regla=rule, snr_db=snr, nmse_db=round(nmse, 2),
                     L_medio=round(float(np.mean(Ls)), 2), L_max=int(np.max(Ls)), rmults_max=cst))

t0 = time.time()
for snr in SNRS:
    Hls = H + np.sqrt(S2_0 * 10 ** (-snr / 10)) * Zn
    s2h = np.array([E.noise_var_diff2(h, k) for h in Hls])
    # DCT clasica
    for name, tab in tab_dct.items():
        Ls = np.array([tab.select(v) for v in s2h])
        add("DCT", f"tabla {name}", snr, nmse_by_L(Hls, Ls, P_dct), Ls,
            C.dct_full(20, L=int(max(tab.coeffs))).rmults)
    for lm in L_MAXES:
        Ls = np.array([E.dct_sure_L(h, v, lm) for h, v in zip(Hls, s2h)])
        add("DCT", f"SURE por paquete (L_max={lm})", snr, nmse_by_L(Hls, Ls, P_dct), Ls, sure_cost(lm))
    for L in (8, 16, 31):
        add("DCT", f"L fija {L}", snr, nmse_by_L(Hls, np.full(N_REAL, L), P_dct), [L], C.dct_full(20, L=L).rmults)
    # DCT por bloques
    for name, tab in tab_blk.items():
        Ls = np.array([tab.select(v) for v in s2h])
        add("DCT bloques B=8", f"tabla {name}", snr, nmse_by_L(Hls, Ls, Pb.get), Ls, C.dct_blocks(20).rmults)
    Ls = np.array([E.dct_blocks_sure_L(h, v, 8, (1, 2, 3)) for h, v in zip(Hls, s2h)])
    add("DCT bloques B=8", "SURE por paquete", snr, nmse_by_L(Hls, Ls, Pb.get), Ls,
        C.dct_blocks_sure(20).rmults)
    for L in (1, 2):
        add("DCT bloques B=8", f"L fija {L}", snr, nmse_by_L(Hls, np.full(N_REAL, L), Pb.get), [L],
            C.dct_blocks(20).rmults)
    # referencias
    add("LS", "-", snr, 10 * np.log10(np.sum(abs(Hls - H) ** 2) / P_H), [0], 0)
    W = E.lmmse_matrix(k, DF, S2_0 * 10 ** (-snr / 10), "ideal", model=MODEL)
    add("LMMSE ideal", "-", snr, 10 * np.log10(np.sum(abs(Hls @ W.T - H) ** 2) / P_H), [0], C.lmmse_full(20).rmults)
    print(f"SNR {snr:4.1f} dB ({time.time() - t0:.0f} s)")

out = os.path.join(os.path.dirname(__file__), "..", "outputs"); os.makedirs(out, exist_ok=True)
with open(os.path.join(out, f"level2_20mhz_dct_adaptive_{MODEL}.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
def series(est, rule, key="nmse_db"):
    rr = [r for r in rows if r["estimador"] == est and r["regla"] == rule]
    return [r["snr_db"] for r in rr], [r[key] for r in rr]
for est, rule, st in (("LS", "-", "k:"), ("LMMSE ideal", "-", "k--"),
                      ("DCT", "L fija 8", "-"), ("DCT", "L fija 16", "-"), ("DCT", "L fija 31", "-"),
                      ("DCT", "tabla robusta", "o-"), ("DCT", "tabla oraculo", "s-"),
                      ("DCT", f"SURE por paquete (L_max={L_MAX})", "^-")):
    ax[0].plot(*series(est, rule), st, ms=3, lw=1.2, label=f"{est} {rule}".strip(" -"))
ax[0].set(xlabel="SNR (dB)", ylabel="NMSE (dB)", title="DCT clasica: L fija vs adaptativa (sigma^2 estimada)")
for est, rule, st in (("LS", "-", "k:"), ("LMMSE ideal", "-", "k--"), ("DCT bloques B=8", "L fija 1", "-"),
                      ("DCT bloques B=8", "L fija 2", "-"), ("DCT bloques B=8", "tabla robusta", "o-"),
                      ("DCT bloques B=8", "tabla oraculo", "s-"), ("DCT bloques B=8", "SURE por paquete", "^-")):
    ax[1].plot(*series(est, rule), st, ms=3, lw=1.2, label=f"{est} {rule}".strip(" -"))
ax[1].set(xlabel="SNR (dB)", ylabel="NMSE (dB)", title="DCT por bloques B=8: L fija vs adaptativa")
for rule, st in (("tabla robusta", "o-"), ("tabla oraculo", "s-"), (f"SURE por paquete (L_max={L_MAX})", "^-")):
    ax[2].plot(*series("DCT", rule, "L_medio"), st, ms=3, label=f"DCT {rule}")
ax[2].set(xlabel="SNR (dB)", ylabel="L media", yscale="log", title="L elegida (media por paquete)")
for a in ax: a.grid(alpha=.3, which="both"); a.legend(fontsize=6)
fig.tight_layout(); fig.savefig(os.path.join(out, f"level2_20mhz_dct_adaptive_{MODEL}.png"), dpi=150)

print(f"\n{'regla':<44}" + "".join(f"{s:>7.0f}" for s in SNRS[::4]) + "   NMSE dB | L media")
for est in ("DCT", "DCT bloques B=8", "LS", "LMMSE ideal"):
    for rule in dict.fromkeys(r["regla"] for r in rows if r["estimador"] == est):
        x, y = series(est, rule); _, Lm = series(est, rule, "L_medio")
        print(f"{(est + ' ' + rule)[:44]:<44}" + "".join(f"{v:>7.1f}" for v in y[::4])
              + " | " + " ".join(f"{v:g}" for v in Lm[::4]))
