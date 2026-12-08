"""Nivel 2, 20 MHz: resumen entre modelos TGax B/D/E (NLOS), EHT-LTF 4x.
Lee outputs/level2_20mhz_estimators_{M}.csv (cadena completa, sigma^2 estimada) y
outputs/level2_20mhz_dct_adaptive_{M}.csv (variantes SURE con L_max 32/64, evaluacion en frecuencia, equivalente).
Ejecutar antes run_level2_estimators.py y run_level2_dct_adaptive.py con MODEL=B, D y E.
Salidas: outputs/level2_20mhz_summary.{csv,png}
Frontera de Pareto solo con estimadores realizables; el LMMSE ideal (canal y sigma^2 verdaderos) es la cota.
"""
import csv, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.join(os.path.dirname(__file__), "..", "outputs")
MODELS, SNRS = ("B", "D", "E"), (20, 30)


def load(m):
    pts = {}
    with open(os.path.join(OUT, f"level2_20mhz_estimators_{m}.csv")) as fh:
        for r in csv.DictReader(fh):
            if r["rmults"] == "":
                continue
            pts[r["estimador"]] = (float(r["rmults"]), {s: float(r[f"NMSE_{s}dB"]) for s in SNRS})
    with open(os.path.join(OUT, f"level2_20mhz_dct_adaptive_{m}.csv")) as fh:
        for r in csv.DictReader(fh):
            for lm in (32, 64):
                if r["estimador"] == "DCT" and r["regla"] == f"SURE por paquete (L_max={lm})" \
                        and float(r["snr_db"]) in SNRS:
                    name = f"DCT SURE L_max={lm}"
                    pts.setdefault(name, (float(r["rmults_max"]), {}))[1][int(float(r["snr_db"]))] = float(r["nmse_db"])
    return pts


def frontier(items):
    items = sorted(items, key=lambda t: (t[1], t[2]))
    out, best = [], np.inf
    for n, c, v in items:
        if v < best:
            out.append((n, c, v)); best = v
    return out


data = {m: load(m) for m in MODELS}
names = list(dict.fromkeys(n for m in MODELS for n in data[m]))
rows = []
fig, ax = plt.subplots(len(SNRS), len(MODELS), figsize=(16, 9), sharey="row")
mk = dict(zip(names, "os^vDdP*Xph<>"))
for i, snr in enumerate(SNRS):
    for j, m in enumerate(MODELS):
        a = ax[i, j]
        real = [(n, c, v[snr]) for n, (c, v) in data[m].items() if n != "LMMSE ideal"]
        fr = frontier(real)
        for n, c, v in real:
            a.plot(max(c, 1), v, mk[n], ms=7, label=n)
            rows.append(dict(modelo=m, snr_db=snr, estimador=n, rmults=int(c), nmse_db=v,
                             frontera=any(n == f[0] for f in fr)))
        a.step([max(c, 1) for _, c, _ in fr], [v for _, _, v in fr], "k--", where="post", lw=1)
        a.axhline(data[m]["LMMSE ideal"][1][snr], color="k", ls=":", lw=1, label="LMMSE ideal (cota)")
        a.set(xscale="log", title=f"TGax {m}, {snr} dB", xlabel="mult. reales por estimacion (peor caso)")
        if j == 0:
            a.set_ylabel("NMSE (dB)")
        a.grid(alpha=.3, which="both")
ax[1, 0].legend(fontsize=6, loc="lower left", ncol=2)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "level2_20mhz_summary.png"), dpi=150)
with open(os.path.join(OUT, "level2_20mhz_summary.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

for snr in SNRS:
    print(f"\nNMSE (dB) a {snr} dB  [* = frontera de Pareto]")
    print(f"{'estimador':<24}{'mult.':>9}" + "".join(f"{m:>9}" for m in MODELS))
    for n in names:
        if n == "LMMSE ideal":
            continue
        vals = []
        for m in MODELS:
            r = [x for x in rows if x["modelo"] == m and x["snr_db"] == snr and x["estimador"] == n]
            vals.append(f"{r[0]['nmse_db']:.1f}{'*' if r[0]['frontera'] else ' '}" if r else "-")
        c = data[MODELS[0]][n][0]
        print(f"{n:<24}{c:>9,.0f}" + "".join(f"{v:>9}" for v in vals))
    print(f"{'LMMSE ideal (cota)':<24}{data['B']['LMMSE ideal'][0]:>9,.0f}"
          + "".join(f"{data[m]['LMMSE ideal'][1][snr]:>8.1f} " for m in MODELS))
