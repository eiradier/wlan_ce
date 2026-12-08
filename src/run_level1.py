import csv, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import cost as C
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = os.path.join(os.path.dirname(__file__), "..", "outputs"); os.makedirs(out, exist_ok=True)
rows = []
for bw in (20, 80, 160, 320):
    for f in C.CLASSICAL: rows.append(f(bw).row())
with open(os.path.join(out, "level1_cost.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

# Figura: mult. reales por estimacion vs ancho de banda
bws = [20, 40, 80, 160, 320]
fig, ax = plt.subplots(figsize=(7, 4.5))
for f in C.CLASSICAL:
    ys = [f(b).rmults for b in bws]
    if max(ys) > 0: ax.plot([C.TONES[b] for b in bws], ys, marker="o", label=f(20).name)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Tonos activos N (242 / 484 / 996 / 1992 / 3984)")
ax.set_ylabel("Multiplicaciones reales por estimacion"); ax.grid(True, which="both", alpha=.3); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(out, "level1_scaling.png"), dpi=150)

# Validacion contra Diallo 2013 (M=56): 3136 mult y 3080 sumas para DCT clasica (una transformada, secuencia real)
assert C.dct_transform_real(56) == (3136, 3080)
d56 = C.dct_full(20, transforms=1, iq=1, N=56); assert (d56.rmults, d56.radds) == (3136, 3080)
assert C.n_dct_blocks(56) == 8   # 8 bloques para 56 tonos (Diallo)
print("Validacion Diallo M=56: 3136 mult / 3080 sumas OK")
# Escalado LMMSE 20->320 MHz
r = C.lmmse_full(320).cmults / C.lmmse_full(20).cmults
print(f"LMMSE completo: coste 320MHz/20MHz = {r:.0f}x  (N ratio {C.TONES[320]/C.TONES[20]:.2f})")
for bw in (20, 80, 320):
    print(bw, "MHz:", ", ".join(f"{f(bw).name}={f(bw).rmults:,.0f}" for f in C.CLASSICAL))
