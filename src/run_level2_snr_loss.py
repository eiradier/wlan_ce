"""Nivel 2 (BW=20|80|320 MHz): metrica (b) del benchmark. Perdida de SNR respecto a CSI perfecta para alcanzar el EVM
objetivo de cada MCS (7, 9, 11, 13), sin LDPC. TGax B, D y E (NLOS), EHT-LTF 4x, GI 0.8 us.
Salidas: outputs/level2_{BW}mhz_snr_loss.csv (SNR necesaria y perdida), outputs/level2_{BW}mhz_snr_loss_evm.csv
(curvas de EVM) y outputs/level2_{BW}mhz_snr_loss.png.

Convenciones (declaradas):
  - EVM ZF esperado por paquete (benchmark.evm_zf_expected_db): media sobre simbolos y ruido, exacta para
    X de potencia unidad; media de los dB entre paquetes (misma convencion que run_level2_estimators.py).
  - Equivalente en frecuencia del LTF: H_ls = H + ruido de varianza ltf_noise_var por tono. Es exacto porque
    Y = HX sin ISI (retardo maximo < GI) y la escala de ruido por tono esta validada (tests/test_link.py,
    run_level2_validate.py). sigma^2 del LTF estimada por segundas diferencias, como en la cadena completa.
  - Numeros aleatorios comunes: N_PKT canales y vectores de ruido normalizados, reutilizados en cada SNR.
  - SNR necesaria: primer cruce del objetivo, interpolacion lineal en rejilla de 1 dB (0..60 dB).
    Perdida = SNR_nec(estimador) - SNR_nec(CSI perfecta). "no alcanza" = suelo de EVM por encima del objetivo.
  - EVM objetivo = limite de EVM del transmisor para cada MCS (VERIFICAR, ver benchmark.EVM_TARGET_DB).
"""
import csv, os, sys, time, warnings
sys.path.insert(0, os.path.dirname(__file__))
warnings.filterwarnings("ignore", message="EHT-LTF .*secuencia de sustitucion")
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from wlanbe import EhtConfig, TGaxChannel, ltf_noise_var
from wlanbe import estimators as E
from wlanbe.benchmark import EstimatorSet, evm_zf_expected_db, required_snr, EVM_TARGET_DB

MODELS = tuple(os.environ.get("MODELS", "B,D,E").split(","))
BW = int(os.environ.get("BW", 20))   # 20, 80 o 320 MHz
N_PKT = int(os.environ.get("N_PKT", {20: 500, 80: 300, 320: 150}[BW]))
SNRS = np.arange(0, 61, 1.0)
cfg = EhtConfig(bw_mhz=BW, ltf_type=4, gi_us=0.8)
k = cfg.ltf_tones
pos_data = np.searchsorted(k, cfg.plan["data"])
OUT = os.path.join(os.path.dirname(__file__), "..", "outputs"); os.makedirs(OUT, exist_ok=True)


def run_model(model, rng):
    es = EstimatorSet(cfg, model)
    names = list(es(1.0)) + ["CSI perfecta"]
    costs = {n: c for n, (_, c) in es(1.0).items()}
    evm = {n: np.zeros(SNRS.size) for n in names}
    ch = TGaxChannel(model, bw_mhz=BW)
    # numeros aleatorios comunes: los mismos canales y ruido normalizado en todas las SNR (curvas monotonas)
    Hs = np.array([ch.realize(rng).freq_response(k, cfg.df) for _ in range(N_PKT)])
    Zs = (rng.standard_normal(Hs.shape) + 1j * rng.standard_normal(Hs.shape)) / np.sqrt(2)
    for i, snr in enumerate(SNRS):
        s2_ltf, s2_data = ltf_noise_var(cfg, snr), 10 ** (-snr / 10)
        est = es(s2_ltf)
        for H, z in zip(Hs, Zs):
            h_ls = H + np.sqrt(s2_ltf) * z
            s2_hat = E.noise_var_diff2(h_ls, k)
            Hd = H[pos_data]
            for n, (f, _) in est.items():
                evm[n][i] += evm_zf_expected_db(Hd, f(h_ls, s2_hat)[pos_data], s2_data)
            evm["CSI perfecta"][i] += evm_zf_expected_db(Hd, Hd, s2_data)
    return names, costs, {n: v / N_PKT for n, v in evm.items()}


def main():
    rng = np.random.default_rng(2026)
    rows, curves, res = [], [], {}
    t0 = time.time()
    for m in MODELS:
        names, costs, evm = run_model(m, rng)
        res[m] = (names, costs, evm)
        print(f"TGax {m}: {time.time() - t0:.0f} s")
        for n in names:
            curves.append(dict(modelo=m, estimador=n, **{f"EVM_{s:g}dB": f"{v:.2f}" for s, v in zip(SNRS, evm[n])}))
        for mcs, tgt in EVM_TARGET_DB.items():
            ref = required_snr(SNRS, evm["CSI perfecta"], tgt)
            for n in names:
                req = required_snr(SNRS, evm[n], tgt)
                rows.append(dict(modelo=m, mcs=mcs, evm_obj_db=tgt, estimador=n,
                                 rmults=int(costs[n].rmults) if n in costs else "",
                                 snr_nec_db=f"{req:.2f}" if np.isfinite(req) else "no alcanza",
                                 perdida_db=f"{req - ref:.2f}" if np.isfinite(req) else "no alcanza",
                                 evm_suelo_db=f"{evm[n][-1]:.2f}"))
    with open(os.path.join(OUT, f"level2_{BW}mhz_snr_loss.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with open(os.path.join(OUT, f"level2_{BW}mhz_snr_loss_evm.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(curves[0])); w.writeheader(); w.writerows(curves)

    names = res[MODELS[0]][0]
    for m in MODELS:
        print(f"\nTGax {m}: perdida de SNR (dB) frente a CSI perfecta  [SNR necesaria con CSI perfecta entre corchetes]")
        print(f"{'estimador':<24}{'mult.':>9}" + "".join(f"{'MCS' + str(c):>10}" for c in EVM_TARGET_DB))
        for n in names:
            r = [x for x in rows if x["modelo"] == m and x["estimador"] == n]
            v = [x["snr_nec_db"] if n == "CSI perfecta" else x["perdida_db"] for x in r]
            v = [f"[{x}]" if n == "CSI perfecta" and x != "no alcanza" else ("n.a." if x == "no alcanza" else x)
                 for x in v]
            print(f"{n:<24}{r[0]['rmults']!s:>9}" + "".join(f"{x:>10}" for x in v))

    mcs_list = list(EVM_TARGET_DB)
    fig, ax = plt.subplots(len(MODELS), len(mcs_list), figsize=(17, 3.6 * len(MODELS)), squeeze=False)
    mk = dict(zip(names, "os^vDdP*Xph"))
    for i, m in enumerate(MODELS):
        for j, mcs in enumerate(mcs_list):
            a = ax[i, j]
            for r in rows:
                if r["modelo"] != m or r["mcs"] != mcs or r["estimador"] in ("CSI perfecta",):
                    continue
                x = max(r["rmults"], 1)
                if r["perdida_db"] == "no alcanza":
                    a.plot(x, 10.5, mk[r["estimador"]], ms=7, mfc="none", color="gray")
                else:
                    a.plot(x, float(r["perdida_db"]), mk[r["estimador"]], ms=7, label=r["estimador"])
            a.axhline(10, color="gray", lw=.8, ls=":")
            a.set(xscale="log", ylim=(-0.3, 11), title=f"TGax {m}, MCS{mcs} (EVM {EVM_TARGET_DB[mcs]:g} dB)",
                  xlabel="mult. reales por estimacion")
            if j == 0:
                a.set_ylabel("perdida de SNR (dB)\n(>10: no alcanza)")
            a.grid(alpha=.3, which="both")
    ax[0, 0].legend(fontsize=6, loc="upper right")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, f"level2_{BW}mhz_snr_loss.png"), dpi=150)


if __name__ == "__main__":
    main()
