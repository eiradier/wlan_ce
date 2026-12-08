"""Nivel 2, 20 MHz: NMSE y EVM de los estimadores clasicos en TGax B/D/E (NLOS; variable MODEL), EHT-LTF 4x, GI 0.8 us.
Cadena completa en el dominio del tiempo (ofdm + channel + AWGN). Coste de cada estimador: src/cost.py.
Salidas: outputs/level2_20mhz_estimators_{MODEL}.{csv,png} (MODEL=B|D|E)

Convenciones (declaradas):
  - NMSE = sum |H_hat - H|^2 / sum |H|^2 sobre todos los paquetes y los 242 tonos.
  - EVM: igualacion ZF con H_hat en los 234 tonos de datos; EVM RMS por paquete en dB y media de los dB
    entre paquetes (la media lineal la dominan los desvanecimientos profundos de paquete completo, porque
    TGax B es casi plano a 20 MHz). Se da la referencia con CSI perfecta.
  - LMMSE robusto y Wiener: sigma^2 ESTIMADA por paquete (segundas diferencias, un LTF) y coeficientes de una
    tabla precomputada cada 5 dB (0..40). Diseno robusto: PDP uniforme en [-50 ns, 0.8 us].
  - LMMSE ideal: PDP y sigma^2 verdaderos (cota).
"""
import csv, os, sys, time, warnings
sys.path.insert(0, os.path.dirname(__file__))
warnings.filterwarnings("ignore", message="EHT-LTF .*secuencia de sustitucion")
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cost as C
from wlanbe import (EhtConfig, TGaxChannel, build_packet, receive_packet, add_awgn, ltf_noise_var,
                    qam_mod, evm_db)
from wlanbe import estimators as E

MODEL = os.environ.get("MODEL", "B")   # TGax B, D o E

N_PKT = int(os.environ.get("N_PKT", 1000))
SNRS = np.arange(0, 41, 5)
N_SYM, QAM = 4, 256
cfg = EhtConfig(ltf_type=4, gi_us=0.8)
k = cfg.ltf_tones                    # = tonos ocupados en 4x
DF, NT = cfg.df, k.size
pos_data = np.searchsorted(k, cfg.plan["data"])
L_DCT = E.dct_default_L(NT, DF)      # 31


S2_0 = ltf_noise_var(cfg, 0.0)
GRID = np.arange(0, 41, 5)
TAB_LMMSE = E.CoeffTable(lambda v: E.lmmse_matrix(k, DF, v, "robust"), GRID, S2_0)
TAB_WIENER = E.CoeffTable(lambda v: E.wiener_fir_coeffs(9, DF, v, "robust"), GRID, S2_0)


def estimators(s2):
    """Cada estimador: f(h_ls, s2_hat) -> h_hat. s2 (verdadera) solo la usa el LMMSE ideal."""
    W = E.lmmse_matrix(k, DF, s2, "ideal", model=MODEL)
    return {
        "LS": (lambda h, v: h, C.ls_pm1(20)),
        "LMMSE ideal": (lambda h, v: W @ h, C.lmmse_full(20)),
        "LMMSE robusto": (lambda h, v: TAB_LMMSE.select(v) @ h, C.lmmse_full(20)),
        "Wiener FIR K=9": (lambda h, v: E.wiener_fir(h, TAB_WIENER.select(v)), C.wiener_fir(20, K=9)),
        "DFT L=16 (pre=4)": (lambda h, v: E.dft_truncation(h, k, 256, 16, 4), C.dft_trunc(20, L=16)),
        "DFT L=32 (pre=4)": (lambda h, v: E.dft_truncation(h, k, 256, 32, 4), C.dft_trunc(20, L=32)),
        "DCT L=16": (lambda h, v: E.dct_full(h, 16), C.dct_full(20, L=16)),
        f"DCT L={L_DCT}": (lambda h, v: E.dct_full(h, L_DCT), C.dct_full(20, L=L_DCT)),
        "DCT bloques B=8 L=2": (lambda h, v: E.dct_blocks(h, 8, 2), C.dct_blocks(20)),
        "DCT SURE L_max=16": (lambda h, v: E.dct_full(h, E.dct_sure_L(h, v, 16)), C.dct_sure(20, L_max=16)),
        "DCT bloques SURE": (lambda h, v: E.dct_blocks(h, 8, E.dct_blocks_sure_L(h, v, 8, (1, 2, 3))),
                             C.dct_blocks_sure(20)),
    }


def main():
    rng = np.random.default_rng(2026)
    ch = TGaxChannel(MODEL)
    names = list(estimators(1.0))
    err = {n: np.zeros(SNRS.size) for n in names}
    evm = {n: np.zeros(SNRS.size) for n in names + ["CSI perfecta"]}
    href = np.zeros(SNRS.size)
    t0 = time.time()
    for i, snr in enumerate(SNRS):
        est = estimators(ltf_noise_var(cfg, snr))
        for _ in range(N_PKT):
            r = ch.realize(rng)
            d = qam_mod(rng.integers(0, QAM, (N_SYM, pos_data.size)), QAM)
            pk = build_packet(cfg, d)
            y = add_awgn(r.apply(pk.waveform, cfg.fs_sim), cfg, snr, rng)
            Yl, Yd = receive_packet(y, cfg, N_SYM)
            H = r.freq_response(k, DF)
            h_ls = E.ls(Yl, pk.ltf)
            s2_hat = E.noise_var_diff2(h_ls, k)
            href[i] += np.sum(abs(H) ** 2)
            for n, (f, _) in est.items():
                Hh = f(h_ls, s2_hat)
                err[n][i] += np.sum(abs(Hh - H) ** 2)
                evm[n][i] += evm_db(Yd[:, pos_data] / Hh[pos_data], d)
            evm["CSI perfecta"][i] += evm_db(Yd[:, pos_data] / H[pos_data], d)
        print(f"SNR {snr:>2} dB  ({time.time() - t0:.0f} s)")
    nmse = {n: 10 * np.log10(err[n] / href) for n in names}
    evm = {n: v / N_PKT for n, v in evm.items()}
    costs = {n: c for n, (_, c) in estimators(1.0).items()}

    out = os.path.join(os.path.dirname(__file__), "..", "outputs"); os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, f"level2_20mhz_estimators_{MODEL}.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["estimador", "rmults", "radds", "mem_words"] + [f"NMSE_{s}dB" for s in SNRS]
                   + [f"EVM_{s}dB" for s in SNRS])
        for n in names:
            c = costs[n]
            w.writerow([n, c.rmults, c.radds, c.mem_words] + [f"{v:.2f}" for v in nmse[n]]
                       + [f"{v:.2f}" for v in evm[n]])
        w.writerow(["CSI perfecta", "", "", ""] + [""] * SNRS.size + [f"{v:.2f}" for v in evm["CSI perfecta"]])
    print(f"\n{'estimador':<22}{'mult. reales':>13}" + "".join(f"{s:>7}" for s in SNRS) + "   (NMSE dB)")
    for n in names:
        print(f"{n:<22}{costs[n].rmults:>13,.0f}" + "".join(f"{v:>7.1f}" for v in nmse[n]))

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    mk = dict(zip(names, "os^vDdP*Xph"))
    for n in names:
        ax[0].plot(SNRS, nmse[n], marker=mk[n], ms=4, label=n)
        ax[1].plot(SNRS, evm[n], marker=mk[n], ms=4, label=n)
    ax[1].plot(SNRS, evm["CSI perfecta"], "k--", label="CSI perfecta")
    ax[0].set(xlabel="SNR por tono (dB)", ylabel="NMSE (dB)", title=f"NMSE, TGax {MODEL} NLOS, 20 MHz, EHT-LTF 4x")
    ax[1].set(xlabel="SNR por tono (dB)", ylabel="EVM (dB, media por paquete)", title=f"EVM ZF, {QAM}-QAM")
    for j, snr in ((2, 30),):
        i = int(np.where(SNRS == snr)[0][0])
        for n in names:
            x = max(costs[n].rmults, 1)
            ax[j].plot(x, nmse[n][i], marker=mk[n], ms=8, ls="", label=n)
            ax[j].annotate(n if costs[n].rmults else "LS (0 mult.)", (x, nmse[n][i]), fontsize=7,
                           xytext=(4, 4), textcoords="offset points")
        ax[j].set(xscale="log", xlabel="multiplicaciones reales por estimacion (cost.py)", ylabel="NMSE (dB)",
                  title=f"NMSE vs coste a {snr} dB")
    for a in ax: a.grid(alpha=.3, which="both")
    ax[0].legend(fontsize=7); ax[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(out, f"level2_20mhz_estimators_{MODEL}.png"), dpi=150)


if __name__ == "__main__":
    main()
