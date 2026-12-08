# Benchmark de estimación de canal WLAN (rendimiento vs coste)
Ver `docs/SPEC.md`. Ejecutar nivel 1: `python src/run_level1.py` (requiere numpy no; solo matplotlib).
Salidas: `outputs/level1_cost.csv`, `outputs/level1_scaling.png`.

Nivel 2 (20/80/320 MHz, OFDM EHT SISO + TGax B/D/E): `pip install -r requirements.txt`, `python -m pytest`,
`python src/run_level2_validate.py`. Los scripts de nivel 2 aceptan `MODEL=B|D|E` (TGax) y `BW=20|80|320` (salvo los barridos, solo 20 MHz). Ver `docs/LEVEL2.md`.
Estimadores clásicos a 20 MHz: `python src/run_level2_estimators.py` → `outputs/level2_20mhz_estimators_{B,D,E}.*`.
Barridos de parámetros y σ² estimada: `python src/run_level2_sweeps.py` (≈5 min) → `outputs/level2_20mhz_sweeps_{B,D,E}.*`.
Resumen entre modelos (tras los estimadores con MODEL=B, D, E): `python src/run_level2_summary.py` → `outputs/level2_20mhz_summary.*`.
Pérdida de SNR frente a CSI perfecta por MCS (7/9/11/13; B, D, E): `python src/run_level2_snr_loss.py` → `outputs/level2_20mhz_snr_loss*.{csv,png}`.
El conjunto de estimadores del benchmark está en `src/wlanbe/benchmark.py`.
