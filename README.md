# Benchmark de estimación de canal WLAN (rendimiento vs coste)
Ver `docs/SPEC.md`. Ejecutar nivel 1: `python src/run_level1.py` (requiere numpy no; solo matplotlib).
Salidas: `outputs/level1_cost.csv`, `outputs/level1_scaling.png`.

Nivel 2 (20 MHz, OFDM EHT SISO + TGax B): `pip install -r requirements.txt`, `python -m pytest`,
`python src/run_level2_validate.py`. Ver `docs/LEVEL2.md`.
Estimadores clásicos a 20 MHz: `python src/run_level2_estimators.py` → `outputs/level2_20mhz_estimators.*`.
Barridos de parámetros y σ² estimada: `python src/run_level2_sweeps.py` (≈5 min) → `outputs/level2_20mhz_sweeps.*`.
L adaptativa de la DCT (SURE): `python src/run_level2_dct_adaptive.py` (≈30 s) → `outputs/level2_20mhz_dct_adaptive.*`.
