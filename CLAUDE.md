# CLAUDE.md — Proyecto: survey + benchmark de estimación de canal WiFi (bajo coste)

Idioma de trabajo: español. Usuario: investigador en estimación de canal WiFi de bajo coste (Wi-Fi 7 como última versión).
Objetivo: artículo "survey + benchmark" para IEEE OJ-COMS. NO hacer nivel 3 (síntesis FPGA): el usuario no tiene FPGA.

## Archivos
- `docs/SPEC.md`: diseño del benchmark (leer primero).
- `docs/Survey_CE_WiFi_criterios_y_extraccion.xlsx`: criterios, tabla de extracción (36 trabajos), coste comparado, esquema, búsquedas, pendientes.
- `src/cost.py`, `src/run_level1.py`: nivel 1 (coste analítico). Salidas en `outputs/`.
- `src/wlanbe/`, `tests/`, `src/run_level2_*.py`, `docs/LEVEL2.md`: nivel 2 (OFDM EHT SISO + TGax B/D/E, 20/80/320 MHz validados; scripts con `MODEL=B|D|E` y `BW=20|80|320`).

## Hallazgos que condicionan el trabajo
- No existe un survey de CE en WiFi con perspectiva de coste (cercanos: Bray et al. Appl. Sci. 2026 [DL, OFDM general], Bai et al. Sensors 2026 [802.11p/bd]).
- Hardware real en WiFi: solo Diaz 2011 (ASIC 65 nm), Diallo 2013 (FPGA), Havinga 2023 (openwifi, 5,417 LUT CE+eq.), Zhou&Huang 2026 (RG-BRN, 179,189 LUT) — todos ≤20 MHz SISO/2x2.
- Incoherencias a no propagar: Ngorima 2025 (Ec.10 da 41,912 ≠ 43,472; DPA 1,352 ≠ 1,560); Soltani 2022 (4.6e5 FLOPs ≈ 1 MLP, no 2); AdaSwinTran se llama "lightweight" con 1.35M params.
- Ghost-LSNet dice que los fabricantes usan Wiener por coste pero no da su coste.

## Reglas
- Claridad sobre supuestos: marcar cualquier convención (mult. compleja = 4 reales + 2 sumas; coste por enlace SISO; filtros precomputados).
- Validar antes de comparar: reproducir resultados conocidos (Diallo M=56: 3136 mult / 3080 sumas; Wiener vs LS de Ghost-LSNet).
- Python (numpy/scipy/matplotlib), código abierto y reproducible; MATLAB WLAN Toolbox solo para validar el canal cuando el usuario lo consiga.
- No entrenar los modelos DL: usar cifras publicadas; reejecutar solo Ghost-LSNet y RG-BRN.
- No inventar cifras de papers: citar fuente y marcar "verificar" si dudoso.

## Siguiente paso
Nivel 2: hecho OFDM + TGax B a 20 MHz, validado (ver docs/LEVEL2.md; pendientes: secuencia EHT-LTF real, pilotos, contraste con MATLAB).
Estimadores clásicos a 20 MHz hechos y validados contra la teoría (docs/LEVEL2.md, `src/run_level2_estimators.py`).
Barridos y σ² estimada hechos (`src/run_level2_sweeps.py`). SURE descartado (decisión del usuario: ya hay métodos suficientes).
TGax D/E a 20 MHz hechos (tablas contrastadas con 3 implementaciones abiertas; documento IEEE no accesible desde la sesión: verificar). Resumen: `src/run_level2_summary.py`.
Conjunto de estimadores congelado en `src/wlanbe/benchmark.py`. Métrica de enlace (en lugar del PER, sin LDPC): pérdida de SNR frente a CSI perfecta para el EVM objetivo de MCS 7/9/11/13 (`src/run_level2_snr_loss.py`).
80 y 320 MHz hechos (regla TGac de taps; 320 MHz con k=8 supuesto: verificar; a 320 MHz Wiener/DCT por segmento de 80 MHz). Wiener vs LS a 80 MHz en el setup de Ghost-LSNet hecho; falta leer sus cifras en el artículo.
Siguiente: tabla de contraste con cifras DL publicadas; reejecutar Ghost-LSNet y RG-BRN. Aplazado: LTF 2x, secuencia EHT-LTF real, contraste con MATLAB.
Trabajar directamente sobre `main` (sin ramas).
