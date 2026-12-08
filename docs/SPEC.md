# SPEC del benchmark (v0.1, 2026-12-08)

Objetivo: comparar estimadores de canal WLAN OFDM (802.11n→be) en rendimiento y coste bajo condiciones comunes.
Destino: IEEE OJ-COMS, "survey + benchmark". Niveles 1 (coste analítico) y 2 (simulación). Nivel 3 (síntesis HW) DESCARTADO.

## Escenarios
- Anchos de banda / RU: 20 MHz (242 tonos), 80 MHz (996), 160 MHz (1992), 320 MHz (3984). FFT 256/1024/2048/4096.
- Canales: TGn B/D/E (IEEE 802.11-03/940r4) y TGax B/D/E (IEEE 802.11-14/0882, verificar versión). Estático por paquete; movilidad como extensión.
- LTF: L-LTF para SISO; HE/EHT-LTF 1x/2x/4x con P-matrix para MIMO (fase 2). Empezar SISO.
- SNR 0–40 dB. MCS hasta 4096-QAM (MCS 13).

## Estimadores
Clásicos (implementados aquí): LS; LMMSE completo (W precomputada); Wiener FIR K coef. (compartido); truncación DFT; DCT clásica; DCT por bloques (Diallo 2013).
DL: cifras publicadas; reejecutar solo Ghost-LSNet y RG-BRN (código en GitHub). Los demás NO se entrenan.

## Métricas
Rendimiento: NMSE; EVM; PER (MCS 7, 9, 11, 13).
Coste (nivel 1): mult. complejas/reales, sumas, memoria (palabras complejas), parámetros. Convención: 1 mult. compleja = 4 reales + 2 sumas; coste por enlace SISO y por estimación; filtros precomputados (diseño aparte).

## Salidas
Tabla de coste normalizado; figura de escalado; frontera de Pareto NMSE/PER vs coste; tabla de contraste con cifras publicadas.

## Fases
1. Spec (este doc) ✔.
2. Nivel 1: `src/cost.py`, `src/run_level1.py` ✔ (v0.1).
3. Nivel 2: simulador OFDM + canal TGn/TGax en Python (numpy), validar contra MATLAB WLAN Toolbox cuando el autor lo tenga.
4. Validación: reproducir Wiener vs LS de Ghost-LSNet y comparativas de RG-BRN.
5. Reejecución con código de Ghost-LSNet y RG-BRN.
6. Redacción.

## Supuestos abiertos (marcar y resolver)
- DCT por bloques: nº de bloques = ceil(N/8)+1 (supuesto desde Diallo, 8 bloques para 56 tonos) y cifras de 17 mult/40 sumas por bloque asumidas para secuencia real, ×2 por I/Q. Verificar en el paper.
- K=9 del Wiener FIR es un valor de partida; barrer K.
- Longitud L de truncación DFT = FFT/16 (CP corto); barrer.
- Tonos del RU de 160 MHz y 320 MHz tomados como 2×996 y 4×996 (verificar contra la norma 802.11be).
