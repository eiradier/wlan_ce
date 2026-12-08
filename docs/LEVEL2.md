# Nivel 2 — capa física 802.11be SISO (estado: 20 MHz validado, sin estimadores)

Código: `src/wlanbe/` (`ofdm.py`, `channel.py`, `qam.py`). Tests: `python -m pytest`.
Validación: `python src/run_level2_validate.py` → `outputs/level2_20mhz_validation.{png,csv}`.

## Qué hay
- Plan de tonos EHT 20 MHz, RU242: ocupados −122..−2, 2..122; DC −1,0,1; guardas 6/5; pilotos ±22, ±48, ±90, ±116; 234 datos. **Verificar** la numeración de la tabla en 802.11be-2024.
- EHT-LTF 4x (12,8 µs, GI 0,8/3,2) y 2x (6,4 µs, tonos pares, GI 0,8/1,6). 1x (HE) solo con `strict=False`. Las combinaciones LTF/GI de EHT están por **verificar** (36.3.12.10).
- GI de datos 0,8/1,6/3,2 µs. Paquete reducido: n_ltf × EHT-LTF + datos.
- Canal TGax B SISO (9 taps, rejilla de 10 ns, σ_τ = 15,6 ns frente a los 15 ns nominales), estático por paquete, NLOS Rayleigh o LOS con K en el primer tap.
- QAM Gray hasta 4096 con potencia unidad (solo para EVM; no es el mapeo bit a bit de 802.11).

## Decisiones y supuestos (marcados)
1. **Sobremuestreo U = 5 en lugar de un FIR de retardo fraccionario.** A 20 MHz los taps de 10 ns son fraccionarios (0,2 muestras). Un sinc enventanado que quepa en el GI de 0,8 µs (≤ 15 taps) solo da un NMSE de −22 dB entre la respuesta simulada y la analítica en el borde de banda (tono 122 ≈ 0,48·Fs); un FIR por mínimos cuadrados sobre los tonos activos da −23 dB. A 100 MHz los retardos son enteros: Y_k = H_k X_k es exacto (error < 1e-12) y el ISI sigue apareciendo de forma natural cuando el retardo supera el GI (lo comprueba un test negativo).
2. **SNR por tono activo** tras la demodulación (como los ejemplos de MATLAB WLAN Toolbox: SNR_tiempo = SNR_tono − 10·log10(Nfft/Ntonos)). En el LTF 2x la varianza por tono es 2·122/242 = 1,008/SNR (`ltf_noise_var`).
3. Sincronismo perfecto, sin CFO ni ruido de fase, sin campos pre-EHT.
4. **PENDIENTE — secuencia EHT-LTF:** no he podido conseguir de una fuente abierta fiable la secuencia de la norma (HE-LTF 20 MHz, 802.11ax). Se usa una secuencia ±1 determinista de sustitución, que genera un aviso en cada uso. Para instalar la secuencia real basta con dejar `data/eht_ltf_20mhz_4x.npy` (y `_2x`): un vector ±1 en el orden de `ltf_tones()`. Con |X_k| = 1 no afecta a LS/LMMSE/NMSE; sí al PAPR.
5. **PENDIENTE — pilotos:** valor fijo 1, sin secuencia Ψ ni polaridad. No influye con un canal estático y sin CFO.
6. Canal: PDP de TGn 03/940r4 (los modelos B–F se reutilizan en TGax 14/0882). **Verificar** la tabla y la versión. La fase LOS es aleatoria por paquete (TGn la fija por geometría).

## Resultados de validación (semilla 2026)
| comprobación | valor | referencia |
|---|---|---|
| σ_τ TGax B | 15,65 ns | 15 ns |
| E\|H\|² | 1,002 | 1 |
| max \|R_emp − R_teo\| (5000 realizaciones) | 0,012 | ≈ 0 |
| max \|Y − HX\| sin ruido | 9e-16 | < 1e-12 |
| error de SNR por tono (datos / LTF 4x / LTF 2x, 0–40 dB) | 0,03 / 0,07 / 0,09 dB | < 0,1 dB |

Tests adicionales: ida y vuelta sin ruido para todas las combinaciones LTF/GI; Parseval y CP; la forma de onda a 5·Fs diezmada coincide con la de 1·Fs (interpolación ideal); el LTF 2x es la mitad del 4x; estadística Rayleigh y K-factor por momentos; correlación en frecuencia; ISI con un eco de 1 µs (GI 0,8 µs) que desaparece con GI 3,2 µs; comprobación de escala NMSE(LS) = 1/SNR (dentro del test; no es el módulo de estimadores); EVM = −SNR con CSI perfecto.

## Pendiente antes de 80/320 MHz
- Contrastar con MATLAB WLAN Toolbox cuando esté disponible (`wlanTGaxChannel` modelo B a 20 MHz: σ_τ, correlación en frecuencia; `wlanEHTOFDMInfo`: índices de tonos).
- Secuencias EHT-LTF reales; modelos D/E.
- Para > 40 MHz: resolución de taps TGac/TGax y rejilla de sobremuestreo (a 320 MHz, U = 5 da 0,625 ns).
