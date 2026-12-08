# Nivel 2 — capa física 802.11be SISO (estado: 20 MHz validado + estimadores clásicos)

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

## Estimadores clásicos a 20 MHz (`src/wlanbe/estimators.py`)
Ejecutar: `python src/run_level2_estimators.py` (≈45 s; `N_PKT=100` para una prueba rápida) → `outputs/level2_20mhz_estimators.{csv,png}`.
Configuración: TGax B NLOS, EHT-LTF 4x (1 símbolo), GI 0,8 µs, 1000 paquetes por punto, cadena completa en el dominio del tiempo.

| estimador | implementación | supuestos |
|---|---|---|
| LS | Y/X (X = ±1) | — |
| LMMSE ideal | W = R(R+σ²I)⁻¹ con el PDP verdadero | cota inferior; σ² conocida |
| LMMSE robusto | PDP uniforme en [0, GI] (Edfors 1998) | σ² conocida |
| Wiener FIR K=9 | K coef. compartidos, diseño robusto | bordes de banda con LS (como cost.py); hueco DC ignorado |
| Truncación DFT | IFFT 256 → L taps (4 precursores) → FFT | sin tratamiento de nulos |
| DCT clásica | DCT-II de 242 tonos, L = ⌈2NΔf·GI⌉ = 31 coef. | hueco DC ignorado |
| DCT por bloques | B=8, ⌈N/8⌉+1 bloques solapados, L=2 coef./bloque, promedio en solapes | **interpretación propia de Diallo 2013, verificar** |

NMSE (dB):

| estimador | mult. reales | 0 dB | 10 dB | 20 dB | 30 dB | 40 dB |
|---|---|---|---|---|---|---|
| LS | 0 | 0,0 | −10,1 | −20,1 | −30,0 | −40,2 |
| LMMSE ideal | 234 256 | −19,0 | −28,1 | −37,5 | −46,9 | −56,7 |
| LMMSE robusto | 234 256 | −10,3 | −19,8 | −29,2 | −38,5 | −47,9 |
| Wiener FIR K=9 | 8 712 | −8,1 | −16,8 | −24,8 | −35,0 | −45,4 |
| DFT L=16 (pre=4) | 8 256 | −11,4 | −17,9 | −19,6 | −19,7 | −19,8 |
| DFT L=32 (pre=4) | 8 320 | −8,8 | −16,7 | −19,7 | −20,1 | −20,2 |
| DCT L=31 | 234 256 | −8,9 | −19,0 | −29,0 | −38,7 | −47,4 |
| DCT bloques B=8 L=2 | 1 088 | −6,2 | −16,3 | −26,3 | −36,2 | −45,5 |

Validación (tests/test_estimators.py): sin truncar, cada estimador devuelve LS; LMMSE ideal simulado = tr(R − R(R+σ²I)⁻¹R)/tr(R) (±0,25 dB a 0/20/40 dB); MSE del Wiener FIR en tonos interiores = teórico (diseño ideal y robusto); ningún estimador mejora al LMMSE ideal; la interpolación LMMSE 2x → 242 tonos funciona.

Observaciones:
- **Truncación DFT: suelo de ≈ −20 dB.** No es un fallo: con los 256 tonos (sin nulos) el suelo sigue en −19 dB. Se debe a la fuga de un canal cuyos retardos no son múltiplos de 1/Fs (rejilla TGax de 10 ns frente a muestras de 50 ns; van de Beek 1995, Edfors 1998), a la que se suma la de los tonos nulos. Conservar 4 precursores (mismo coste) baja el suelo de −13,5 a −18,7 dB; subir L a 32 apenas lo mejora. Con L=16 es peor que LS por encima de ~18 dB.
- La DCT por bloques está en la frontera de Pareto: a 30 dB, −36,2 dB con 1 088 mult., frente a −35,0 dB del Wiener K=9 con 8 712.
- La DCT clásica (L=31) rinde como el LMMSE robusto, con el mismo coste (N² con IDCT completa; cota superior, ver SPEC).
- EVM: con 1 LTF las diferencias se reducen a ~1–3 dB (LS pierde ≈ 3 dB, porque el ruido de estimación se suma al de los datos). La DFT satura en ≈ −16 dB, inservible para MCS altos.

Pendiente: barridos (K del Wiener, L de DFT/DCT, L y solape de la DCT por bloques); σ² estimada en lugar de genie; LTF 2x; TGax D/E; PER (requiere LDPC y el mapeo QAM de la norma).
