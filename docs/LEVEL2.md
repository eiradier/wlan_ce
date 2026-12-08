# Nivel 2 — capa física 802.11be SISO (estado: 20, 80 y 320 MHz validados, TGax B/D/E, estimadores clásicos)

Código: `src/wlanbe/` (`ofdm.py`, `channel.py`, `qam.py`). Tests: `python -m pytest`.
Validación: `MODEL=B BW=20 python src/run_level2_validate.py` (MODEL = B, D o E; BW = 20, 80 o 320 MHz) → `outputs/level2_{BW}mhz_validation_{B,D,E}.{csv,png}`.

## Qué hay
- Plan de tonos EHT 20 MHz, RU242: ocupados −122..−2, 2..122; DC −1,0,1; guardas 6/5; pilotos ±22, ±48, ±90, ±116; 234 datos. **Verificar** la numeración de la tabla en 802.11be-2024.
- EHT-LTF 4x (12,8 µs, GI 0,8/3,2) y 2x (6,4 µs, tonos pares, GI 0,8/1,6). 1x (HE) solo con `strict=False`. Las combinaciones LTF/GI de EHT están por **verificar** (36.3.12.10).
- GI de datos 0,8/1,6/3,2 µs. Paquete reducido: n_ltf × EHT-LTF + datos.
- Canal TGax B, D y E SISO (rejilla de 10 ns; σ_τ = 15,6 / 50,2 / 99,0 ns frente a 15 / 50 / 100 ns nominales), estático por paquete, NLOS Rayleigh o LOS con K en el primer tap (B 0 dB, D 3 dB, E 6 dB).
- QAM Gray hasta 4096 con potencia unidad (solo para EVM; no es el mapeo bit a bit de 802.11).

## Decisiones y supuestos (marcados)
1. **Sobremuestreo U = 5 en lugar de un FIR de retardo fraccionario.** A 20 MHz los taps de 10 ns son fraccionarios (0,2 muestras). Un sinc enventanado que quepa en el GI de 0,8 µs (≤ 15 taps) solo da un NMSE de −22 dB entre la respuesta simulada y la analítica en el borde de banda (tono 122 ≈ 0,48·Fs); un FIR por mínimos cuadrados sobre los tonos activos da −23 dB. A 100 MHz los retardos son enteros: Y_k = H_k X_k es exacto (error < 1e-12) y el ISI sigue apareciendo de forma natural cuando el retardo supera el GI (lo comprueba un test negativo).
2. **SNR por tono activo** tras la demodulación (como los ejemplos de MATLAB WLAN Toolbox: SNR_tiempo = SNR_tono − 10·log10(Nfft/Ntonos)). En el LTF 2x la varianza por tono es 2·122/242 = 1,008/SNR (`ltf_noise_var`).
3. Sincronismo perfecto, sin CFO ni ruido de fase, sin campos pre-EHT.
4. **PENDIENTE — secuencia EHT-LTF:** no he podido conseguir de una fuente abierta fiable la secuencia de la norma (HE-LTF 20 MHz, 802.11ax). Se usa una secuencia ±1 determinista de sustitución, que genera un aviso en cada uso. Para instalar la secuencia real basta con dejar `data/eht_ltf_20mhz_4x.npy` (y `_2x`): un vector ±1 en el orden de `ltf_tones()`. Con |X_k| = 1 no afecta a LS/LMMSE/NMSE; sí al PAPR.
5. **PENDIENTE — pilotos:** valor fijo 1, sin secuencia Ψ ni polaridad. No influye con un canal estático y sin CFO.
6. Canal: PDP de TGn 03/940r4 (los modelos B–F se reutilizan en TGax 14/0882; **verificar** la versión de 14/0882). No se ha podido leer el documento IEEE desde esta sesión (mentor.ieee.org no es accesible). Las tablas se han contrastado con tres implementaciones abiertas independientes:
   - D: idéntica en el modelo de referencia 802.11n del File Exchange de MathWorks (`tgn_model.m`, archivado en Sable/mcbench-benchmarks) y en `tap_tgn.m` (snowztail).
   - E: `channel_tgn_e.m` (snowztail).
   - B, D y E: la suma de clusters coincide con las potencias totales por tap de una tercera fuente (`spatialCorrelation.m`, en repositorios académicos) con un error ≤ 0,03 dB (B) y ≤ 0,1 dB (D, E; redondeo a un decimal). Los retardos coinciden en todas.
   - Los factores K (B 0 dB, D 3 dB, E 6 dB) coinciden con QuaDRiGa (`get_channels_ieee_indoor`, Fraunhofer HHI).
   La fase LOS es aleatoria por paquete (TGn la fija por geometría).

## Resultados de validación (semilla 2026)
| comprobación | valor | referencia |
|---|---|---|
| σ_τ TGax B | 15,65 ns | 15 ns |
| E\|H\|² | 1,002 | 1 |
| max \|R_emp − R_teo\| (5000 realizaciones) | 0,012 | ≈ 0 |
| max \|Y − HX\| sin ruido | 9e-16 | < 1e-12 |
| error de SNR por tono (datos / LTF 4x / LTF 2x, 0–40 dB) | 0,03 / 0,07 / 0,09 dB | < 0,1 dB |

Tests adicionales: ida y vuelta sin ruido para todas las combinaciones LTF/GI; Parseval y CP; la forma de onda a 5·Fs diezmada coincide con la de 1·Fs (interpolación ideal); el LTF 2x es la mitad del 4x; estadística Rayleigh y K-factor por momentos; correlación en frecuencia; ISI con un eco de 1 µs (GI 0,8 µs) que desaparece con GI 3,2 µs; comprobación de escala NMSE(LS) = 1/SNR (dentro del test; no es el módulo de estimadores); EVM = −SNR con CSI perfecto.

## Pendiente (no bloquea)
- Contrastar con MATLAB WLAN Toolbox cuando esté disponible (`wlanTGaxChannel`: σ_τ, correlación en frecuencia y resolución de taps a 80/320 MHz; `wlanEHTOFDMInfo`: índices de tonos y pilotos).
- Secuencias EHT-LTF reales.

## 80 y 320 MHz
Supuestos (marcados):
- **Tonos.** 80 MHz, RU996: ocupados −500..−3, 3..500 (996); DC −2..2; guardas 12/11; 16 pilotos (±24, ±92, ±158, ±226, ±266, ±334, ±400, ±468, que son los pilotos de los RU242 que forman el RU996); 980 datos. 320 MHz, 4×996: un RU996 por segmento de 80 MHz, desplazado −1536, −512, +512, +1536; pilotos desplazados igual (64); 3920 datos; DC −11..11 y huecos de 5 tonos entre segmentos. **Verificar** contra 802.11be-2024: una patente da ±18, ±86, ±152, ±220 para los 8 pilotos interiores. Solo cambia qué 8 de 996 tonos cuentan como datos.
- **EHT-LTF 4x** en todos los tonos ocupados (996/3984). La secuencia es de sustitución, como a 20 MHz.
- **Resolución de taps (TGac, 802.11-09/0308r12 y 09/0575).** Para > 40 MHz el espaciado se reduce a 10/k ns: k = 2 a 80 MHz (5 ns) y 4 a 160 MHz. Tras cada tap TGn de un cluster se añaden k−1 taps, con la potencia interpolada linealmente en dB hacia el siguiente tap del cluster. A 320 MHz se **supone** k = 8 (1,25 ns), extendiendo la regla; **verificar** con `wlanTGaxChannel` (CBW320). Fuentes: la descripción de 09/0575 y la tabla de espaciados de la documentación de `wlanTGacChannel`; el texto final de 09/0308r12 no se ha podido leer.
- **Sobremuestreo U = 5:** 400 MHz (2,5 ns) a 80 MHz y 1,6 GHz (0,625 ns) a 320 MHz. Los retardos siguen siendo enteros.
- **Estimadores** (`src/wlanbe/benchmark.py`). Los parámetros fijados en retardo se escalan con el ancho de banda: DFT L = 0,8 µs·BW (64 / 256) y pre = 0,2 µs·BW (16 / 64); DCT L = 2NΔf·0,8 µs (125 / 498) y su mitad (63 / 249). Los fijados en tonos no cambian (Wiener K=9, bloques B=8 L=2). El Wiener FIR y la DCT tratan los tonos como contiguos también a través de los huecos de 320 MHz (supuesto, como el hueco DC a 20 MHz).
- **Implementación** (no cambia los resultados de 20 MHz):
  - la covarianza se calcula como producto de matrices, sin el tensor N×N×L, que a 320 MHz ocuparía 16 GB;
  - el PDP robusto usa 64·BW/20 retardos, para que la correlación del peine no se repita dentro de la banda (con 64 retardos el periodo es 75 MHz);
  - el LMMSE se aplica como V·diag(λ/(λ+σ²))·Vᴴ, que es la misma matriz W pero no obliga a guardar 13 matrices de 3984² (el coste contado sigue siendo el de la matriz completa).

Validación (semilla 2026; `tests/test_wideband.py`, `run_level2_validate.py` con BW = 80 y 320):

| | B 80 | D 80 | E 80 | B 320 | D 320 | E 320 |
|---|---|---|---|---|---|---|
| σ_τ (ns) | 15,93 | 49,61 | 97,24 | 15,98 | 49,14 | 95,85 |
| E\|H\|² | 1,001 | 1,003 | 1,004 | 1,000 | 0,997 | 0,998 |
| max \|R_emp − R_teo\| | 0,008 | 0,004 | 0,005 | 0,015 | 0,011 | 0,010 |
| max \|Y − HX\| | 1e-15 | 5e-15 | 9e-15 | 7e-15 | 2e-14 | 4e-14 |
| error de SNR por tono, máx. (datos / LTF 4x / LTF 2x, dB) | 0,02/0,03/0,03 | 0,02/0,03/0,05 | 0,02/0,03/0,05 | 0,02/0,02/0,02 | 0,01/0,02/0,02 | 0,01/0,02/0,02 |

La interpolación de taps cambia poco el PDP (σ_τ de E: 99,0 → 97,2 → 95,9 ns a 20 / 80 / 320 MHz).

## Validación del canal D/E
| comprobación | B | D | E |
|---|---|---|---|
| σ_τ (ns) / nominal | 15,65 / 15 | 50,16 / 50 | 98,98 / 100 |
| E\|H\|² | 1,002 | 1,001 | 1,009 |
| max \|R_emp − R_teo\| (5000 realizaciones) | 0,012 | 0,008 | 0,011 |
| max \|Y − HX\| sin ruido (GI 0,8 µs) | 9e-16 | 1e-15 | 2e-15 |
| error de SNR por tono (máx., datos/LTF 4x/LTF 2x) | < 0,1 dB | < 0,1 dB | < 0,1 dB |

En E el retardo máximo (730 ns) cabe en el GI de 0,8 µs, así que no hay ISI (lo comprueba un test).

## Estimadores clásicos a 20 MHz (`src/wlanbe/estimators.py`)
Ejecutar: `python src/run_level2_estimators.py` (≈45 s; `N_PKT=100` para una prueba rápida) → `outputs/level2_20mhz_estimators_{B,D,E}.{csv,png}`.
Configuración: TGax B NLOS (tablas de esta sección; D/E en la sección «Comparación entre modelos»), EHT-LTF 4x (1 símbolo), GI 0,8 µs, 1000 paquetes por punto, cadena completa en el dominio del tiempo. `MODEL=D python src/run_level2_estimators.py` para otro modelo.

| estimador | implementación | supuestos |
|---|---|---|
| LS | Y/X (X = ±1) | — |
| LMMSE ideal | W = R(R+σ²I)⁻¹ con el PDP verdadero | cota inferior; σ² conocida |
| LMMSE robusto | PDP uniforme en [−50 ns, GI] (Edfors 1998 con margen, ver abajo) | σ² estimada, W de una tabla cada 5 dB |
| Wiener FIR K=9 | K coef. compartidos, mismo diseño robusto | σ² estimada, tabla cada 5 dB; bordes de banda con LS (como cost.py); hueco DC ignorado |
| Truncación DFT | IFFT 256 → L taps (L/4 precursores) → FFT | sin tratamiento de nulos |
| DCT clásica | DCT-II de 242 tonos, L coef.; coste con DCT/IDCT parciales (4NL) | hueco DC ignorado |
| DCT por bloques | B=8, ⌈N/8⌉+1 bloques solapados, L=2 coef./bloque, promedio en solapes | **interpretación propia de Diallo 2013, verificar** |

σ² estimada (`noise_var_diff2`): segundas diferencias de LS entre tonos contiguos, E|d|² = 6σ² + residuo del canal. Residuo del canal: −81 dB en B, −59 dB en D y −47 dB en E. Sesgo resultante a 40 dB: 0, +0,05 y +0,78 dB (a 50 dB, en E, +4,7 dB); un test lo contrasta con la simulación. Dispersión de 0,4 dB por paquete. Cuesta ≈ 2N mult. y 4N sumas reales (`cost.noise_var_diff2`).

NMSE (dB), cadena completa:

| estimador | mult. reales | 0 dB | 10 dB | 20 dB | 30 dB | 40 dB |
|---|---|---|---|---|---|---|
| LS | 0 | 0,0 | −10,1 | −20,1 | −30,0 | −40,2 |
| LMMSE ideal | 234 256 | −19,0 | −28,1 | −37,5 | −46,9 | −56,7 |
| LMMSE robusto (σ² est.) | 234 256 | −11,5 | −21,1 | −30,8 | −40,5 | −50,6 |
| Wiener FIR K=9 (σ² est.) | 8 712 | −8,2 | −17,3 | −25,9 | −35,5 | −45,5 |
| DFT L=16 (pre=4) | 8 256 | −11,4 | −17,9 | −19,6 | −19,7 | −19,8 |
| DFT L=32 (pre=4) | 8 320 | −8,8 | −16,7 | −19,7 | −20,1 | −20,2 |
| DCT L=16 | 15 488 | −11,7 | −21,9 | −31,7 | −40,2 | −44,6 |
| DCT L=31 | 30 008 | −8,9 | −19,0 | −29,0 | −38,7 | −47,4 |
| DCT bloques B=8 L=2 | 1 088 | −6,2 | −16,3 | −26,3 | −36,2 | −45,5 |

Validación (`tests/test_estimators.py`):
- sin truncar ni filtrar, cada estimador devuelve LS;
- el LMMSE ideal simulado coincide con tr(R − R(R+σ²I)⁻¹R)/tr(R) (±0,25 dB a 0, 20 y 40 dB);
- el MSE del Wiener FIR en los tonos interiores coincide con el teórico (diseño ideal y robusto);
- ningún estimador mejora al LMMSE ideal;
- el estimador de σ² no tiene sesgo e ignora el hueco DC;
- con el margen de −50 ns, la σ² verdadera es la mejor elección de diseño;
- la interpolación LMMSE de LTF 2x a 242 tonos funciona.

## Barridos (`python src/run_level2_sweeps.py`, ≈5 min → `outputs/level2_20mhz_sweeps_{B,D,E}.{csv,png}`)
Evaluación en frecuencia (H_LS = H + Z, equivalente exacto a la cadena temporal), 2000 realizaciones de TGax B, σ² conocida salvo en la sección de σ².

- **Diseño robusto: margen antes de τ=0.** Con el PDP uniforme en [0, 0,8 µs], a 10 dB la σ² verdadera daba peor NMSE (−19,7 dB) que diseñar para 20–40 dB (−20,9 dB). La causa es que el camino principal está en τ=0, en el borde del PDP de diseño, y su respuesta discreta (sinc) tiene energía en retardos negativos. Con τ_min = −25 a −50 ns el comportamiento vuelve a ser el teórico y se ganan 1,4–2 dB a coste cero (−50 ns es ahora el valor por defecto). τ_max = 0,4 µs da 2 dB más que 0,8 µs en TGax B, pero sería optimista con D/E.
- **Wiener FIR K:** la mejora se satura hacia K ≈ 13–17 (a 30 dB: K=3 −34,3, K=9 −35,5, K=17 −37,0 dB). A partir de ahí no mejora, porque cada borde de banda deja (K−1)/2 tonos con LS ("bordes sin tratar").
- **DFT:** el suelo baja despacio con L (−17,9 dB con L=8 → −23,1 dB con L=64, a 40 dB) a costa de más ruido a baja SNR; el coste apenas cambia (domina la FFT). Precursores con L=16: pre=0 → −14,8 dB, pre=4–6 → −19,8/−20,0 dB.
- **DCT clásica: la L óptima depende de la SNR** (L≈8 a 10 dB, 16 a 30 dB, 24–31 a 40 dB). Con DCT/IDCT parciales (coste 4NL), L=12–16 está en la frontera de Pareto (−39,4/−40,2 dB a 30 dB con 11,6k/15,5k mult.).
- **DCT por bloques B=8:** L=1 (media de 8 tonos) es la mejor por debajo de ~25 dB, pero tiene suelo en −33 dB; L=2 es la mejor a 30–40 dB. El solape del 50 % (62 bloques) mejora solo 0,4 dB y cuesta el doble. Con B=16 y L=2 se llega a −38,7 dB a 30 dB, pero el coste de Mod. Lee solo se conoce para B=8.
- **Frontera de Pareto a 30 dB (σ² conocida):** LS (0) → DCT bloques B=8 L=2 (1 088 mult., −36,2) → solape 50 % (2 108, −36,6) → DCT L=12 (11 616, −39,4) → DCT L=16 (15 488, −40,2) → LMMSE ideal (234 256, −46,9). El LMMSE robusto (−40,6 dB) queda dominado por la DCT L=16, que cuesta 15 veces menos.

### σ² estimada frente a conocida (SNR 10–40 dB en pasos de 2,5 dB, para incluir puntos a mitad de la tabla)
| | paso de tabla 1 dB | 5 dB | 10 dB | SNR de diseño fija 30 dB | fija 20 dB |
|---|---|---|---|---|---|
| LMMSE robusto: pérdida máx. / media | 0,01 / 0,00 | 0,04 / 0,01 | 0,12 / 0,04 | 1,00 / 0,23 | 5,7 / 1,2 |
| Wiener K=9: pérdida máx. / media | 0,01 / 0,00 | 0,22 / 0,05 | 0,84 / 0,17 | 1,86 / 0,57 | 13,7 / 3,9 |

Conclusión: estimar σ² por segundas diferencias y usar una tabla de 9 puntos (cada 5 dB) cuesta ≤ 0,2 dB. La memoria se multiplica por 9 (9·N² palabras en el LMMSE; 81 en el Wiener K=9).

Observaciones:
- **Truncación DFT: suelo de ≈ −20 dB.** No es un fallo: con los 256 tonos (sin nulos) el suelo sigue en −19 dB. Es la fuga de un canal cuyos retardos no son múltiplos de 1/Fs (rejilla TGax de 10 ns frente a muestras de 50 ns; van de Beek 1995, Edfors 1998), más la de los tonos nulos.
- EVM: con 1 LTF, LS pierde ≈ 3 dB respecto a la CSI perfecta y el resto 1–3 dB; la DFT satura en ≈ −16 dB.

## L de la DCT
La L óptima de la DCT depende de la SNR y, sobre todo, de la dispersión de retardo (ver la comparación entre modelos). Se probó una L adaptativa por paquete (SURE) y se descartó del benchmark para no multiplicar variantes (queda en el historial de git). El benchmark usa L fijas: L=16 y L=31 (L ≈ 2NΔf·GI, cubre el GI).

Pendiente: bordes del Wiener con filtros propios; LTF 2x. En lugar del PER (requiere LDPC) se usa la pérdida de SNR para alcanzar el EVM de cada MCS (sección final).

## Comparación entre modelos TGax B/D/E (`python src/run_level2_summary.py` → `outputs/level2_20mhz_summary.{csv,png}`)
Requiere haber ejecutado antes `run_level2_estimators.py` con MODEL=B, D y E. Usa la cadena completa con σ² estimada. La frontera de Pareto incluye solo estimadores realizables; el LMMSE ideal es la cota (* = en la frontera).

NMSE (dB) a 30 dB:

| estimador | mult. reales (peor caso) | B | D | E |
|---|---|---|---|---|
| LS | 0 | −30,0* | −30,1* | −30,0* |
| DCT bloques B=8 L=2 | 1 088 | −36,2* | −35,0* | −30,6* |
| DFT L=16 (pre=4) | 8 256 | −19,7 | −20,0 | −19,3 |
| Wiener FIR K=9 (σ̂²) | 8 712 | −35,5 | −35,4* | −34,8* |
| DCT L=16 | 15 488 | −40,2* | −32,8 | −17,5 |
| DCT L=31 | 30 008 | −38,7 | −37,2* | −33,2 |
| LMMSE robusto (σ̂²) | 234 256 | −40,5* | −40,6* | −40,6* |
| LMMSE ideal (cota) | 234 256 | −46,9 | −43,4 | −41,9 |

Conclusiones:
- **El orden depende del canal. Ajustar un estimador barato con un solo modelo es peligroso.** La DCT con L=16 es la mejor opción de coste medio en B (−40,2 dB), pero en E cae a −17,5 dB, *peor que LS*. La causa es que L tiene que cubrir la dispersión de retardo: L ≈ 2NΔf·τ, que con τ = GI = 0,8 µs da 31.
- **El LMMSE robusto es el único insensible al modelo** (−40,6 dB en B, D y E, con σ² estimada), y su distancia a la cota baja de 6,4 dB (B) a 1,3 dB (E). Cuesta 234k mult. y 13·N² palabras de memoria con la tabla por SNR del benchmark (cada 5 dB, 0–60 dB). Con τ_max = 0,4 µs mejora en B y D (−42,6 dB), pero no en E, porque τ_max tiene que cubrir el GI.
- **La DCT por bloques (≈1,1k mult.) está en la frontera en los tres modelos.**
- **El Wiener FIR K=9 entra en la frontera en D y E** y apenas depende del modelo (−34,8 a −35,5 dB).
- **La truncación DFT no sirve en ningún modelo** (suelo de ≈ −20 dB).
- Barridos en D/E (`run_level2_sweeps.py`): la frontera de σ² conocida a 30 dB es D: bloques → Wiener K=13/17 → DCT L=24/31 → LMMSE robusto; E: bloques L=3–4 → Wiener K=3…13 → LMMSE robusto. Estimar σ² cuesta como mucho 0,16 dB (D) y 0,10 dB (E) con una tabla cada 5 dB.

## Pérdida de SNR por MCS (`python src/run_level2_snr_loss.py`, ≈20 min → `outputs/level2_20mhz_snr_loss{,_evm}.csv`, `.png`)
Métrica de enlace del benchmark en lugar del PER (no hay LDPC): **SNR adicional que necesita cada estimador, frente a CSI perfecta, para alcanzar el EVM objetivo de cada MCS**. Conjunto de estimadores: `src/wlanbe/benchmark.py` (el mismo que en `run_level2_estimators.py`).

Supuestos (declarados):
- EVM objetivo = límite de EVM del transmisor en 802.11ax/be: MCS7 (64-QAM 5/6) −27 dB, MCS9 (256-QAM 5/6) −32 dB, MCS11 (1024-QAM 5/6) −35 dB, MCS13 (4096-QAM 5/6) −38 dB (**verificar** contra la norma). Se usa como EVM necesario en recepción. Es una aproximación: con LDPC el umbral real de PER sería distinto, pero la pérdida relativa entre estimadores es lo que se compara.
- EVM ZF esperado por paquete, en forma cerrada: EVM² = media_k |H/Ĥ − 1|² + σ²/|Ĥ|², sobre los 234 tonos de datos. Es la media exacta sobre símbolos de potencia unidad y ruido (`tests/test_benchmark.py` la contrasta con 1024-QAM simulada, ±0,05 dB). Media de los dB entre paquetes.
- H_LS = H + ruido en frecuencia, con σ² del LTF estimada por segundas diferencias (equivalente exacto de la cadena temporal: sin ISI, escala de ruido validada). Se usan números aleatorios comunes: los mismos 500 canales y vectores de ruido en cada SNR (0–60 dB, paso 1 dB).
- SNR necesaria: primer cruce del objetivo, con interpolación lineal. "n.a." = el suelo de EVM del estimador (a 60 dB) está por encima del objetivo.

SNR necesaria con CSI perfecta (dB): B 31,5 / 36,5 / 39,5 / 42,5; D 33,4 / 38,4 / 41,4 / 44,4; E 34,4 / 39,4 / 42,4 / 45,4 (MCS 7 / 9 / 11 / 13). Es el objetivo más 4,5–7,4 dB, por los tonos desvanecidos dentro del paquete.

Pérdida de SNR (dB) frente a CSI perfecta:

| estimador | mult. reales | B: MCS7 / 9 / 11 / 13 | D: MCS7 / 9 / 11 / 13 | E: MCS7 / 9 / 11 / 13 |
|---|---|---|---|---|
| LS | 0 | 3,1 / 3,1 / 3,0 / 3,0 | 3,0 / 3,0 / 3,0 / 3,0 | 3,1 / 3,1 / 3,1 / 3,0 |
| DCT bloques B=8 L=2 | 1 088 | 1,0 / 1,1 / 1,1 / 1,3 | 1,6 / 3,5 / 9,4 / n.a. | n.a. (suelo −25,7 dB) |
| DFT L=16 / 32 (pre=4) | 8 256 / 8 320 | n.a. (suelo ≈ −16 dB) | n.a. | n.a. |
| Wiener FIR K=9 (σ̂²) | 8 712 | 1,2 / 1,2 / 1,2 / 1,2 | 1,2 / 1,4 / 1,7 / 2,2 | 1,5 / 2,2 / 3,1 / 4,9 |
| DCT L=16 | 15 488 | 0,5 / 0,9 / 1,5 / 2,9 | 5,9 / n.a. / n.a. / n.a. | n.a. (suelo −11 dB) |
| DCT L=31 | 30 008 | 0,6 / 0,7 / 0,8 / 1,0 | 1,1 / 2,3 / 4,4 / n.a. | 4,2 / n.a. / n.a. / n.a. |
| LMMSE robusto (σ̂²) | 234 256 | 0,4 / 0,4 / 0,4 / 0,4 | 0,4 / 0,4 / 0,4 / 0,4 | 0,4 / 0,4 / 0,4 / 0,4 |
| LMMSE ideal (cota) | 234 256 | 0,1 | 0,2 | 0,3 |

Conclusiones:
- **LS pierde 3 dB en todos los casos** (un LTF con la misma SNR que los datos duplica el ruido efectivo). Es la referencia que cualquier estimador tiene que mejorar.
- **El EVM es más exigente que el NMSE con los estimadores que tienen suelo.** El error relativo |H/Ĥ − 1|² pesa mucho en los tonos desvanecidos. La DCT por bloques tiene un NMSE de −30,6 dB en E a 30 dB, pero un suelo de EVM de −25,7 dB, así que no llega ni a MCS7. Con el NMSE solo, su posición en la frontera de Pareto en E era engañosa.
- **Solo el LMMSE robusto se mantiene a ≤ 0,4 dB en todos los modelos y MCS.** Es el único estimador "seguro" sin conocer el canal, a 234k mult.
- **Entre los de bajo coste, el Wiener FIR K=9 es el más robusto** (≤ 1,2 dB en B; ≤ 4,9 dB en E a MCS13; siempre llega). La DCT por bloques es la mejor en B (≈1 dB por 1,1k mult.), pero se rompe en D a MCS altos y en E.
- **La pérdida crece con la MCS en los estimadores con suelo**: el orden de los estimadores depende de la MCS objetivo, además del canal.

## Resultados a 80 y 320 MHz (`BW=80|320` en `run_level2_estimators.py`, `run_level2_summary.py`, `run_level2_snr_loss.py`)
Mismo conjunto congelado (`src/wlanbe/benchmark.py`). Paquetes por SNR: 500 (80 MHz) y 200 (320 MHz) para el NMSE; 300 y 150 para la pérdida de SNR. Con 150 paquetes la precisión de la pérdida es de ≈ ±0,1–0,2 dB. Por eso, en algún caso aislado el LMMSE robusto sale por delante del ideal: E, MCS7 a 320 MHz, 0,22 frente a 0,26 dB.

**Procesado por segmento a 320 MHz.** Los 4 RU996 están separados por huecos de 5 a 23 tonos. Si Wiener, DCT y DCT por bloques tratan los 3984 tonos como contiguos, su suelo sin ruido sube 3–13 dB (TGax B: DCT L=249 −39,8 dB frente a −48,7 dB por segmento; Wiener −47,2 frente a −60,2 dB; TGax E: Wiener −34,9 frente a −44,4 dB). Por eso a 320 MHz se aplican por segmento de 80 MHz (996 tonos, los mismos parámetros que a 80 MHz). El coste es el de 80 MHz ×4 (`cost.per_segment`), y para la DCT es 4 veces menor que tratando todo el canal. La DFT y el LMMSE usan las posiciones reales sobre todo el canal.

NMSE (dB) a 30 dB, con σ² estimada (* = frontera de Pareto):

| estimador | mult. 20 / 80 / 320 MHz | B: 20 / 80 / 320 | D: 20 / 80 / 320 | E: 20 / 80 / 320 |
|---|---|---|---|---|
| LS | 0 | −30,0 / −30,0 / −30,0 | −30,1 / −30,0 / −30,0 | −30,0 / −30,1 / −30,0 |
| DCT bloques B=8 L=2 | 1 088 / 4 284 / 17 136 | −36,2 / −35,9 / −36,0 | −35,0 / −34,6 / −34,6 | −30,6 / −30,3 / −30,3 |
| Wiener FIR K=9 | 8 712 / 35 856 / 143 424 | −35,5 / −35,7 / −35,8 | −35,4 / −35,8 / −35,8 | −34,8 / −35,5 / −35,4 |
| DFT L=GI (pre) | 8 256 / 41 216 / 197 632 | −19,7 / −24,5 / −24,3 | −20,0 / −24,8 / −24,2 | −19,3 / −23,3 / −23,1 |
| DCT L=GI/2 | 15 488 / 250 992 / 1 003 968 | −40,2 / −41,2 / −41,1 | −32,8 / −36,8 / −36,8 | −17,5 / −18,4 / −18,6 |
| DCT L=GI | 30 008 / 498 000 / 1 992 000 | −38,7 / −38,9 / −38,9 | −37,2 / −38,1 / −38,1 | −33,2 / −35,8 / −35,6 |
| LMMSE robusto | 234 256 / 3 968 064 / 63 489 024 | −40,5 / −41,3 / −41,6 | −40,6 / −41,4 / −41,6 | −40,6 / −41,5 / −41,5 |
| LMMSE ideal (cota) | igual | −46,9 / −49,5 / −51,0 | −43,4 / −45,8 / −47,0 | −41,9 / −44,9 / −45,9 |

(DCT L=GI/2 y L=GI: 16 y 31 a 20 MHz; 63 y 125 a 80 MHz y por segmento a 320 MHz.)

Pérdida de SNR (dB) frente a CSI perfecta, MCS 7 / 9 / 11 / 13 ("n.a." = no llega):

| estimador | BW | B | D | E |
|---|---|---|---|---|
| LS | 20 / 80 / 320 | 3,0–3,1 / 3,0–3,2 / 3,1–3,4 | 3,0 / 3,1–3,2 / 2,9 | 3,0–3,1 / 2,9–3,1 / 3,0–3,1 |
| DCT bloques B=8 L=2 | 20 | 1,0 / 1,1 / 1,1 / 1,3 | 1,6 / 3,5 / 9,4 / n.a. | n.a. |
| | 80 | 1,1 / 1,2 / 1,4 / 1,8 | 2,3 / 7,8 / n.a. / n.a. | n.a. |
| | 320 | 1,3 / 1,6 / 1,7 / 2,4 | 2,5 / 15,4 / n.a. / n.a. | n.a. |
| Wiener FIR K=9 | 20 | 1,2 / 1,2 / 1,2 / 1,2 | 1,2 / 1,4 / 1,7 / 2,2 | 1,5 / 2,2 / 3,0 / 4,9 |
| | 80 | 1,1 / 1,1 / 1,1 / 1,1 | 1,1 / 1,2 / 1,4 / 1,7 | 1,3 / 1,7 / 2,4 / 3,7 |
| | 320 | 1,3 / 1,3 / 1,3 / 1,3 | 1,1 / 1,4 / 1,9 / 2,5 | 1,4 / 2,1 / 3,1 / 5,6 |
| DFT (L=GI y 2GI) | todos | n.a. | n.a. | n.a. |
| DCT L=GI/2 | 20 / 80 / 320 | MCS13: 2,9 / 1,4 / 2,3 | solo MCS7: 5,9 / 1,8 / 3,2 | n.a. |
| DCT L=GI | 20 | 0,6 / 0,7 / 0,8 / 1,0 | 1,1 / 2,3 / 4,4 / n.a. | 4,2 / n.a. / n.a. / n.a. |
| | 80 | 0,6 / 0,6 / 0,7 / 0,8 | 0,8 / 1,4 / 2,1 / 3,8 | 2,1 / 6,9 / n.a. / n.a. |
| | 320 | 0,8 / 0,8 / 0,9 / 1,1 | 1,2 / 2,3 / 4,2 / 11,6 | 3,1 / n.a. / n.a. / n.a. |
| LMMSE robusto | 20 / 80 / 320 | 0,3–0,4 | 0,2–0,4 | 0,2–0,4 |
| LMMSE ideal (cota) | 20 / 80 / 320 | 0,0–0,1 | 0,0–0,2 | 0,1–0,3 |

SNR necesaria con CSI perfecta, MCS7 / MCS13 (dB): 20 MHz B 31,5 / 42,5, E 34,4 / 45,4; 80 MHz B 33,7 / 44,7, E 36,0 / 47,0; 320 MHz B 36,5 / 47,5, E 36,8 / 47,8. Sube con el ancho de banda porque cada paquete tiene más tonos desvanecidos (media por paquete de 1/|H|²).

Conclusiones:
- **Las conclusiones de 20 MHz se mantienen a 80 y 320 MHz.** Con los parámetros escalados (retardo) o fijos en tonos, el NMSE de cada estimador cambia ≤ 1 dB entre anchos de banda, salvo la DFT, cuyo suelo mejora de −20 a −24 dB pero sigue sin servir. La única excepción es el suelo por los huecos a 320 MHz, que se evita procesando por segmento.
- **El coste es lo que cambia.** El LMMSE crece con N² (234k → 4,0M → 63,5M mult., con 13·N² palabras de tabla: 206 M palabras a 320 MHz); el resto crece con N. A 320 MHz el LMMSE robusto cuesta 440 veces más que el Wiener K=9 para ganar 1–5 dB de SNR.
- **Wiener FIR K=9 es la opción robusta de bajo coste en todos los anchos de banda:** llega a todas las MCS en B, D y E con ≤ 1,3 dB en B y ≤ 5,6 dB en E a MCS13 (143k mult. a 320 MHz). Los fabricantes usan Wiener según Ghost-LSNet, y estos resultados son coherentes con ello.
- **La DCT por bloques (la más barata) y la DCT con L ajustada solo sirven con canales cortos** (B, o D a MCS bajas). La DCT tiene que cubrir el GI (L=GI) para no romperse en D/E.

## Contraste con Ghost-LSNet (80 MHz, TGn B y D, 0–40 dB)
Ghost-LSNet (Zhang et al., ICC 2026; tabla de extracción P01) compara su red con Wiener en 802.11be a 80 MHz (996 subportadoras), con TGn B y D y SNR de 0 a 40 dB. Su orden de MSE es GLSNet ≈ LSNet < DNCNN < Wiener. **No da el coste ni la definición del Wiener** (orden, PDP de diseño, σ² conocida o estimada). Nuestro Wiener FIR K=9 (σ² estimada, PDP uniforme de 0,8 µs) frente a LS, NMSE en dB:

| SNR (dB) | 0 | 10 | 20 | 30 | 40 |
|---|---|---|---|---|---|
| B: LS | 0,1 | −10,1 | −19,9 | −30,0 | −40,0 |
| B: Wiener FIR K=9 | −8,8 | −17,9 | −26,2 | −35,7 | −45,6 |
| B: LMMSE robusto / ideal | −11,8 / −20,8 | −21,7 / −30,5 | −31,3 / −39,8 | −41,3 / −49,5 | −51,4 / −59,4 |
| D: LS | −0,2 | −10,1 | −20,0 | −30,0 | −40,0 |
| D: Wiener FIR K=9 | −9,2 | −18,2 | −26,6 | −35,8 | −44,4 |
| D: LMMSE robusto / ideal | −12,1 / −17,4 | −21,7 / −26,3 | −31,5 / −35,9 | −41,4 / −45,8 | −51,3 / −55,6 |

El Wiener gana a LS ≈ 9 dB a 0 dB y 5–6 dB de 10 a 40 dB, por 36k mult. reales por estimación. Ghost-LSNet declara 1,922 GFLOPs (verificar si es por estimación o por lote de 8), unas 50 000 veces más. **Pendiente:** leer en sus figuras el MSE de su Wiener y de LS para comprobar la diferencia (no se ha podido acceder al artículo desde esta sesión; no se inventan cifras).
