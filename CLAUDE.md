# RIA P3 — Seguimiento autónomo de un vehículo guía en la RoboboCity

Asignatura Robótica Inteligente Aplicada (Grado IA, UDC, 2026/27). Práctica 3, por parejas. Duración 5 semanas.
Percepción del guía y del carril, reentrenamiento en simulación y transferencia al Robobo real. **Objetivo prioritario: configuración C4.**

Fuente de verdad: `RIA_P3_enunciado.pdf` (raíz del repo). Ante cualquier duda, manda el enunciado al pie de la letra.

- **Entrega: domingo 13/12/2026, 23:59, campus online (.zip).**
- **Defensa:** semana del 14 al 18 de diciembre (fecha por determinar). Hay que conocer el código, las percepciones, la configuración del algoritmo, los perfiles externos y saber interpretar los resultados de transferencia.
- **Demostración presencial en la RoboboCity real: OBLIGATORIA** (fecha y hora por determinar). El guía real lo programa el profesorado con los mismos modos que el guía simulado.

## 1. Objetivo

El Robobo **seguidor** sigue al Robobo **guía** por el **anillo exterior de la RoboboCity**, manteniendo una **separación segura** y procurando **permanecer dentro de su carril**. Primero en simulación, después transferido al robot real.

- La tarea se resuelve entrenando una **política de RL o un algoritmo evolutivo (EA)**. **No se piden controladores manuales ni reglas de seguimiento**: la navegación se aprende (el propósito es analizar capacidades y limitaciones del aprendizaje).
- Dos percepciones **imprescindibles** (se pueden añadir otras):
  1. **Detección del propio Robobo guía, SIN pelota verde.**
  2. **Detección de carriles a partir del streaming de la cámara.**
- La observación en ejecución sale **exclusivamente de los sensores del Robobo**. La información privilegiada del simulador **solo** puede usarse en simulación.
- Prioridad: **C4 = modo variable con paradas** (la más compleja).

## 2. Requisitos funcionales obligatorios

### 2.1 Detección y redescripción del carril
- Desde `camera/image_raw`. Visión tradicional (**OpenCV**) o **red neuronal** (p. ej. CNN): **justificar la elección**.
- Redescripción **explícita** (variables geométricas calculadas de las detecciones) o **aprendida** (características de una CNN que alimentan la política).
- El grupo decide qué información del carril recibe la política (p. ej. desplazamiento lateral, ángulo a un punto adelantado del centro del carril, curvatura).
- **Siempre un indicador de validez** de la percepción del carril (cuán fiable es).
- Interfaz de observación y procedimiento de detección deben **funcionar en simulación y en el robot real**.

### 2.2 Detección y redescripción del Robobo guía
- Recomendado `readDetectedObject` (**topic `detected_object`** en ROS 2) para no saturar el streaming de cámara.
- En simulación el guía es un objeto detectable; en el real hay un **modelo preentrenado**. **Se valora entrenar un detector propio.**
- Representación mínima para la política: **guía visible, posición horizontal relativa y tamaño aparente** (análoga al blob de P1/P2).
- **Justificar la normalización** y la **gestión de detecciones ausentes o poco fiables**.

### 2.3 Política de seguimiento
- Entrenada en simulación con **observación normalizada** que combine **al menos detección del guía + percepción del carril** (más otras justificadas).
- Acción de desplazamiento **continua sobre `cmd_vel`**.
- **Estudiar** si incluir PAN/TILT (atril) en el espacio de acción mejora el reconocimiento; justificar su incorporación (ojo: mover pan/tilt cambia valores del espacio de percepción).

### 2.4 Configuración externa, transferencia y reality gap
- **Todos** los valores ajustables en **YAML o JSON**, con **un perfil para simulación y otro para el robot real** (p. ej. `perfil_sim.json`, `perfil_real.json`).
- Cambiar de entorno = **seleccionar el perfil, sin tocar código**.
- **Indicar las unidades de todos los parámetros.**
- Cada perfil incluye como mínimo:
  - **Cámara:** tilt, resolución, frecuencia esperada, antigüedad máxima de imagen.
  - **Detección de carril:** región de interés, umbrales de color o de red, escalado de salidas.
  - **Detección del guía:** confianza mínima, normalización del tamaño aparente.
  - **Política:** normalización de observaciones, escalado y límites de `v` y `w`, ruta del modelo.
  - **Seguridad operativa:** tiempo máximo sin carril, periodo de control.

## 3. Desarrollo y pruebas

### 3.1 Percepciones y observaciones
- Comprobar la detección del guía con `readDetectedObject`; desarrollar la del carril desde `camera/image_raw`.
- Documentar: representaciones elegidas, indicador de validez del carril, normalización y diferencias sim ↔ real.
- Si se entrena detector propio: describir datos y procedimiento.

### 3.2 Entrenamiento e integración
- Integrar guía + carril en la observación; **reentrenar en simulación** y **evaluar en C4**.
- Describir: acciones `cmd_vel`, posibles movimientos PAN/TILT, tratamiento de observaciones no válidas.
- **Mismo código para simulación y robot real**; cámara, percepción, normalización, actuación y seguridad operativa se cargan del perfil externo.
- **Basta 1 semilla**, pero la política obtenida tiene que ser válida **tanto en simulador como en robot real**.

### 3.3 Transferencia al robot real y reducción del reality gap
- Método libre (combinables), **justificado** y **medido con las mismas métricas antes y después** del ajuste:
  - Calibrar motores (rectas cronometradas, giros sobre sí mismo) → corregir escalado de la acción en el perfil.
  - Calibrar detecciones: guía a distancias conocidas (p. ej. 0,25 / 0,35 / 0,50 m) y robot en posiciones conocidas del carril, **en ambos mundos**; comparar lo que entrega cada detector.
  - Ajustar la percepción del carril al aspecto real de las líneas y a la iluminación.
  - Aleatorización de dominio más amplia, informada por esas medidas.
  - Afinado de la política con datos reales.
  - Mezcla de imágenes de simulación y reales.
- **Evaluación en real:** C4, **siempre con la misma iluminación en el aula**. Se mide: recorridos completados sin intervención, salidas de carril por recorrido, contactos con el guía, paradas del guía superadas. La permanencia en carril es **métrica, no condición absoluta**.

## 4. Evaluación y criterios de superación

Se evalúa el sistema **aprendido** y su transferencia (no un controlador manual ni una garantía absoluta de seguridad). Prioridad C4.

| Criterio | Qué se mide |
|---|---|
| **Carril** | Nº de salidas del carril por recorrido. Métrica: **% de pasos de tiempo** con el seguidor fuera del carril |
| **Seguimiento** | Recorridos completados sin intervención, separación segura, respuesta a variaciones del guía |
| **Paradas** | Nº de paradas del guía superadas (detención segura + reanudación sin intervención) |
| **Contactos** | Nº de contactos seguidor ↔ guía por recorrido |
| **Transferencia** | Mismas métricas antes y después de reducir el reality gap, iluminación constante |

## 5. Consideraciones y posibles errores (tratar en la memoria)

- **Apariencia sim ↔ real** (textura, iluminación, perspectiva) degrada el carril: documentar adaptaciones con iluminación fija en las comparaciones reales.
- **Calibración de percepción:** posición/tamaño del guía y variables del carril difieren sim ↔ real; comparar salidas en situaciones conocidas.
- **Frecuencias y retardos:** imágenes, detecciones y `cmd_vel` van a ritmos distintos. **Controlar la antigüedad máxima de imagen** y **declarar el periodo de control**.
- **Detecciones inválidas:** el **indicador de validez del carril** y la **visibilidad del guía** deben estar en la observación. Explicar qué pasa cuando faltan datos y **cuándo se activa una parada operativa**.

## 6. Entregables (.zip)

1. **Memoria PDF**: máx. **6 páginas + anexos**, **Calibri 11 pt**, interlineado sencillo, **texto justificado**, figuras y tablas **numeradas, con pie y unidades**. Contenido mínimo:
   1. **Diseño:** flujo de percepción del guía y del carril, redescripción, observación normalizada, acción continua, arquitectura de la política.
   2. **Percepción:** carril con OpenCV o red neuronal, validez de observaciones, calibración en sim y real.
   3. **Entrenamiento:** configuración y parámetros del algoritmo, recompensa, modelo final.
   4. **Parametrización:** estructura de los perfiles sim/real, unidades, normalizaciones, límites de acción, tratamiento de datos no válidos.
   5. **Resultados:** métricas por configuración (recorridos sin intervención, salidas de carril, contactos, paradas superadas).
   6. **Reality gap:** método elegido, medidas de calibración, comparación con las mismas métricas antes/después, iluminación constante.
   7. **Conclusiones:** capacidades y límites, generalización, errores perceptivos, mejoras.
   8. **Vídeo:** Robobo físico siguiendo al guía en la RoboboCity real, con **variaciones de velocidad y paradas** del guía visibles.
2. **Declaración de uso de IA**: documento aparte, **1 página máx.**: herramientas y para qué; contribución propia vs. de la IA.
3. **Código fuente comentado** completo + perfiles YAML/JSON sim y real + **modelos SAC** y **modelos perceptivos** usados, con instrucciones para **entrenar, evaluar y ejecutar sin modificar código** al cambiar de entorno.
4. **Modelos y registros:** modelo entrenado en sim, modelos perceptivos propios (si los hay), perfiles, registros de entrenamiento y evaluación. **Si hay afinado/reentrenamiento con datos reales, ese modelo se entrega por separado.**
   - Registros mínimos: **marcas temporales, validez del carril, detección del guía, observación normalizada, acciones `cmd_vel`, configuración C1–C4, recorridos completados sin intervención, salidas de carril, contactos y paradas superadas**. Deben permitir comparar antes/después de los ajustes.

### Reglas de las figuras (penalización importante si se incumplen)
- Generadas **desde los registros, con código propio**. **Nada de capturas de consola** como sustituto.
- Ejes con qué representan, magnitud y **unidad**.
- **Título y leyenda** obligatorios.
- Claramente legibles.
- Explicadas **e interpretadas** en el texto (no solo describir lo que se ve). Una figura que no se sepa interpretar penaliza.

## Ambigüedades del enunciado (a tener en cuenta)

- El ap. 1 permite **RL o EA**, pero 2.1 habla de "alimentar la política SAC" y 6.2 pide "los modelos SAC". Si se usa otro algoritmo (p. ej. NEAT de la P2), justificarlo y entregar el modelo equivalente; ante la duda, SAC es la vía que el enunciado presupone.
- Los recorridos en real se miden en C4; los registros piden campo "configuración C1–C4" y la memoria "métricas por configuración".

## Restricciones prácticas heredadas (siguen vigentes)

- **`step()` debe devolver una observación posterior a aplicar la acción** (esperar a mensajes con timestamp posterior al envío). Con cámara y `detected_object` a ritmos distintos esto aplica a ambos flujos + antigüedad máxima de imagen del perfil.
- `cmd_vel` se detiene si no recibe órdenes en 0,5 s de tiempo real.
- Mismo multiplicador de velocidad del simulador y mismas físicas en entrenamiento y evaluación (declararlo).
- Nodo puente solo con los módulos necesarios (ahora hacen falta cámara y detección de objetos; `sim` solo en simulación).
- Todo cambio de código/config se anota en `docs/CAMBIOS.txt`.
- Los resultados exigen ejecuciones reales. Un resultado negativo bien diagnosticado, con evidencia, es válido.

## Material reutilizable de prácticas anteriores

Estructura del repo: la P3 vive en la raíz; `P1/` y `P2/` son carpetas autocontenidas (se ejecutan desde dentro, ver su `README.md`). No modificarlas salvo que se pida: son lo entregado.

- **P1** (`P1/p1_robobo_env.py`, `P1/p1_entrenar.py`, `P1/p1_evaluar.py`, `P1/p1_graficas_eval.py`): entorno Gymnasium + SAC/PPO con blobs verdes, reinicio por conexión directa a RoboboSim, evaluador con verdad del terreno.
- **P2** (`P2/p2_neat.py`, `P2/p2_controladores.py`, `P2/p2_evaluar.py`, `P2/p2_graficas.py`, `P2/p2_evol/`): neuroevolución NEAT, evaluador anexo B ampliado con **C4** (variable con paradas, cálculo de paradas desde la pose del guía) y modo `--real`. `P2/p1_*.py` es la versión más reciente de los módulos de la P1 (con `POSX_SIGNO`). `P2/entrega/` y `P2/P2_Aldana_Claudia.zip` = copia exacta de lo entregado.
- Registros de cambios: `P1/docs/CAMBIOS.txt` (P1 y P2, hasta el nº 51) y `docs/CAMBIOS.txt` (P3).
- En P3 la observación ya **no** usa la pelota verde: guía vía `detected_object` y carril vía `camera/image_raw`.

## Interfaz ROS 2 (namespace `/robobo/robot_0`)

| Recurso | Tipo | Notas |
|---|---|---|
| `camera/image_raw` | Image | streaming para detección de carril; controlar antigüedad máxima |
| `detected_object` | — | `readDetectedObject`; detección del guía (sim: objeto detectable; real: modelo preentrenado) |
| `base/cmd_vel` | Twist | linear.x m/s, angular.z rad/s; se detiene a los 0,5 s sin órdenes |
| `base/move_tilt` / `base/move_pan` | servicio | angle, speed (posible parte del espacio de acción) |
| `base/wheel/{left,right}/speed` | Int32 | velocidad medida (calibración de motores) |
| `smartphone/color_blobs` | BlobArray, 5 Hz | P1/P2; ya no es percepción obligatoria en P3 |
| `sim/robot_location`, `sim/pose`, `sim/set_robot_location`, `sim/reset_simulation` | — | **solo sim** (inicio de episodio, terminación, métricas) |
