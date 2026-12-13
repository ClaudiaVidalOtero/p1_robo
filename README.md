# RIA P3 — Seguimiento autónomo de un vehículo guía en la RoboboCity

Grado en IA, UDC, 2026/27. Un Robobo seguidor sigue al Robobo guía por el anillo
exterior de la RoboboCity con una política SAC (acción continua sobre `cmd_vel`)
que observa:

- **el guía**, con un detector propio (CNN, `p3_detector.py`) sobre `camera/image_raw`,
  sin pelota verde: visible, posición horizontal, tamaño aparente y confianza;
- **el carril**, con OpenCV (`p3_carril.py`) sobre `camera/image_raw`: desplazamiento
  lateral, ángulo, curvatura e indicador de validez.

El mismo código funciona en simulación y en el robot real. **Para cambiar de entorno
solo se elige el perfil** (`--perfil perfil_sim.json` o `--perfil perfil_real.json`),
sin tocar el código. Los perfiles indican las unidades en el sufijo de cada clave
(`_m`, `_s`, `_grados`, `_ms` = m/s, `_rads` = rad/s...; sin sufijo, adimensional).

## Contenido

| Ruta | Qué es |
|---|---|
| `perfil_sim.json`, `perfil_real.json` | Perfiles externos: cámara, carril, guía, política, seguridad operativa y recompensa |
| `p3_entorno.py` | Entorno Gymnasium: percepción, observación normalizada, acción, parada operativa y registro por paso |
| `p3_carril.py` | Detección y redescripción del carril (OpenCV) |
| `p3_detector.py` | Detector propio del guía (CNN, PyTorch): arquitectura y entrenamiento |
| `p3_etiquetar.py` | Calibración de la cámara de sim, etiquetado automático y dataset del detector |
| `p3_capturar_sim.py` | Captura de imágenes en sim con verdad del terreno (datos del detector) |
| `p3_calibrar_guia.py` | Calibración en sim a distancias conocidas (usa la pose real; solo sim) |
| `p3_capturar_real.py` | Calibración en el robot real: guía a distancias conocidas, carril y motores |
| `p3_medir_carril.py` | Medición del detector de carril frente a la verdad del terreno (sim) |
| `p3_entrenar.py` | Entrenamiento de SAC y prueba de la política |
| `p3_evaluar.py` | Evaluación C1–C4 en sim y en real y métricas del enunciado |
| `p3_graficas.py` | Figuras de calibración y aprendizaje generadas desde los registros |
| `p3_figuras_memoria.py` | Detectores sobre las imágenes reales de calibración y figuras y tablas de la memoria |
| `p3_modelos/politica_sac_s1.zip` (+ `.json`) | **Política final** (SAC, semilla 1, 30000 pasos en C4) y sus hiperparámetros |
| `p3_modelos/detector_guia.pt` (+ `.json`) | Detector propio del guía y su configuración y métricas |
| `p3_logs/` | Registros de entrenamiento, evaluación y calibración (ver abajo) |
| `p3_datos/` | Calibración de la cámara de sim y medidas en el robot real (`real/lab1*`) |

## 1. Instalación

Contenedor `pc-robobo` de la asignatura (ROS 2 con `robobo_ros2`). Desde Windows
(PowerShell, carpeta `pc-robobo/Windows`):

```powershell
.\start.ps1      # levanta el contenedor y abre un shell dentro
.\terminal.ps1   # cada shell adicional
```

Dentro del contenedor, una vez:

```bash
pip install --user robobosim stable-baselines3 gymnasium torch opencv-python scipy pandas
pip install --user --upgrade matplotlib     # el de Ubuntu no funciona con NumPy 2
```

Todos los comandos siguientes se lanzan **desde esta carpeta**.

## 2. Nodo puente (shell 1; dejarlo abierto)

```bash
# Simulación: RoboboSim en Windows, mundo Follow City, multiplicador de velocidad x1
ros2 run robobo_ros2 robobo_container --ros-args \
    -p ip:=host.docker.internal -p modules:="['camera','sim']"

# Robot real: móvil y PC en la misma wifi; IP la que muestra la app del Robobo seguidor
ros2 run robobo_ros2 robobo_container --ros-args \
    -p ip:=<IP_DEL_SEGUIDOR> -p modules:="['camera']"
```

- La percepción del guía es el detector propio sobre `camera/image_raw`, así que
  `object_recognition` solo hace falta si el perfil usa `guia.fuente = "detected_object"`.
- `sim` solo existe en el simulador y solo se usa para reiniciar episodios y medir
  métricas: **nunca** entra en la observación.
- Comprobar la conexión: `ros2 topic list | grep robobo` debe mostrar
  `/robobo/robot_0/camera/image_raw`.

## 3. Ejecutar la política final

El modelo se toma de `politica.modelo` del perfil (en los dos perfiles,
`p3_modelos/politica_sac_s1.zip`). `--modelo` permite usar otro.

**Simulación** (guía de RoboboSim en C4):

```bash
python3 p3_evaluar.py ejecutar --perfil perfil_sim.json --configs C4 --recorridos 5 --sin-pausa --etiqueta sac_s1
```

**Robot real** (guía real del profesorado en C4; la iluminación del aula, siempre la misma):

```bash
python3 p3_evaluar.py ejecutar --perfil perfil_real.json --configs C4 --recorridos 2 --etiqueta real_s1_tarde
```

En real cada recorrido termina al cumplirse `--duracion` (120 s por defecto) o con
Ctrl-C, y el operador teclea si hubo intervención, las salidas de carril, los
contactos y las paradas superadas. Registro por paso: `p3_logs/eval_<etiqueta>_C4.csv`.

Prueba rápida sin métricas: `python3 p3_entrenar.py probar --perfil perfil_sim.json --episodios 2`.

## 4. Métricas

Dentro del contenedor (no hace falta el puente ni el simulador; leen los registros de `p3_logs/`):

```bash
python3 p3_evaluar.py metricas --etiquetas sac_s1                    # sim
python3 p3_evaluar.py metricas --etiquetas real_antes real_s1_tarde  # real, antes / después del ajuste
```

Por recorrido y agregadas por configuración: recorridos completados sin intervención,
salidas de carril, % de pasos fuera del carril, contactos, paradas superadas,
separación y % de pasos en la banda segura. Salida: `p3_logs/eval_metricas_<etiquetas>_*.csv`.

## 5. Entrenar la política

RoboboSim en Follow City con el guía en C4 (se elige a mano en RoboboSim) y el puente
de simulación:

```bash
python3 p3_entrenar.py entrenar --perfil perfil_sim.json --pasos 30000 --semilla 1 --etiqueta sac_s1
```

Salidas: `p3_modelos/politica_sac_s1.zip` (+ `_buffer.pkl` para continuar con
`--continuar`), `p3_logs/monitor_sac_s1.monitor.csv` (por episodio),
`p3_logs/pasos_sac_s1.csv` (por paso) y copias cada 2500 pasos en `p3_checkpoints/`.

**Atención:** `perfil_sim.json` contiene los valores de recompensa y aleatorización de
los últimos experimentos. `sac_s1` se entrenó antes de esos cambios: con
`politica.v_max_ms` 0,30, `recompensa.k_carril` 1,0, sin `r_fuera_carril` ni `k_cerca`,
y `r_choque` 20. Para repetir exactamente `sac_s1` hay que poner esos valores en una
copia del perfil y entrenar con `--perfil` apuntando a ella. La política final se
ejecuta con `v_max_ms` 0,25.

## 6. Percepción: calibración y detector propio

**Detector del guía** (sim). Captura con verdad del terreno, calibración de la cámara,
dataset con la pelota borrada y entrenamiento:

```bash
python3 p3_capturar_sim.py --sesion s1 --duracion 300 --semilla 1   # entrenamiento
python3 p3_capturar_sim.py --sesion s2 --semilla 2                   # validación (otra semilla)
python3 p3_etiquetar.py calibrar --sesiones s1          # -> p3_datos/camara_sim.json
python3 p3_etiquetar.py dataset --sesiones s1 --nombre sim
python3 p3_etiquetar.py dataset --sesiones s2 --nombre s2
python3 p3_detector.py entrenar --datos sim --validacion s2 --epocas 30
```

Salida: `p3_modelos/detector_guia.pt` y `.json`, y `p3_logs/detector_entrenamiento.csv`.
Las imágenes y los `.npz` no se entregan (pesan cientos de MB); se regeneran con estos comandos.

**Calibración en sim** a distancias conocidas (puente con `object_recognition`, `camera` y `sim`):

```bash
python3 p3_calibrar_guia.py --etiqueta sim
```

**Calibración en el robot real** (guía colocado a mano con cinta métrica; carril y motores):

```bash
python3 p3_capturar_real.py guia    --sesion lab1 --iluminacion "aula, luces encendidas"
python3 p3_capturar_real.py carril  --sesion lab1_carril_recta
python3 p3_capturar_real.py motores --sesion lab1
```

De aquí salen, en `perfil_real.json`, `guia.escala_tamano` (tamaño aparente del guía
real frente al de sim), `politica.escala_v` / `escala_w` (motores) y los parámetros de cámara.

**Carril frente a la verdad del terreno** (sim):

```bash
python3 p3_medir_carril.py capturar --sesion c1 --modelo p3_modelos/politica_sac_s1.zip
python3 p3_medir_carril.py comparar --sesion c1 --config "actual:"
python3 p3_medir_carril.py figura   --sesion c1
```

## 7. Figuras

Sin ROS, desde los registros (`p3_graficas/`):

```bash
python3 p3_graficas.py --calib p3_logs/calib_guia_sim_20261202_160014.csv --aprendizaje sac_s1
python3 p3_figuras_memoria.py calibrar   # CNN y carril sobre las imágenes reales de lab1 (torch y opencv, sin ROS)
python3 p3_figuras_memoria.py figuras    # figuras de la memoria en p3_graficas/memoria/ (necesita pandas)
```

`calibrar` necesita las imágenes de `p3_datos/real/lab1*/`, que no se entregan; sus resultados sí
(`p3_logs/calib_real_lab1_*.csv`), así que `figuras` funciona sin ellas.

## Registros entregados (`p3_logs/`)

Los registros por paso guardan marcas temporales, validez del carril, detección del
guía, observación normalizada, acción y `cmd_vel`, configuración (C1–C4) y parada
operativa; en sim, además, la verdad del terreno para las métricas.

| Fichero | Contenido |
|---|---|
| `consola_sac_s1.txt`, `monitor_sac_s1.monitor.csv`, `pasos_sac_s1.csv` | Entrenamiento de `sac_s1` |
| `sac_s1_antes_de_reiniciar/` | Primer intento de `sac_s1`, interrumpido por un corte del puente; el modelo final se entrenó de nuevo desde cero |
| `eval_sac_s1_C4.csv`, `eval_metricas_sac_s1_*.csv`, `consola_eval_sac_s1.txt` | Evaluación en sim (C4) |
| `eval_real_antes_C4.csv` | Real **antes** de calibrar el tamaño del guía (política `sac_s2`) |
| `eval_real_s2_repe_C4.csv` | Real **después** de calibrar, misma política `sac_s2` (comparación antes/después con el mismo modelo) |
| `eval_real_s1_tam_C4.csv`, `eval_real_s1_repe_C4.csv`, `eval_real_s1_tarde_C4.csv` | Real **después** de la calibración, con `sac_s1` |
| `detector_entrenamiento.csv` | Pérdida y F1 por época del detector propio |
| `calib_guia_sim_*.csv`, `calib_guia_sim_*_motores.txt` | Calibración del guía y de los motores en sim |
| `latencia_guia_*.csv` | Latencia de las detecciones |
| `calib_real_lab1_guia.csv`, `calib_real_lab1_carril.csv` | Salida de la CNN y del detector de carril en las imágenes reales a posiciones conocidas |
| `eval_aleatorio_C4.csv`, `eval_sac_s0_C4.csv`, `eval_metricas_aleatorio_sac_s0_*.csv` | Línea base aleatoria y primer entrenamiento en C4 (tabla 4 de la memoria) |
| `monitor_sac_s3.monitor.csv` | Entrenamiento de sac_s3 (descartado; anexo C de la memoria) |
| `carril_c1_*.csv`, `carril_s1_*.csv` | Detector de carril frente a la verdad del terreno |
