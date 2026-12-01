# RIA P1 — Seguimiento de un vehículo en la ciudad (RoboboSim)

Un Robobo seguidor aprende por refuerzo (acciones continuas, Stable-Baselines3)
a circular detrás del guía (pelota verde) usando solo los blobs de su cámara,
leídos por ROS 2.

## Estructura

Todo lo de la P1 está en esta carpeta y se ejecuta **desde `P1/`**. Los
módulos `p1_robobo_env.py`, `p1_evaluar.py` y `p1_graficas_eval.py` son copia
de los que usa la P2 (`../P2/`), para que la carpeta funcione sola.

```
P1/
  p1_robobo_env.py   Entorno Gymnasium (observación, acción, recompensa, reinicio)
  p1_evaluar.py      Evaluador del anexo B (verdad del terreno solo aquí; escribe los CSV)
  p1_graficas_eval.py Métricas, tablas y figuras del anexo B desde los CSV de evaluación
  p1_calibrar.py     Caracterización del sensor (apartado 5.1)
  p1_entrenar.py     Entrenamiento SB3, línea base aleatoria y curvas de aprendizaje
  config/            p1_config.json y calibracion.json con los que se entregó la P1
  modelos/           Políticas entrenadas: p1_modelo_<algoritmo>_s<semilla>.zip
  docs/              CAMBIOS.txt (registro de cambios de P1 y P2), memoria.txt, enunciado
  p1_logs/           CSV de Monitor, registros por paso y de evaluación
  p1_graficas/       Figuras y tablas de la P1
```

Las rutas son relativas al directorio de trabajo (`P1/`).

## Requisitos

- RoboboSim con el escenario de la ciudad y el guía circulando.
- ROS 2 con `robobo_ros2`, `stable-baselines3`, `gymnasium`, `matplotlib`, `robobosim`.
- Nodo puente del seguidor, solo con el módulo necesario:

```bash
ros2 run robobo_ros2 robobo_container --ros-args \
    -p ip:=host.docker.internal -p modules:="['blob']"
```

## Reproducción

```bash
cd P1

# 1. Calibración del sensor y volcado a config/p1_config.json
python3 p1_calibrar.py --distancia 0.375
python3 p1_entrenar.py --importar-calibracion

# 2. Comprobar el entorno y la configuración activa
python3 p1_entrenar.py --comprobar
python3 p1_entrenar.py --normalizacion

# 3. Línea base aleatoria
python3 p1_entrenar.py --aleatorio --episodios 8

# 4. Entrenamiento (3 semillas) -> modelos/p1_modelo_sac_s{0,1,2}.zip
python3 p1_entrenar.py --entrenar --algoritmo sac --pasos 20000 --semilla 0

# 5. Curvas de aprendizaje (media + banda de las semillas)
python3 p1_entrenar.py --graficas --grupos sac_s --ventana 10

# 6. Evaluación anexo B -> p1_logs/eval_<etiqueta>_<C>.csv
python3 p1_evaluar.py --algoritmo sac --semilla 0
python3 p1_evaluar.py --algoritmo aleatorio

# 7. Métricas, tablas y figuras del anexo B a partir de los CSV de evaluación
python3 p1_graficas_eval.py                    # todo p1_logs salvo 'aleatorio'
python3 p1_graficas_eval.py --etiquetas sac_s0 # sólo una política
python3 p1_graficas_eval.py --final C1=sac_s1 C2=sac_s2 C3=sac_s1
python3 p1_graficas_eval.py --solo-tablas      # sin matplotlib
```

Con la versión actual del contenedor la x del blob sale reflejada (CAMBIOS
35): para volver a ejecutar hoy las políticas de la P1 hay que usar
`--config ../P2/config/p1_config.json` (POSX_SIGNO = -1), que es lo que hace
`p2_evaluar.py --sb3` en la comparación con la P2.
