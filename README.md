# RIA — Robótica Inteligente Aplicada (Robobo seguidor)

Grado en IA, UDC, 2026/27. Prácticas por parejas sobre un Robobo seguidor que
circula detrás de un Robobo guía por la RoboboCity.

## Estructura

```
RIA_P3_enunciado.pdf   Enunciado de la Práctica 3 (fuente de verdad de lo que se está haciendo)
CLAUDE.md              Resumen del enunciado de la P3 y restricciones
docs/CAMBIOS.txt       Registro de cambios de la P3
P1/                    Práctica 1: SAC/PPO con blobs (entregada). Ver P1/README.md
P2/                    Práctica 2: neuroevolución NEAT, C1-C4 (entregada). Ver P2/README.md
```

Cada práctica anterior es una carpeta autocontenida y sus comandos se lanzan
desde dentro de ella (`cd P1` o `cd P2`). El código de la P3 irá en la raíz.

## Práctica 3 — Seguimiento autónomo con percepción del guía y del carril

Entrega: domingo 13/12/2026, 23:59. Objetivo prioritario: configuración C4
(variable con paradas). Detección del guía sin pelota verde (`detected_object`)
y del carril desde `camera/image_raw`, política aprendida (RL o EA) con acción
continua sobre `cmd_vel`, perfiles `perfil_sim` / `perfil_real` y demostración
obligatoria en la RoboboCity real.

## Conexión con el Robobo (simulador o real)

### 1. Contenedor (PowerShell, en la carpeta `pc-robobo/Windows`)

```powershell
# Solo si Docker Desktop dice "WSL is unresponsive":
wsl --shutdown            # y volver a abrir Docker Desktop hasta "Engine running"

.\start.ps1               # levanta el contenedor pc-robobo y abre un shell dentro
.\terminal.ps1            # cada shell adicional que haga falta
```

Si Windows no deja ejecutar los scripts:
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`.

### 2. Paquetes que no trae la imagen (dentro del contenedor, una vez por contenedor nuevo)

```bash
pip install --user robobosim                # reinicio de la escena del simulador
pip install --user --upgrade matplotlib     # el de Ubuntu no funciona con NumPy 2
```

### 3. Nodo puente (shell 1 del contenedor; dejarlo abierto)

El entorno de ROS 2 ya está cargado por `/root/.bashrc`
(si no: `source /opt/ros/robobo/setup.bash`).

```bash
# Simulador: RoboboSim abierto en Windows, multiplicador de velocidad x1
ros2 run robobo_ros2 robobo_container --ros-args \
    -p ip:=host.docker.internal -p modules:="['object_recognition','camera','sim']"

# Robot real: móvil y PC en la misma red; IP la que muestra la app del Robobo
ros2 run robobo_ros2 robobo_container --ros-args \
    -p ip:=<IP_DEL_MOVIL> -p modules:="['object_recognition','camera']"
```

- `sim` solo existe en el simulador: no se pone con el robot real.
- Nombres de módulo sacados de `robobo_ros2/robobo_container.py`:
  `object_recognition` publica `smartphone/detected_object` y `camera` publica
  `smartphone/camera/image_raw`.
- El error `No module named 'robobosim'` al lanzar el puente significa que falta
  el paso 2 (el puente importa `robobosim` siempre, aunque no se use `sim`).

### 4. Comprobar la conexión (shell 2 del contenedor)

```bash
cd /docker-ros/ws/pr1_git/p1_robo
python3 p3_sondear_guia.py --descubrir                       # topics y servicios del robot
python3 p3_sondear_guia.py --escuchar 30 --etiqueta cerca     # guía delante del seguidor
python3 p3_sondear_guia.py --escuchar 30 --etiqueta sin_guia  # guía fuera de la vista
```

Si `--descubrir` no muestra nada bajo `/robobo/robot_0`, el puente no está
conectado: revisar la IP, que el simulador (o la app del móvil) esté abierto y,
con el robot real, que el PC y el móvil estén en la misma red.

## Información privilegiada del simulador: qué se usa y dónde

RoboboSim tiene una API remota (librería `robobosim`, la misma que usa el
módulo `sim` del puente) que permite **leer la pose real** de los robots y
objetos (`getRobotLocation`, `getObjectLocation('PATHFOLLOWROBOBO')`) y
**teletransportar** el seguidor (`setRobotLocation`). Desde la interfaz de
RoboboSim no se puede hacer; solo por código.

El enunciado permite la información privilegiada **solo en simulación**. Aquí se
usa únicamente para:

- **calibrar** la percepción a distancias conocidas (`p3_calibrar_guia.py`: el
  seguidor se coloca una vez detrás del guía y lo sigue con un controlador que
  conoce las poses; ese controlador no es la política);
- **reiniciar episodios** y **medir métricas** (separación, carril, contactos)
  en entrenamiento y evaluación.

**Nunca** entra en la observación ni en la política: en el robot real no existe.
Allí, el equivalente es colocar el robot a mano con cinta métrica.

## Calibración de la detección del guía (sim)

RoboboSim en Follow City (el guía circulando) y el puente del paso 3 **con cámara**:

```bash
python3 p3_calibrar_guia.py --etiqueta sim                  # 0,50 ... 1,00 m, 8 s cada una
python3 p3_calibrar_guia.py --objetivos 0.25 0.35 0.5 --fase 10
```

## Laboratorio: captura en el robot real con el guía teleoperado

El guía real se mueve con el control remoto del profesorado (`teleop_robobo.py`,
sin modificar; usa robobopy, no ROS, así que no interfiere con el puente del
seguidor). Todo en la misma wifi.

1. **Guía** (otro portátil o el mismo, FUERA del contenedor):
   `pip install robobopy robobopy-videostream opencv-python numpy` y
   `python teleop_robobo.py --ip <IP del GUÍA> --sin-video` (sin vídeo deja la wifi a la
   cámara del seguidor). Abrir `http://localhost:8000` o, desde el móvil,
   `http://<IP del portátil>:8000`; `/joystick` para marcha atrás y giro en el sitio.
2. **Seguidor**: puente con la IP del SEGUIDOR y sin `sim` (paso 3), y en otra shell:

```bash
python3 p3_capturar_real.py continuo --sesion lab0312 --toma guia_c4          # Enter para terminar
python3 p3_capturar_real.py continuo --sesion lab0312 --toma sin_guia --w 0.3 --duracion 20
python3 p3_capturar_real.py guia    --sesion lab0312     # distancias medidas con cinta
python3 p3_capturar_real.py carril  --sesion lab0312
python3 p3_capturar_real.py motores --sesion lab0312
```

Todo queda en `p3_datos/real/<sesion>/`. Anotar la iluminación (`--iluminacion`) y medir
a mano la altura de la cámara del seguidor.

## Reproducción

Pendiente (se añadirá con el código del entorno, el entrenamiento y la evaluación).
