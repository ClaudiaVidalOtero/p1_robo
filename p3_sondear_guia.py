"""P3 - Sondeo de la detección del guía (topic detected_object) en RoboboSim.

Primer paso de la P3: antes de diseñar la observación hay que saber QUÉ publica
el puente en `detected_object`, con qué tipo de mensaje, a qué ritmo y qué
valores toma. No se supone nada: el tipo se descubre en tiempo de ejecución y
el mensaje se vuelca entero (todos sus campos) a CSV.

Modos:
    python3 p3_sondear_guia.py --descubrir
        Lista los topics y servicios del namespace con su tipo y marca los que
        parecen de detección de objetos. Sirve para saber el nombre exacto del
        topic, su tipo y si hay un servicio para activar el detector.

    python3 p3_sondear_guia.py --escuchar 30 [--topic NOMBRE] [--etiqueta txt]
        Se suscribe durante N s de tiempo real y guarda cada mensaje en
        p3_logs/sondeo_guia_<etiqueta>_<fecha>.csv (instante de recepción +
        todos los campos aplanados). Al final imprime frecuencia, huecos entre
        mensajes y rango de cada campo numérico.

Lo que se sabe del puente (robobo_ros2/smartphone/vision/object_recognition_node.py):
    - Módulo 'object_recognition' (u 'object'); topic smartphone/detected_object,
      tipo robobo_ros2_interfaces/msg/DetectedObject: x, y, width, height (int),
      confidence (float), label (str), timestamp (int, del móvil/simulador).
    - Un temporizador de 0,2 s (5 Hz) llama a readDetectedObject() y SOLO
      publica si hay etiqueta: sin detección no llega mensaje (no hay "vacío").
    - readDetectedObject() devuelve la última detección guardada, que puede
      repetirse aunque el guía ya no se vea: lo que dice si es nueva es el campo
      timestamp. Este script cuenta cuántos mensajes repiten timestamp.

Requisitos: puente lanzado con modules:="['object_recognition', ...]". Con el entorno de ROS del
puente cargado:  source /opt/ros/robobo/setup.bash
"""

import argparse
import csv
import os
import statistics
import time
from datetime import datetime

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rosidl_runtime_py.convert import message_to_ordereddict
from rosidl_runtime_py.utilities import get_message

NS = '/robobo/robot_0'
TOPIC_POR_DEFECTO = NS + '/smartphone/detected_object'
PALABRAS_DETECCION = ('detect', 'object', 'qr', 'tag', 'lost')
RUTA_LOGS = 'p3_logs'


def aplanar(d, prefijo=''):
    """Dict anidado (y listas) -> dict plano {'a.b.0.c': valor}."""
    plano = {}
    if isinstance(d, dict):
        for k, v in d.items():
            plano.update(aplanar(v, f'{prefijo}{k}.'))
    elif isinstance(d, (list, tuple)):
        if not d:
            plano[prefijo.rstrip('.') + '[]'] = 0      # lista vacía: se registra igualmente
        for i, v in enumerate(d):
            plano.update(aplanar(v, f'{prefijo}{i}.'))
    else:
        plano[prefijo.rstrip('.')] = d
    return plano


def descubrir(nodo, espera=3.0):
    """Imprime topics y servicios del namespace (el descubrimiento DDS tarda)."""
    t0 = time.time()
    while time.time() - t0 < espera:
        rclpy.spin_once(nodo, timeout_sec=0.1)

    def marca(nombre):
        return '  <==' if any(p in nombre.lower() for p in PALABRAS_DETECCION) else ''

    print(f'\nTOPICS en {NS}:')
    for nombre, tipos in sorted(nodo.get_topic_names_and_types()):
        if nombre.startswith(NS):
            print(f'  {nombre:60s} {", ".join(tipos)}{marca(nombre)}')
    print(f'\nSERVICIOS en {NS}:')
    for nombre, tipos in sorted(nodo.get_service_names_and_types()):
        if nombre.startswith(NS) and 'parameter' not in nombre:
            print(f'  {nombre:60s} {", ".join(tipos)}{marca(nombre)}')
    print('\nSi no aparece detected_object: relanzar el puente con el módulo de '
          'detección de objetos en modules:=[...].')


def tipo_de_topic(nodo, topic, espera=5.0):
    """Tipo del topic tal como lo anuncia el puente (no se supone el mensaje)."""
    t0 = time.time()
    while time.time() - t0 < espera:
        for nombre, tipos in nodo.get_topic_names_and_types():
            if nombre == topic and tipos:
                return tipos[0]
        rclpy.spin_once(nodo, timeout_sec=0.2)
    raise RuntimeError(f'{topic} no está anunciado. Ejecuta --descubrir.')


def escuchar(nodo, topic, duracion, etiqueta):
    tipo = tipo_de_topic(nodo, topic)
    clase = get_message(tipo)
    print(f'Topic {topic}  tipo {tipo}')

    filas = []

    def cb(msg):
        fila = {'t_recepcion_s': time.time()}
        fila.update(aplanar(message_to_ordereddict(msg)))
        filas.append(fila)

    # QoS de sensor (best effort): es compatible tanto con un publicador fiable
    # como con uno best effort, así que recibe mensajes sea cual sea el del puente.
    nodo.create_subscription(clase, topic, cb, qos_profile_sensor_data)

    t0 = time.time()
    while time.time() - t0 < duracion:
        rclpy.spin_once(nodo, timeout_sec=0.05)

    if not filas:
        print('No ha llegado ningún mensaje. Puede que el detector esté apagado o '
              'que el topic solo publique cuando detecta algo: poner el guía '
              'delante del seguidor y repetir.')
        return

    os.makedirs(RUTA_LOGS, exist_ok=True)
    fecha = datetime.now().strftime('%Y%m%d_%H%M%S')
    ruta = os.path.join(RUTA_LOGS, f'sondeo_guia_{etiqueta}_{fecha}.csv')
    columnas = sorted({k for f in filas for k in f}, key=lambda k: (k != 't_recepcion_s', k))
    with open(ruta, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=columnas)
        w.writeheader()
        w.writerows(filas)

    t = [f['t_recepcion_s'] for f in filas]
    huecos = [b - a for a, b in zip(t, t[1:])]
    print(f'\n{len(filas)} mensajes en {duracion:.0f} s -> {len(filas) / duracion:.2f} Hz')
    if huecos:
        print(f'Intervalo entre mensajes (s): mediana {statistics.median(huecos):.3f}  '
              f'min {min(huecos):.3f}  max {max(huecos):.3f}')
    if all('timestamp' in f for f in filas):
        # timestamp del detector en ms (otro reloj: solo valen las diferencias)
        ts = [f['timestamp'] for f in filas]
        repetidos = sum(1 for a, b in zip(ts, ts[1:]) if a == b)
        print(f'timestamp: {len(set(ts))} distintos de {len(ts)} mensajes '
              f'({len(set(ts)) / duracion:.2f} detecciones nuevas/s); '
              f'{repetidos} mensajes repiten la detección anterior')
    print('\nCampos (numéricos: min / mediana / max; otros: valores distintos):')
    for c in columnas[1:]:
        vals = [f[c] for f in filas if c in f]
        nums = [v for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool)]
        if nums and len(nums) == len(vals):
            print(f'  {c:35s} {min(nums):10.3f} {statistics.median(nums):10.3f} {max(nums):10.3f}')
        else:
            distintos = sorted({str(v) for v in vals})[:8]
            print(f'  {c:35s} {distintos}')
    print(f'\nRegistro: {ruta}')


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--descubrir', action='store_true')
    ap.add_argument('--escuchar', type=float, metavar='S')
    ap.add_argument('--topic', default=TOPIC_POR_DEFECTO)
    ap.add_argument('--etiqueta', default='sim')
    args = ap.parse_args()

    rclpy.init()
    nodo = Node('p3_sondear_guia')
    try:
        if args.descubrir or not args.escuchar:
            descubrir(nodo)
        if args.escuchar:
            escuchar(nodo, args.topic, args.escuchar, args.etiqueta)
    finally:
        nodo.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
