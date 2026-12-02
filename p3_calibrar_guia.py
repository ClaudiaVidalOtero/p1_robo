"""P3 - Calibración de la detección del guía (detected_object) en RoboboSim.

Coloca el SEGUIDOR detrás del guía (parado) a distancias y desplazamientos
laterales conocidos y, en cada posición, registra las detecciones nuevas de
smartphone/detected_object y una foto de la cámara. Sirve para saber qué miden
x, y, width, height y confidence, cómo varían con la distancia y el
desplazamiento, y hasta dónde detecta (enunciado 2.2 y 3.3).

La pose del guía y del seguidor se leen y fijan con conexión directa a
RoboboSim. Esto es información privilegiada: SOLO se usa aquí, para calibrar en
simulación; nunca entra en la observación de la política.

Convenios (los mismos de P1/P2): mundo "Follow City"; seguidor = robot 0;
guía = objeto PATHFOLLOWROBOBO; pelota verde = objeto CYLINDERMIDBALL.
Plano (x, z) en mm; rumbo = rotation.y en grados; avance = (sin ry, cos ry).
Distancia = entre centros de los robots (como el anexo B). Lateral > 0 = el
seguidor se desplaza hacia (cos ry, -sin ry), que en Unity es la derecha del
guía (el signo se comprueba con la x de la detección).

El guía no se puede parar del todo: el script espera a que esté quieto (sus
paradas), coloca el seguidor respecto a la pose de ESE momento y repite la
posición si el guía se mueve durante la medida.

USO (RoboboSim en Follow City; puente con
modules:="['object_recognition','camera','sim']"):
    python3 p3_calibrar_guia.py --etiqueta con_pelota
    python3 p3_calibrar_guia.py --etiqueta sin_pelota --quitar-pelota
    python3 p3_calibrar_guia.py --distancias 0.25 0.35 0.5 --laterales 0 --muestras 10

Salida: p3_logs/calib_guia_<etiqueta>_<fecha>.csv (una fila por detección
nueva, con la posición pedida y la real) y p3_logs/calib_guia_<etiqueta>_<fecha>/
con una foto por posición. Al final, tabla resumen por posición.
"""

import argparse
import contextlib
import csv
import math
import os
import statistics
import time
from datetime import datetime

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from sensor_msgs.msg import Image

from robobo_ros2_interfaces.msg import DetectedObject

NS = '/robobo/robot_0'
ID_SEGUIDOR = 0
OBJ_GUIA = 'PATHFOLLOWROBOBO'
OBJ_PELOTA = 'CYLINDERMIDBALL'
RUTA_LOGS = 'p3_logs'


# ---------------------------------------------------------------------
# RoboboSim (verdad del terreno, solo calibración)
# ---------------------------------------------------------------------

class Simulador:
    def __init__(self, ip):
        from robobosim.RoboboSim import RoboboSim
        self.sim = RoboboSim(ip)
        self.sim.connect()
        time.sleep(0.5)          # que procese la autenticación

    def _esperar(self, leer, espera=5.0):
        t0 = time.time()
        while time.time() - t0 < espera:
            d = leer()
            if d is not None:
                return d
            time.sleep(0.05)
        raise RuntimeError('RoboboSim no devuelve la posición. ¿Está abierto Follow City?')

    def seguidor(self):
        return self._esperar(lambda: self.sim.getRobotLocation(ID_SEGUIDOR))

    def objeto(self, nombre):
        return self._esperar(lambda: self.sim.getObjectLocation(nombre))

    def colocar_seguidor(self, x, y, z, rumbo):
        self.sim.setRobotLocation(ID_SEGUIDOR, position={'x': x, 'y': y, 'z': z},
                                  rotation={'x': 0.0, 'y': rumbo, 'z': 0.0})

    def mover_objeto(self, nombre, x, y, z):
        self.sim.setObjectLocation(nombre, position={'x': x, 'y': y, 'z': z})

    def cerrar(self):
        with contextlib.suppress(Exception):
            self.sim.disconnect()


def pose(d):
    return d['position']['x'], d['position']['y'], d['position']['z'], d['rotation']['y']


def relativa(guia, seg):
    """Distancia (m) y lateral (m) del seguidor respecto al guía, en el marco del guía."""
    gx, _, gz, ry = guia
    sx, _, sz, _ = seg
    dx, dz = sx - gx, sz - gz
    r = math.radians(ry)
    delante = dx * math.sin(r) + dz * math.cos(r)       # < 0: el seguidor va detrás
    lateral = dx * math.cos(r) - dz * math.sin(r)
    return -delante / 1000.0, lateral / 1000.0


# ---------------------------------------------------------------------
# ROS 2: detecciones, imagen y parada
# ---------------------------------------------------------------------

class Ros(Node):
    def __init__(self):
        super().__init__('p3_calibrar_guia')
        self.det = []            # (t_recepcion, msg) de todas las recibidas
        self.img = None
        self.create_subscription(DetectedObject, NS + '/smartphone/detected_object',
                                 lambda m: self.det.append((time.time(), m)), 10)
        self.create_subscription(Image, NS + '/smartphone/camera/image_raw',
                                 lambda m: setattr(self, 'img', m), 1)
        self.pub = self.create_publisher(Twist, NS + '/base/cmd_vel', 10)

    def girar(self, segundos):
        t0 = time.time()
        while time.time() - t0 < segundos:
            rclpy.spin_once(self, timeout_sec=0.05)

    def parar(self):
        for _ in range(3):
            self.pub.publish(Twist())
            self.girar(0.05)

    def detecciones_nuevas(self, n, espera, ts_min):
        """Hasta n detecciones con timestamp nuevo (> ts_min y distinto del anterior)."""
        inicio = len(self.det)
        t0 = time.time()
        nuevas, ultimo = [], ts_min
        while len(nuevas) < n and time.time() - t0 < espera:
            rclpy.spin_once(self, timeout_sec=0.05)
            for t, m in self.det[inicio:]:
                if m.timestamp > ultimo:
                    nuevas.append((t, m))
                    ultimo = m.timestamp
            inicio = len(self.det)
        return nuevas, ultimo

    def foto(self, ruta, dets):
        if self.img is None:
            return
        m = self.img
        img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3).copy()
        for _, d in dets[-1:]:
            # (x, y) dibujado como centro de una caja width x height: hipótesis a comprobar
            cv2.rectangle(img, (d.x - d.width // 2, d.y - d.height // 2),
                          (d.x + d.width // 2, d.y + d.height // 2), (0, 0, 255), 2)
            cv2.drawMarker(img, (d.x, d.y), (0, 0, 255), cv2.MARKER_CROSS, 16, 2)
        cv2.imwrite(ruta, img)


def esperar_guia_quieto(sim, ventana=0.5, tol_mm=5.0, espera=60.0):
    """Pose del guía cuando lleva `ventana` s sin moverse más de tol_mm.

    El guía de Follow City no se queda parado: en modo variable avanza y se
    detiene. Se aprovechan sus paradas para medir.
    """
    t0 = time.time()
    while time.time() - t0 < espera:
        a = pose(sim.objeto(OBJ_GUIA))
        time.sleep(ventana)
        b = pose(sim.objeto(OBJ_GUIA))
        if math.hypot(b[0] - a[0], b[2] - a[2]) < tol_mm:
            return b
    return None


def medir_posicion(sim, ros, args, d, lat, y_seg):
    """Coloca el seguidor a (d, lat) del guía quieto y recoge detecciones.

    Se repite si el guía se ha movido durante la medida. Devuelve
    (detecciones, d_real, lat_real, movimiento_guia_mm, intentos) o None.
    """
    for intento in range(1, args.reintentos + 1):
        guia = esperar_guia_quieto(sim)
        if guia is None:
            return None
        r = math.radians(guia[3])
        x = guia[0] - d * 1000 * math.sin(r) + lat * 1000 * math.cos(r)
        z = guia[2] - d * 1000 * math.cos(r) - lat * 1000 * math.sin(r)
        sim.colocar_seguidor(x, y_seg, z, guia[3])
        ros.parar()
        ros.girar(args.asentar)
        # solo valen detecciones posteriores a colocar y asentar
        ts_min = max((m.timestamp for _, m in ros.det), default=0)
        dets, _ = ros.detecciones_nuevas(args.muestras, args.espera, ts_min)
        guia_fin = pose(sim.objeto(OBJ_GUIA))
        mov = math.hypot(guia_fin[0] - guia[0], guia_fin[2] - guia[2])
        if mov < 10.0:
            d_real, lat_real = relativa(guia_fin, pose(sim.seguidor()))
            return dets, d_real, lat_real, mov, intento
    return None


# ---------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ip', default='host.docker.internal')
    ap.add_argument('--etiqueta', default='sim')
    ap.add_argument('--distancias', type=float, nargs='+',
                    default=[0.20, 0.25, 0.35, 0.50, 0.75, 1.00, 1.50],
                    help='m entre centros')
    ap.add_argument('--laterales', type=float, nargs='+',
                    default=[-0.10, -0.05, 0.0, 0.05, 0.10], help='m')
    ap.add_argument('--muestras', type=int, default=8,
                    help='detecciones nuevas por posición')
    ap.add_argument('--espera', type=float, default=4.0,
                    help='s máximos esperando detecciones en cada posición')
    ap.add_argument('--asentar', type=float, default=1.0,
                    help='s tras colocar el seguidor antes de medir')
    ap.add_argument('--reintentos', type=int, default=5,
                    help='intentos por posición si el guía se mueve durante la medida')
    ap.add_argument('--quitar-pelota', action='store_true',
                    help='saca la pelota verde de la escena antes de medir')
    args = ap.parse_args()

    sim = Simulador(args.ip)
    rclpy.init()
    ros = Ros()
    fecha = datetime.now().strftime('%Y%m%d_%H%M%S')
    base = os.path.join(RUTA_LOGS, f'calib_guia_{args.etiqueta}_{fecha}')
    os.makedirs(base, exist_ok=True)
    try:
        ros.parar()
        y_seg = pose(sim.seguidor())[1]

        if args.quitar_pelota:
            pel = pose(sim.objeto(OBJ_PELOTA))
            sim.mover_objeto(OBJ_PELOTA, pel[0], pel[1] - 5000.0, pel[2])
            time.sleep(3.0)
            pel2 = pose(sim.objeto(OBJ_PELOTA))
            fuera = pel2[1] < pel[1] - 1000
            print(f'Pelota: y={pel[1]:.0f} -> {pel2[1]:.0f} mm a los 3 s: '
                  + ('fuera de la escena' if fuera else 'HA VUELTO (va pegada al guía)'))

        filas = []
        for d in args.distancias:
            for lat in args.laterales:
                fila_pos = medir_posicion(sim, ros, args, d, lat, y_seg)
                if fila_pos is None:
                    print(f'd={d:.2f} lat={lat:+.2f} | el guía no se queda quieto: posición omitida')
                    continue
                dets, d_real, lat_real, mov, intentos = fila_pos
                nombre = f'd{d:.2f}_l{lat:+.2f}'
                ros.foto(os.path.join(base, nombre + '.png'), dets)
                pel_y = pose(sim.objeto(OBJ_PELOTA))[1]
                if not dets:
                    # sin detección también es un dato: marca el alcance del detector
                    filas.append({'d_pedida_m': d, 'lat_pedido_m': lat,
                                  'd_real_m': round(d_real, 4), 'lat_real_m': round(lat_real, 4),
                                  'guia_mov_mm': round(mov, 1), 'intentos': intentos,
                                  'pelota_y_mm': round(pel_y, 1), 't_recepcion_s': time.time(),
                                  'timestamp': '', 'label': '', 'confidence': '',
                                  'x': '', 'y': '', 'width': '', 'height': ''})
                for t, m in dets:
                    filas.append({'d_pedida_m': d, 'lat_pedido_m': lat,
                                  'd_real_m': round(d_real, 4), 'lat_real_m': round(lat_real, 4),
                                  'guia_mov_mm': round(mov, 1), 'intentos': intentos,
                                  'pelota_y_mm': round(pel_y, 1),
                                  't_recepcion_s': t, 'timestamp': m.timestamp,
                                  'label': m.label, 'confidence': m.confidence,
                                  'x': m.x, 'y': m.y, 'width': m.width, 'height': m.height})
                med = (lambda k: statistics.median(getattr(m, k) for _, m in dets)) if dets else None
                fila = (d, lat, d_real, lat_real, len(dets),
                        *(med(k) if med else float('nan')
                          for k in ('x', 'y', 'width', 'height', 'confidence')))
                print('d={:.2f} lat={:+.2f} | real d={:.3f} lat={:+.3f} | n={:2d} '
                      'x={:6.1f} y={:6.1f} w={:6.1f} h={:6.1f} conf={:.3f}'.format(*fila))

        ruta = base + '.csv'
        with open(ruta, 'w', newline='') as fh:
            if filas:
                w = csv.DictWriter(fh, fieldnames=list(filas[0]))
                w.writeheader()
                w.writerows(filas)
        print(f'\nRegistro: {ruta}\nFotos: {base}/')
        print('n = detecciones nuevas en la posición (0 = no detecta).')
    finally:
        ros.parar()
        ros.destroy_node()
        rclpy.shutdown()
        sim.cerrar()


if __name__ == '__main__':
    main()
