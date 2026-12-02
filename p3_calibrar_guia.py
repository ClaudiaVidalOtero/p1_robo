"""P3 - Calibración de la detección del guía (detected_object) en RoboboSim.

Barrido: cuando el guía va recto, coloca el SEGUIDOR quieto detrás de él (mismo
rumbo, a d_inicio y con un desplazamiento lateral conocido) y deja que el guía
se aleje. A 5 Hz registra la distancia y el lateral REALES (pose de los dos
robots en ese instante) y la detección nueva de smartphone/detected_object, si
la hay. Así sale, de una pasada, cómo varían x, y, width, height y confidence
con la distancia y hasta dónde detecta (enunciado 2.2 y 3.3).

Por qué barrido y no posiciones fijas: el guía de Follow City no se queda
parado (65-225 mm/s, pausas de 1-2 s), así que no se puede colocar el
seguidor a una distancia y esperar (docs/CAMBIOS.txt 9 y 10).

La pose de los robots se lee y fija con conexión directa a RoboboSim. Es
información privilegiada: SOLO se usa aquí, para calibrar en simulación; nunca
entra en la observación de la política.

Convenios (los de P1/P2): mundo "Follow City"; seguidor = robot 0; guía =
objeto PATHFOLLOWROBOBO; pelota = CYLINDERMIDBALL (va pegada al guía y no se
puede quitar). Plano (x, z) en mm; rumbo = rotation.y en grados; avance =
(sin ry, cos ry). Distancia entre centros (como el anexo B). Lateral > 0 =
(cos ry, -sin ry), la derecha del guía en Unity (se comprueba con x).
giro_guia_grados = rumbo del guía menos rumbo del seguidor: distinto de 0 en
curvas; esas filas no valen para la relación tamaño-distancia en recta.

USO (RoboboSim en Follow City; puente con
modules:="['object_recognition','camera','sim']"):
    python3 p3_calibrar_guia.py --etiqueta con_pelota
    python3 p3_calibrar_guia.py --laterales 0 --d-max 1.5

Salida: p3_logs/calib_guia_<etiqueta>_<fecha>.csv (una fila por tick de 0,2 s)
y p3_logs/calib_guia_<etiqueta>_<fecha>/ con una foto cada 0,25 m.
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
        return pose(self._esperar(lambda: self.sim.getRobotLocation(ID_SEGUIDOR)))

    def guia(self):
        return pose(self._esperar(lambda: self.sim.getObjectLocation(OBJ_GUIA)))

    def colocar_seguidor(self, x, y, z, rumbo):
        self.sim.setRobotLocation(ID_SEGUIDOR, position={'x': x, 'y': y, 'z': z},
                                  rotation={'x': 0.0, 'y': rumbo, 'z': 0.0})

    def cerrar(self):
        with contextlib.suppress(Exception):
            self.sim.disconnect()


def pose(d):
    return d['position']['x'], d['position']['y'], d['position']['z'], d['rotation']['y']


def dif_ang(a, b):
    return (a - b + 180) % 360 - 180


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
        self.det = []            # mensajes DetectedObject recibidos, en orden
        self.img = None
        self.create_subscription(DetectedObject, NS + '/smartphone/detected_object',
                                 self.det.append, 10)
        self.create_subscription(Image, NS + '/smartphone/camera/image_raw',
                                 lambda m: setattr(self, 'img', m), 1)
        self.pub = self.create_publisher(Twist, NS + '/base/cmd_vel', 10)

    def girar(self, segundos):
        t0 = time.time()
        while time.time() - t0 < segundos:
            rclpy.spin_once(self, timeout_sec=0.02)

    def parar(self):
        for _ in range(3):
            self.pub.publish(Twist())
            self.girar(0.05)

    def mover_tilt(self, angulo, velocidad=30.0):
        from robobo_ros2_interfaces.srv import MoveTilt
        cli = self.create_client(MoveTilt, NS + '/base/move_tilt')
        if not cli.wait_for_service(timeout_sec=5.0):
            raise RuntimeError('No está el servicio base/move_tilt')
        req = MoveTilt.Request()
        req.angle, req.speed = float(angulo), float(velocidad)
        rclpy.spin_until_future_complete(self, cli.call_async(req), timeout_sec=5.0)
        self.girar(2.0)          # que el servo llegue

    def foto(self, ruta, det):
        if self.img is None:
            return
        m = self.img
        img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3).copy()
        if det is not None:
            # (x, y) dibujado como centro de una caja width x height: hipótesis a comprobar
            cv2.rectangle(img, (det.x - det.width // 2, det.y - det.height // 2),
                          (det.x + det.width // 2, det.y + det.height // 2), (0, 0, 255), 2)
            cv2.drawMarker(img, (det.x, det.y), (0, 0, 255), cv2.MARKER_CROSS, 16, 2)
        cv2.imwrite(ruta, img)


# ---------------------------------------------------------------------
# Barrido
# ---------------------------------------------------------------------

def esperar_recta(sim, ventana=1.0, tol_grados=1.0, espera=120.0):
    """Pose del guía cuando su rumbo cambia menos de tol_grados en `ventana` s."""
    t0 = time.time()
    while time.time() - t0 < espera:
        a = sim.guia()
        time.sleep(ventana)
        b = sim.guia()
        if abs(dif_ang(b[3], a[3])) < tol_grados:
            return b
    return None


def barrido(sim, ros, args, lat, y_seg, carpeta):
    """Seguidor quieto detrás del guía (lateral `lat`) mientras el guía se aleja."""
    guia = esperar_recta(sim)
    if guia is None:
        print(f'lat={lat:+.2f} | el guía no va recto en 120 s: barrido omitido')
        return []
    r = math.radians(guia[3])
    x = guia[0] - args.d_inicio * 1000 * math.sin(r) + lat * 1000 * math.cos(r)
    z = guia[2] - args.d_inicio * 1000 * math.cos(r) - lat * 1000 * math.sin(r)
    sim.colocar_seguidor(x, y_seg, z, guia[3])
    ros.parar()
    ros.girar(0.3)
    seg = sim.seguidor()
    # solo cuentan detecciones con timestamp posterior a colocar el seguidor
    ts_ultimo = max((m.timestamp for m in ros.det), default=0)
    n_vistos = len(ros.det)
    filas, tramos_con_foto = [], set()
    enganchado = False       # True desde la primera detección nueva tras colocar
    t0 = time.time()
    while time.time() - t0 < args.duracion:
        ros.girar(0.2)
        g = sim.guia()
        d_real, lat_real = relativa(g, seg)
        nuevas = [m for m in ros.det[n_vistos:] if m.timestamp > ts_ultimo]
        n_vistos = len(ros.det)
        m = nuevas[-1] if nuevas else None
        if m is not None:
            ts_ultimo = m.timestamp
            enganchado = True
        filas.append({
            'tilt': args.tilt, 'enganchado': int(enganchado),
            'lat_pedido_m': lat, 't_s': round(time.time() - t0, 3),
            'd_real_m': round(d_real, 4), 'lat_real_m': round(lat_real, 4),
            'giro_guia_grados': round(dif_ang(g[3], seg[3]), 1),
            'detectado': int(m is not None),
            'timestamp': m.timestamp if m else '', 'label': m.label if m else '',
            'confidence': m.confidence if m else '', 'x': m.x if m else '',
            'y': m.y if m else '', 'width': m.width if m else '',
            'height': m.height if m else ''})
        tramo = round(d_real / 0.25)          # una foto cada 0,25 m
        if tramo not in tramos_con_foto:
            tramos_con_foto.add(tramo)
            ros.foto(os.path.join(carpeta, f'l{lat:+.2f}_d{d_real:.2f}.png'), m)
        if d_real > args.d_max:
            break
    con_det = [f['d_real_m'] for f in filas if f['detectado']]
    print(f'lat={lat:+.2f} | {len(filas)} ticks, {len(con_det)} con detección nueva; '
          f'd de {filas[0]["d_real_m"]:.2f} a {filas[-1]["d_real_m"]:.2f} m; '
          f'última detección a {max(con_det, default=float("nan")):.2f} m; '
          f'giro del guía al final {filas[-1]["giro_guia_grados"]:+.1f} grados')
    return filas


def resumen(filas, paso=0.10):
    """Tabla por tramos de distancia (solo filas en recta): % detectado y medianas."""
    # en recta y tras la primera detección (antes, el detector aún no ha
    # "enganchado" tras recolocar el seguidor: CAMBIOS 10)
    rectas = [f for f in filas if abs(f['giro_guia_grados']) < 5.0 and f['enganchado']]
    print(f'\nResumen en recta y tras la 1ª detección: {len(rectas)} de {len(filas)} ticks')
    print('  d(m)   lat   ticks  %det     x      y      w      h   conf')
    claves = sorted({(round(f['d_real_m'] / paso) * paso, f['lat_pedido_m']) for f in rectas},
                    key=lambda k: (k[1], k[0]))
    for d, lat in claves:
        grupo = [f for f in rectas if round(f['d_real_m'] / paso) * paso == d
                 and f['lat_pedido_m'] == lat]
        det = [f for f in grupo if f['detectado']]

        def med(k):
            return statistics.median(f[k] for f in det) if det else float('nan')
        print(f'  {d:4.2f}  {lat:+.2f}  {len(grupo):5d}  {100 * len(det) / len(grupo):4.0f}  '
              f'{med("x"):5.0f}  {med("y"):5.0f}  {med("width"):5.0f}  {med("height"):5.0f}  '
              f'{med("confidence"):.3f}')


# ---------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ip', default='host.docker.internal')
    ap.add_argument('--etiqueta', default='sim')
    ap.add_argument('--laterales', type=float, nargs='+',
                    default=[0.0, -0.05, 0.05, -0.10, 0.10], help='m')
    ap.add_argument('--d-inicio', type=float, default=0.20,
                    help='m entre centros al colocar el seguidor')
    ap.add_argument('--d-max', type=float, default=2.0,
                    help='m: el barrido acaba al superar esta distancia')
    ap.add_argument('--duracion', type=float, default=30.0, help='s máximos por barrido')
    ap.add_argument('--tilt', type=float, default=105.0,
                    help='grados del tilt durante la calibración (va al perfil)')
    args = ap.parse_args()

    sim = Simulador(args.ip)
    rclpy.init()
    ros = Ros()
    fecha = datetime.now().strftime('%Y%m%d_%H%M%S')
    base = os.path.join(RUTA_LOGS, f'calib_guia_{args.etiqueta}_{fecha}')
    os.makedirs(base, exist_ok=True)
    try:
        ros.parar()
        ros.mover_tilt(args.tilt)
        y_seg = sim.seguidor()[1]
        filas = []
        for lat in args.laterales:
            filas += barrido(sim, ros, args, lat, y_seg, base)
        if filas:
            resumen(filas)
        ruta = base + '.csv'
        with open(ruta, 'w', newline='') as fh:
            if filas:
                w = csv.DictWriter(fh, fieldnames=list(filas[0]))
                w.writeheader()
                w.writerows(filas)
        print(f'\nRegistro: {ruta}\nFotos: {base}/')
    finally:
        ros.parar()
        ros.destroy_node()
        rclpy.shutdown()
        sim.cerrar()


if __name__ == '__main__':
    main()
