"""P3 - Latencia de detected_object en RoboboSim (prueba de escalón).

Con el guía delante y yendo recto, el seguidor se coloca detrás (centrado) y,
tras estabilizarse la detección, se GIRA de golpe ±ESCALON grados en el sitio
(setRobotLocation, solo rotación). La x de la detección debe saltar; el tiempo
entre el giro y el primer mensaje con x desplazada más de UMBRAL px es la
latencia de la percepción del guía (cámara del simulador + detector + puente
+ ROS). Se mide también la de la cámara (image_raw) para separar ambas.

Por qué importa: si la detección llega con retraso, la observación de step()
describe el pasado aunque tenga timestamp nuevo; el periodo de control y la
memoria de la política deben tenerlo en cuenta (enunciado, apartado 5).

La pose se lee y fija con conexión directa a RoboboSim (solo en esta prueba).

USO (Follow City; puente con modules:="['object_recognition','camera','sim']"):
    python3 p3_latencia_guia.py --repeticiones 6
Salida: p3_logs/latencia_guia_<fecha>.csv (cada detección con su tiempo
respecto al giro) y resumen por pantalla.
"""

import argparse
import csv
import math
import os
import statistics
import time
from datetime import datetime

import rclpy

from p3_calibrar_guia import RUTA_LOGS, Ros, Simulador, esperar_recta


class RosConHora(Ros):
    """Como Ros, pero guarda la hora de recepción de cada detección e imagen."""

    def __init__(self):
        super().__init__()
        self.det_t = []          # (t_recepcion, msg)
        self.img_t = []          # t_recepcion de cada imagen
        from robobo_ros2_interfaces.msg import DetectedObject
        from sensor_msgs.msg import Image
        ns = '/robobo/robot_0/smartphone'
        self.create_subscription(DetectedObject, ns + '/detected_object',
                                 lambda m: self.det_t.append((time.time(), m)), 10)
        self.create_subscription(Image, ns + '/camera/image_raw',
                                 lambda m: self.img_t.append(time.time()), 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ip', default='host.docker.internal')
    ap.add_argument('--repeticiones', type=int, default=6)
    ap.add_argument('--distancia', type=float, default=0.40, help='m detrás del guía')
    ap.add_argument('--escalon', type=float, default=15.0, help='grados de giro')
    ap.add_argument('--antes', type=float, default=3.0, help='s de espera antes del giro')
    ap.add_argument('--despues', type=float, default=4.0, help='s registrando tras el giro')
    ap.add_argument('--umbral-px', type=float, default=25.0,
                    help='px de cambio de x para dar por vista la respuesta')
    args = ap.parse_args()

    sim = Simulador(args.ip)
    rclpy.init()
    ros = RosConHora()
    filas, latencias = [], []
    try:
        ros.parar()
        y_seg = sim.seguidor()[1]
        for rep in range(args.repeticiones):
            signo = 1 if rep % 2 == 0 else -1
            guia = esperar_recta(sim)
            if guia is None:
                print(f'rep {rep}: el guía no va recto en 120 s; se omite')
                continue
            r = math.radians(guia[3])
            sim.colocar_seguidor(guia[0] - args.distancia * 1000 * math.sin(r), y_seg,
                                 guia[2] - args.distancia * 1000 * math.cos(r), guia[3])
            ros.parar()
            ros.girar(args.antes)
            previas = [m.x for _, m in ros.det_t[-4:]]
            if not previas:
                print(f'rep {rep}: no hay detección antes del giro; se omite')
                continue
            x_antes = statistics.median(previas)
            n0, i0 = len(ros.det_t), len(ros.img_t)
            seg = sim.seguidor()
            t_giro = time.time()
            sim.colocar_seguidor(seg[0], seg[1], seg[2], seg[3] + signo * args.escalon)
            ros.girar(args.despues)

            lat = None
            for t, m in ros.det_t[n0:]:
                filas.append({'rep': rep, 'signo': signo, 'x_antes': x_antes,
                              't_desde_giro_s': round(t - t_giro, 3),
                              'timestamp': m.timestamp, 'x': m.x, 'y': m.y,
                              'width': m.width, 'height': m.height,
                              'confidence': m.confidence})
                if lat is None and abs(m.x - x_antes) > args.umbral_px:
                    lat = t - t_giro
            imgs = [t - t_giro for t in ros.img_t[i0:]]
            periodo_img = (statistics.median(b - a for a, b in zip(imgs, imgs[1:]))
                           if len(imgs) > 2 else float('nan'))
            xs = [m.x for _, m in ros.det_t[n0:]]
            print(f'rep {rep}: giro {signo * args.escalon:+.0f} grados | x antes {x_antes:.0f}'
                  f' -> final {xs[-1] if xs else "sin detección"} | '
                  f'latencia {lat if lat is None else round(lat, 2)} s | '
                  f'{len(xs)} mensajes, {len(imgs)} imágenes (periodo {periodo_img:.3f} s)')
            if lat is not None:
                latencias.append(lat)

        if latencias:
            print(f'\nLatencia del guía: mediana {statistics.median(latencias):.2f} s, '
                  f'min {min(latencias):.2f}, max {max(latencias):.2f} '
                  f'({len(latencias)} repeticiones)')
        os.makedirs(RUTA_LOGS, exist_ok=True)
        ruta = os.path.join(RUTA_LOGS,
                            f'latencia_guia_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv')
        with open(ruta, 'w', newline='') as fh:
            if filas:
                w = csv.DictWriter(fh, fieldnames=list(filas[0]))
                w.writeheader()
                w.writerows(filas)
        print(f'Registro: {ruta}')
    finally:
        ros.parar()
        ros.destroy_node()
        rclpy.shutdown()
        sim.cerrar()


if __name__ == '__main__':
    main()
