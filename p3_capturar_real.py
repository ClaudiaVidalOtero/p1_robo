"""P3 - Captura de datos en el Robobo REAL (laboratorio), sin simulador.

Cuatro modos, todos interactivos (se colocan los robots a mano con cinta métrica
y se teclea la medida). Todo se guarda en p3_datos/real/<sesion>/ para usarlo
luego (afinar el detector propio, calibrar el carril y los motores, y comparar
con la simulación con las mismas medidas: enunciado 3.3).

  guia     Guía colocado a distancia (m) y lateral (cm) conocidos delante del
           seguidor parado. Por cada posición: N imágenes de camera/image_raw y
           todos los mensajes de smartphone/detected_object durante unos
           segundos (CSV). Así se mide qué da el detector real y se obtienen
           imágenes reales del guía SIN pelota para el detector propio.
  carril   Seguidor colocado en posiciones conocidas del carril (desplazamiento
           lateral en cm y ángulo en grados respecto a la dirección del carril).
           Guarda N imágenes por posición (calibración de la detección de carril).
  motores  Rectas y giros cronometrados: manda cmd_vel constante durante T s y
           pide la distancia recorrida (cm) o el ángulo girado (grados) medidos
           a mano. Registra también las velocidades de rueda que publica el
           robot. Sale el escalado real de v y w (reality gap de motores).
  continuo Captura sin parar mientras el GUÍA se mueve con el control remoto del
           profesorado (teleop_robobo.py, otro portátil o móvil): guarda cada
           imagen nueva a --hz y todos los mensajes de detected_object, hasta
           pulsar Enter o agotar --duracion. Cada toma lleva un nombre (p. ej.
           guia_alejandose, curva, sin_guia). Con --w el seguidor gira sobre sí
           mismo a esa velocidad (rad/s pedidos) para sacar al guía por los
           lados de la imagen y conseguir imágenes SIN guía (negativos que le
           faltan al detector propio, CAMBIOS 20).

USO (puente con el robot real, SIN el módulo sim):
    ros2 run robobo_ros2 robobo_container --ros-args -p ip:=<IP_DEL_MOVIL> \\
        -p modules:="['object_recognition','camera']"
    python3 p3_capturar_real.py guia --sesion lab0312
    python3 p3_capturar_real.py carril --sesion lab0312
    python3 p3_capturar_real.py motores --sesion lab0312
    python3 p3_capturar_real.py continuo --sesion lab0312 --toma guia_c4
    python3 p3_capturar_real.py continuo --sesion lab0312 --toma sin_guia --w 0.3 --duracion 20

La iluminación del aula debe ser la misma en todas las capturas (se anota).
"""

import argparse
import csv
import json
import os
import select
import sys
import time
from datetime import datetime

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Int32

from robobo_ros2_interfaces.msg import DetectedObject
from robobo_ros2_interfaces.srv import MoveTilt

NS = '/robobo/robot_0'


class Robot(Node):
    def __init__(self):
        super().__init__('p3_capturar_real')
        self.img = None              # (t_recepcion, Image)
        self.n_img = 0
        self.det = []                # (t_recepcion, DetectedObject)
        self.info = None
        self.rueda = {'left': None, 'right': None}
        self.create_subscription(Image, NS + '/smartphone/camera/image_raw', self._cb_img, 1)
        self.create_subscription(DetectedObject, NS + '/smartphone/detected_object',
                                 lambda m: self.det.append((time.time(), m)), 10)
        self.create_subscription(CameraInfo, NS + '/smartphone/camera/camera_info',
                                 lambda m: setattr(self, 'info', m), 1)
        for lado in ('left', 'right'):
            self.create_subscription(Int32, f'{NS}/base/wheel/{lado}/speed',
                                     lambda m, lado=lado: self.rueda.__setitem__(lado, m.data), 10)
        self.pub = self.create_publisher(Twist, NS + '/base/cmd_vel', 10)

    def _cb_img(self, m):
        self.img = (time.time(), m)
        self.n_img += 1

    def girar(self, segundos):
        t0 = time.time()
        while time.time() - t0 < segundos:
            rclpy.spin_once(self, timeout_sec=0.01)

    def velocidad(self, v, w):
        m = Twist()
        m.linear.x, m.angular.z = float(v), float(w)
        self.pub.publish(m)

    def parar(self):
        for _ in range(5):
            self.velocidad(0.0, 0.0)
            self.girar(0.05)

    def tilt(self, angulo, velocidad=30.0):
        cli = self.create_client(MoveTilt, NS + '/base/move_tilt')
        if not cli.wait_for_service(timeout_sec=5.0):
            print('AVISO: no está base/move_tilt; el tilt no se ha fijado')
            return
        req = MoveTilt.Request()
        req.angle, req.speed = float(angulo), float(velocidad)
        rclpy.spin_until_future_complete(self, cli.call_async(req), timeout_sec=5.0)
        self.girar(2.0)

    def imagen_nueva(self, espera=3.0):
        """Primera imagen recibida DESPUÉS de esta llamada (no una vieja)."""
        n0, t0 = self.n_img, time.time()
        while self.n_img == n0 and time.time() - t0 < espera:
            rclpy.spin_once(self, timeout_sec=0.02)
        if self.n_img == n0:
            raise RuntimeError('No llegan imágenes de camera/image_raw (¿módulo camera?).')
        t, m = self.img
        return t, np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3).copy()


def pedir(texto, tipo=float):
    """Pide un valor; vacío = terminar (None)."""
    while True:
        r = input(texto).strip().replace(',', '.')
        if not r:
            return None
        try:
            return tipo(r)
        except ValueError:
            print('  valor no válido')


def guardar_meta(robot, carpeta, args):
    meta = {'fecha': datetime.now().isoformat(timespec='seconds'), 'tilt_grados': args.tilt,
            'iluminacion': args.iluminacion, 'modo': args.modo}
    if robot.info is not None:
        meta['camera_info'] = {'width': robot.info.width, 'height': robot.info.height,
                               'k': list(robot.info.k)}
    with open(os.path.join(carpeta, f'meta_{args.modo}.json'), 'w') as fh:
        json.dump(meta, fh, indent=2, ensure_ascii=False)


def capturar_posiciones(robot, carpeta, args, campos, nombre_pos):
    """Bucle común de 'guia' y 'carril': pide la posición, guarda imágenes y detecciones."""
    ruta_csv = os.path.join(carpeta, f'{args.modo}.csv')
    nuevo = not os.path.exists(ruta_csv)
    with open(ruta_csv, 'a', newline='') as fh:
        w = csv.writer(fh)
        if nuevo:
            w.writerow([*campos, 't_recepcion_s', 'tipo', 'fichero', 'timestamp', 'label',
                        'confidence', 'x', 'y', 'width', 'height'])
        while True:
            valores = []
            for c in campos:
                v = pedir(f'{c} (vacío = terminar): ')
                if v is None:
                    return
                valores.append(v)
            sub = os.path.join(carpeta, args.modo, nombre_pos(*valores))
            os.makedirs(sub, exist_ok=True)
            input('  Coloca los robots, apártate del encuadre y pulsa Enter...')
            n_det = len(robot.det)
            huellas = set()
            for i in range(args.imagenes):
                t, img = robot.imagen_nueva()
                huellas.add(hash(img.tobytes()))
                f = os.path.join(sub, f'{i:03d}.png')
                cv2.imwrite(f, img)
                w.writerow([*valores, round(t, 3), 'imagen', f, '', '', '', '', '', '', ''])
                robot.girar(args.intervalo)
            if len(huellas) == 1 and args.imagenes > 1:
                print('  ¡AVISO! Las imágenes son TODAS IGUALES: la cámara está congelada. '
                      'Reinicia el puente y repite esta posición.')
            robot.girar(max(0.0, args.escucha - args.imagenes * args.intervalo))
            dets = robot.det[n_det:]
            for t, m in dets:
                w.writerow([*valores, round(t, 3), 'detected_object', '', m.timestamp, m.label,
                            m.confidence, m.x, m.y, m.width, m.height])
            fh.flush()
            ts = {m.timestamp for _, m in dets}
            if dets:
                m = dets[-1][1]
                print(f'  {args.imagenes} imágenes; detected_object: {len(ts)} detecciones '
                      f'distintas, última {m.label} conf {m.confidence:.2f} '
                      f'x {m.x} y {m.y} w {m.width} h {m.height}')
            else:
                print(f'  {args.imagenes} imágenes; detected_object: NINGUNA detección')


def modo_motores(robot, carpeta, args):
    ruta = os.path.join(carpeta, 'motores.csv')
    nuevo = not os.path.exists(ruta)
    with open(ruta, 'a', newline='') as fh:
        w = csv.writer(fh)
        if nuevo:
            w.writerow(['prueba', 'v_cmd', 'w_cmd', 'duracion_s', 'medida', 'unidad_medida',
                        'v_real_ms', 'w_real_rads', 'rueda_izq_media', 'rueda_der_media'])
        while True:
            tipo = input('recta / giro (vacío = terminar): ').strip().lower()
            if not tipo:
                return
            if tipo not in ('recta', 'giro'):
                continue
            mando = pedir('  velocidad a mandar (m/s si recta, rad/s si giro): ')
            dur = pedir('  duración (s): ')
            if mando is None or dur is None:
                continue
            input('  Marca la posición inicial y pulsa Enter para arrancar...')
            v, ww = (mando, 0.0) if tipo == 'recta' else (0.0, mando)
            izq, der = [], []
            t0 = time.time()
            while time.time() - t0 < dur:       # cmd_vel cada 0,1 s (se para a los 0,5 s)
                robot.velocidad(v, ww)
                robot.girar(0.1)
                if robot.rueda['left'] is not None:
                    izq.append(robot.rueda['left'])
                    der.append(robot.rueda['right'])
            robot.parar()
            unidad = 'cm' if tipo == 'recta' else 'grados'
            medida = pedir(f'  medida a mano ({unidad}): ')
            if medida is None:
                continue
            v_real = medida / 100 / dur if tipo == 'recta' else ''
            w_real = np.radians(medida) / dur if tipo == 'giro' else ''
            w.writerow([tipo, v, ww, dur, medida, unidad, v_real, w_real,
                        np.mean(izq) if izq else '', np.mean(der) if der else ''])
            fh.flush()
            esc = (v_real / v) if tipo == 'recta' else (w_real / ww)
            print(f'  escala real/pedida = {esc:.2f}')


def modo_continuo(robot, carpeta, args):
    """Captura continua de imágenes y detected_object hasta Enter o --duracion."""
    toma = args.toma or datetime.now().strftime('toma_%H%M%S')
    sub = os.path.join(carpeta, 'continuo', toma)
    os.makedirs(sub, exist_ok=True)
    ruta_csv = os.path.join(carpeta, 'continuo', f'{toma}.csv')
    print(f'Capturando "{toma}" a {args.hz:.0f} Hz'
          + (f', girando a {args.w:+.2f} rad/s pedidos' if args.w else '')
          + (f', {args.duracion:.0f} s' if args.duracion else '') + '. Enter para terminar.')
    n_img, n_det0, t0 = 0, len(robot.det), time.time()
    t_ult = t0 - 1.0 / args.hz          # solo imágenes recibidas después de empezar
    with open(ruta_csv, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['t_recepcion_s', 't_rel_s', 'tipo', 'fichero', 'w_cmd', 'timestamp', 'label',
                    'confidence', 'x', 'y', 'width', 'height'])
        try:
            while not (args.duracion and time.time() - t0 > args.duracion):
                if select.select([sys.stdin], [], [], 0)[0]:     # Enter: terminar
                    sys.stdin.readline()
                    break
                if args.w:
                    robot.velocidad(0.0, args.w)          # cmd_vel se para a los 0,5 s sin órdenes
                robot.girar(0.02)
                if robot.img is not None and robot.img[0] - t_ult >= 1.0 / args.hz:
                    t_ult, m = robot.img
                    img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)
                    f = os.path.join(sub, f'{n_img:05d}.png')
                    cv2.imwrite(f, img)
                    w.writerow([round(t_ult, 3), round(t_ult - t0, 3), 'imagen', f, args.w,
                                '', '', '', '', '', '', ''])
                    n_img += 1
                    if n_img % 25 == 0:
                        print(f'  {n_img} imágenes, {len(robot.det) - n_det0} mensajes '
                              f'detected_object, {time.time() - t0:.0f} s')
        finally:
            robot.parar()
            dets = robot.det[n_det0:]
            for t, m in dets:
                w.writerow([round(t, 3), round(t - t0, 3), 'detected_object', '', '', m.timestamp,
                            m.label, m.confidence, m.x, m.y, m.width, m.height])
    dur = time.time() - t0
    print(f'{n_img} imágenes en {dur:.0f} s ({n_img / max(dur, 1e-9):.1f}/s); '
          f'{len({m.timestamp for _, m in dets})} detecciones distintas de detected_object.\n'
          f'Datos: {sub}/ y {ruta_csv}')


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('modo', choices=['guia', 'carril', 'motores', 'continuo'])
    ap.add_argument('--sesion', default=datetime.now().strftime('%Y%m%d'))
    ap.add_argument('--tilt', type=float, default=105.0, help='grados (el mismo que en sim)')
    ap.add_argument('--imagenes', type=int, default=10, help='imágenes por posición')
    ap.add_argument('--intervalo', type=float, default=0.3, help='s entre imágenes')
    ap.add_argument('--escucha', type=float, default=5.0,
                    help='s mínimos escuchando detected_object por posición')
    ap.add_argument('--iluminacion', default='', help='nota sobre la luz del aula')
    ap.add_argument('--toma', default=None, help='continuo: nombre de la toma')
    ap.add_argument('--hz', type=float, default=5.0, help='continuo: imágenes por segundo máx.')
    ap.add_argument('--duracion', type=float, default=0.0, help='continuo: s (0 = hasta Enter)')
    ap.add_argument('--w', type=float, default=0.0,
                    help='continuo: giro del seguidor sobre sí mismo (rad/s pedidos; 0 = quieto)')
    args = ap.parse_args()

    carpeta = os.path.join('p3_datos', 'real', args.sesion)
    os.makedirs(carpeta, exist_ok=True)
    rclpy.init()
    robot = Robot()
    try:
        robot.parar()
        if args.modo != 'motores':
            robot.tilt(args.tilt)
            robot.girar(1.0)
        guardar_meta(robot, carpeta, args)
        if args.modo == 'guia':
            capturar_posiciones(robot, carpeta, args, ['distancia_m', 'lateral_cm'],
                                lambda d, l: f'd{d:.2f}_l{l:+.0f}')
        elif args.modo == 'continuo':
            modo_continuo(robot, carpeta, args)
        elif args.modo == 'carril':
            capturar_posiciones(robot, carpeta, args, ['lateral_cm', 'angulo_grados'],
                                lambda l, a: f'l{l:+.0f}_a{a:+.0f}')
        else:
            modo_motores(robot, carpeta, args)
        print(f'Datos en {carpeta}/')
    finally:
        robot.parar()
        robot.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
