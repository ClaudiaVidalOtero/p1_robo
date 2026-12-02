"""P3 - Calibración de la detección del guía (detected_object) en RoboboSim.

Método: SEGUIMIENTO CON VERDAD DEL TERRENO. El seguidor se coloca una sola vez
detrás del guía y, a partir de ahí, lo sigue conduciendo con cmd_vel por el
RASTRO del guía (sus posiciones pasadas; así no corta las curvas) con un
controlador proporcional que usa la pose REAL de los dos robots. El
controlador mantiene la separación en una serie de objetivos (por defecto
0,50 -> 0,35 -> 0,25 -> 0,35 -> 0,50 -> 0,75 -> 1,00 m, medida por el camino),
unos segundos cada uno. En cada tick (0,1 s) se registran la verdad del
terreno y la detección nueva de smartphone/detected_object, si la hay.

Por qué así (docs/CAMBIOS.txt 9-12):
  - El guía de Follow City nunca se para: no se puede medir con los dos quietos.
  - Cuando el guía ENTRA en la imagen, el detector tarda 2-5 s en engancharlo;
    con el seguidor quieto, el guía salía de la banda antes de que hubiera
    detecciones. Siguiéndolo, el guía no sale de la imagen y el detector sigue
    enganchado, como pasará con la política.

Qué sale: relación tamaño de la caja <-> distancia (normalización del tamaño),
relación x <-> ángulo al guía, alcance, tasa de detecciones en la banda
objetivo, latencia (desfase que maximiza la correlación entre x y el ángulo
real) y escala real de cmd_vel en el simulador (prueba inicial de motores).

INFORMACIÓN PRIVILEGIADA: la pose de los robots se lee del módulo sim del
puente (sim/robot_location, sim/objects) y el seguidor se coloca con conexión
directa a RoboboSim. Solo se usa en esta herramienta de
calibración en simulación: el controlador de aquí NO es la política y nada de
esto entra en la observación.

Convenios (los de P1/P2): mundo "Follow City"; seguidor = robot 0; guía =
objeto PATHFOLLOWROBOBO (lleva la pelota verde pegada; no se puede quitar).
Plano (x, z) en mm; rumbo = rotation.y en grados; avance = (sin ry, cos ry).
Distancia = entre centros (como el anexo B). angulo_guia_grados y lateral van
en el sentido de rumbo creciente de RoboboSim. OJO: empíricamente, x de la
detección DISMINUYE cuando angulo_guia_grados crece (CAMBIOS 12, igual que el
POSX_SIGNO = -1 de la P1); no se presupone qué lado es "derecha".

USO (RoboboSim en Follow City; puente con
modules:="['object_recognition','camera','sim']"):
    python3 p3_calibrar_guia.py --etiqueta sim
    python3 p3_calibrar_guia.py --objetivos 0.25 0.35 0.5 --fase 10

Salida: p3_logs/calib_guia_<etiqueta>_<fecha>.csv (una fila por tick),
p3_logs/calib_guia_<etiqueta>_<fecha>/ (una foto por fase) y resumen por
pantalla. Las figuras salen de ese CSV.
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

from robobo_ros2_interfaces.msg import DetectedObject, RobotLocation, SimObjectArray

NS = '/robobo/robot_0'
ID_SEGUIDOR = 0
OBJ_GUIA = 'PATHFOLLOWROBOBO'
RUTA_LOGS = 'p3_logs'


# ---------------------------------------------------------------------
# Geometría
# ---------------------------------------------------------------------

def dif_ang(a, b):
    """a - b en grados, en (-180, 180]."""
    return (a - b + 180) % 360 - 180


def distancia(g, s):
    """Distancia entre centros en m."""
    return math.hypot(g[0] - s[0], g[2] - s[2]) / 1000.0


def lateral(g, s):
    """Desplazamiento lateral del seguidor en el marco del guía (m, sentido de rumbo creciente)."""
    r = math.radians(g[3])
    return ((s[0] - g[0]) * math.cos(r) - (s[2] - g[2]) * math.sin(r)) / 1000.0


def angulo_a(s, px, pz):
    """Ángulo (grados) del punto (px, pz) respecto al eje del seguidor (sentido de rumbo creciente)."""
    return dif_ang(math.degrees(math.atan2(px - s[0], pz - s[2])), s[3])


# ---------------------------------------------------------------------
# RoboboSim (verdad del terreno, solo calibración)
# ---------------------------------------------------------------------

class Simulador:
    """Conexión directa a RoboboSim, SOLO para teletransportar el seguidor.

    Las poses se leen por ROS (sim/robot_location y sim/objects, 10 Hz): la
    caché de robobosim para el robot 0 se congela a veces (CAMBIOS 14).
    """

    def __init__(self, ip):
        from robobosim.RoboboSim import RoboboSim
        self.sim = RoboboSim(ip)
        self.sim.connect()
        time.sleep(0.5)          # que procese la autenticación

    def colocar_seguidor(self, x, y, z, rumbo):
        self.sim.setRobotLocation(ID_SEGUIDOR, position={'x': x, 'y': y, 'z': z},
                                  rotation={'x': 0.0, 'y': rumbo, 'z': 0.0})

    def cerrar(self):
        with contextlib.suppress(Exception):
            self.sim.disconnect()


def esperar_recta(ros, ventana=1.0, tol_grados=1.0, espera=120.0):
    """Pose del guía cuando su rumbo cambia menos de tol_grados en `ventana` s."""
    t0 = time.time()
    while time.time() - t0 < espera:
        a = ros.guia()
        ros.girar(ventana)
        b = ros.guia()
        if abs(dif_ang(b[3], a[3])) < tol_grados:
            return b
    raise RuntimeError('El guía no ha ido recto en 120 s.')


# ---------------------------------------------------------------------
# ROS 2: detecciones, imagen, cmd_vel y tilt
# ---------------------------------------------------------------------

class Ros(Node):
    def __init__(self):
        super().__init__('p3_calibrar_guia')
        self.det = []            # (t_recepcion, DetectedObject), en orden de llegada
        self.img = None
        self.t_img = None        # hora de recepción de self.img
        self.n_img = 0
        self.create_subscription(DetectedObject, NS + '/smartphone/detected_object',
                                 lambda m: self.det.append((time.time(), m)), 10)
        self.create_subscription(Image, NS + '/smartphone/camera/image_raw',
                                 self._cb_img, 1)
        # Pose del seguidor desde el módulo sim del puente: la caché de robobosim
        # para el robot 0 deja de actualizarse a veces mientras se mueve (CAMBIOS 14).
        self.pose_seg = None     # (x, y, z, rumbo)
        self.t_pose = None
        self.create_subscription(RobotLocation, NS + '/sim/robot_location', self._cb_pose, 10)
        self.pose_guia = None
        self.t_guia = None
        self.create_subscription(SimObjectArray, NS + '/sim/objects', self._cb_objetos, 10)
        self.pub = self.create_publisher(Twist, NS + '/base/cmd_vel', 10)

    def _cb_pose(self, m):
        self.pose_seg = (m.position.x, m.position.y, m.position.z, m.rotation.y)
        self.t_pose = time.time()

    def _cb_objetos(self, m):
        for o in m.objects:
            if o.object_id == OBJ_GUIA:
                self.pose_guia = (o.position.x, o.position.y, o.position.z, o.rotation.y)
                self.t_guia = time.time()

    def guia(self, edad_max=0.5):
        """Pose del guía (mm, grados) recibida hace menos de edad_max s."""
        t0 = time.time()
        while self.t_guia is None or time.time() - self.t_guia > edad_max:
            rclpy.spin_once(self, timeout_sec=0.02)
            if time.time() - t0 > 3.0:
                raise RuntimeError('No llega sim/objects con PATHFOLLOWROBOBO: ¿Follow City?')
        return self.pose_guia

    def seguidor(self, edad_max=0.5):
        """Pose del seguidor (mm, grados) recibida hace menos de edad_max s."""
        t0 = time.time()
        while self.t_pose is None or time.time() - self.t_pose > edad_max:
            rclpy.spin_once(self, timeout_sec=0.02)
            if time.time() - t0 > 3.0:
                raise RuntimeError('No llega sim/robot_location: ¿módulo sim en el puente?')
        return self.pose_seg

    def _cb_img(self, m):
        self.img = m
        self.t_img = time.time()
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
        for _ in range(3):
            self.velocidad(0.0, 0.0)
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
        if det is not None:      # (x, y) = centro de la caja (CAMBIOS 11)
            cv2.rectangle(img, (det.x - det.width // 2, det.y - det.height // 2),
                          (det.x + det.width // 2, det.y + det.height // 2), (0, 0, 255), 2)
        cv2.imwrite(ruta, img)


# ---------------------------------------------------------------------
# Prueba de motores: escala real de cmd_vel en el simulador
# ---------------------------------------------------------------------

def probar_motores(ros, v=0.15, w=0.5, t=2.0):
    """Manda (v, 0) y luego (0, w) durante t s y mide lo que se mueve de verdad.

    Devuelve (v_real/v, w_real/w). w_real en rad/s con el convenio de ROS
    (> 0 = giro a la izquierda): el rumbo de Unity crece en sentido horario.
    """
    def aplicar(vv, ww):
        a = ros.seguidor()
        t0 = time.time()
        while time.time() - t0 < t:
            ros.velocidad(vv, ww)
            ros.girar(0.1)
        ros.parar()
        ros.girar(0.5)
        return a, ros.seguidor()

    a, b = aplicar(v, 0.0)
    v_real = distancia(a, b) / t
    a, b = aplicar(0.0, w)
    w_real = -math.radians(dif_ang(b[3], a[3])) / t
    print(f'Motores (sim): v pedida {v:.2f} m/s -> real {v_real:.3f} m/s '
          f'(x{v_real / v:.2f}); w pedida {w:.2f} rad/s -> real {w_real:.3f} rad/s '
          f'(x{w_real / w:.2f})')
    return v_real / v, w_real / w


# ---------------------------------------------------------------------
# Seguimiento con verdad del terreno
# ---------------------------------------------------------------------

class Rastro:
    """Camino recorrido por el guía (migas cada >= 10 mm), para seguirlo sin cortar curvas."""

    def __init__(self, desde, hasta, paso=10.0):
        # al colocar el seguidor, el tramo entre los dos es recto (el guía iba recto)
        n = max(2, int(math.hypot(hasta[0] - desde[0], hasta[1] - desde[1]) / paso))
        self.p = [(desde[0] + (hasta[0] - desde[0]) * i / n,
                   desde[1] + (hasta[1] - desde[1]) * i / n) for i in range(n + 1)]
        self.paso = paso

    def anadir(self, x, z):
        if math.hypot(x - self.p[-1][0], z - self.p[-1][1]) >= self.paso:
            self.p.append((x, z))

    def _mas_cercano(self, x, z):
        return min(range(len(self.p)), key=lambda i: (self.p[i][0] - x) ** 2 + (self.p[i][1] - z) ** 2)

    def longitud(self, i, j):
        return sum(math.hypot(self.p[k + 1][0] - self.p[k][0], self.p[k + 1][1] - self.p[k][1])
                   for k in range(i, j))

    def seguir(self, x, z, adelanto_mm, lat_mm):
        """(distancia por el camino hasta el guía en m, punto a perseguir).

        El punto está adelanto_mm por delante del seguidor sobre el rastro,
        desplazado lat_mm a la derecha de la dirección del rastro. Las migas que
        quedan detrás del seguidor se descartan.
        """
        i = self._mas_cercano(x, z)
        del self.p[:max(0, i - 1)]
        i = min(i, 1)
        s_camino = self.longitud(i, len(self.p) - 1) / 1000.0
        j, acum = i, 0.0
        while j < len(self.p) - 1 and acum < adelanto_mm:
            acum += math.hypot(self.p[j + 1][0] - self.p[j][0], self.p[j + 1][1] - self.p[j][1])
            j += 1
        k0 = max(0, j - 3)
        dx, dz = self.p[j][0] - self.p[k0][0], self.p[j][1] - self.p[k0][1]
        n = math.hypot(dx, dz) or 1.0
        # mismo sentido que lateral(): (dz, -dx) respecto a la dirección (dx, dz)
        return s_camino, (self.p[j][0] + lat_mm * dz / n, self.p[j][1] - lat_mm * dx / n)


def colocar_detras(sim, ros, d):
    """Coloca el seguidor d m detrás del guía (con el guía en recta), mismo rumbo.

    Devuelve ((x, z) del seguidor, pose del guía). Teletransporte por la API de
    RoboboSim: solo en calibración/reinicio en simulación.
    """
    g = esperar_recta(ros)
    r = math.radians(g[3])
    x0, z0 = g[0] - d * 1000 * math.sin(r), g[2] - d * 1000 * math.cos(r)
    sim.colocar_seguidor(x0, ros.seguidor()[1], z0, g[3])
    return (x0, z0), g


class Atascado(Exception):
    """El seguidor no avanza aunque se le manda (atascado en el escenario)."""


def vigilar_atasco(estado, t, s, v_mandada, v_min=0.05, espera=1.5, tol_mm=5.0):
    """Para si se manda avanzar (> v_min m/s reales) y la pose no cambia en `espera` s.

    Cubre las dos causas vistas: seguidor atascado fuera de la calzada y pose
    congelada (el controlador iría a ciegas).
    """
    if v_mandada < v_min or 'pose' not in estado             or math.hypot(s[0] - estado['pose'][0], s[2] - estado['pose'][2]) > tol_mm:
        estado['pose'], estado['t'] = s, t
        return
    if t - estado['t'] > espera:
        raise Atascado()


def seguir(sim, ros, args, escala_v, escala_w, carpeta, al_tick=None):
    """Sigue al guía por su rastro pasando por los objetivos de separación.

    al_tick(fila, g, s): si se pasa, se llama en cada tick con la fila
    registrada y las poses del guía y del seguidor (p. ej. para guardar
    imágenes con su verdad del terreno: p3_capturar_sim.py).
    """
    d0 = args.objetivos[0]
    (x0, z0), g = colocar_detras(sim, ros, d0)
    rastro = Rastro((x0, z0), (g[0], g[2]))

    filas = []
    # pares (separación, lateral) en orden; p3_capturar_sim.py pasa los suyos en args.pares
    fases = getattr(args, 'pares', None) or [
        (d, lat) for d in args.objetivos for lat in args.laterales]
    # fase -1: enganche del detector, sin registrar como calibración
    plan = [(-1, d0, 0.0, args.enganche)] + [
        (i, d, lat, args.fase) for i, (d, lat) in enumerate(fases)]
    t_inicio = time.time()
    historia = []            # (t, pose del guía) para estimar su velocidad
    atasco = {}              # estado de vigilar_atasco
    v_prev = 0.0
    recolocaciones = 0
    for fase, d_obj, lat_obj, dur in plan:
        t_fase = time.time()
        foto_hecha = False
        while time.time() - t_fase < dur:
            t_tick = time.time()
            n_det = len(ros.det)
            ros.girar(args.tick)
            g, s = ros.guia(), ros.seguidor()
            d_real = distancia(g, s)
            try:
                vigilar_atasco(atasco, t_tick, s, v_prev)
                if d_real > 2.5:                   # perdido: fuera de la calzada o del mundo
                    raise Atascado()
            except Atascado:
                # se recoloca detrás del guía y se sigue (queda en la columna recolocaciones)
                recolocaciones += 1
                print(f'  atascado o perdido en ({s[0]:.0f}, {s[2]:.0f}) mm, d = {d_real:.2f} m: '
                      f'recolocando ({recolocaciones})')
                ros.parar()
                (x0, z0), g = colocar_detras(sim, ros, d_obj)
                rastro = Rastro((x0, z0), (g[0], g[2]))
                historia, atasco, v_prev = [], {}, 0.0
                ros.girar(args.enganche)       # el detector vuelve a engancharse
                continue
            rastro.anadir(g[0], g[2])
            d_camino, (px, pz) = rastro.seguir(s[0], s[2], args.adelanto * 1000,
                                               lat_obj * 1000)
            ang = angulo_a(s, px, pz)
            # velocidad del guía en los últimos ~0,5 s + corrección de la separación
            historia.append((t_tick, g))
            while historia[0][0] < t_tick - 0.5 and len(historia) > 2:
                historia.pop(0)
            (t_a, ga), (t_b, gb) = historia[0], historia[-1]
            v_guia = distancia(ga, gb) / (t_b - t_a) if t_b > t_a else 0.0
            v = max(0.0, min(args.v_max, v_guia + args.kd * (d_camino - d_obj)))
            if d_real < 0.20:                       # nunca tocar al guía
                v = 0.0
            w = max(-args.w_max, min(args.w_max, -args.kw * math.radians(ang)))
            ros.velocidad(v / escala_v, w / escala_w)
            v_prev = v

            nuevas = ros.det[n_det:]
            m = nuevas[-1][1] if nuevas else None
            t_ult = ros.det[-1][0] if ros.det else float('nan')
            filas.append({
                'fase': fase, 'd_obj_m': d_obj, 'lat_obj_m': lat_obj,
                't_s': round(t_tick - t_inicio, 3),
                'd_real_m': round(d_real, 4), 'd_camino_m': round(d_camino, 4),
                'lat_real_m': round(lateral(g, s), 4),
                'angulo_guia_grados': round(angulo_a(s, g[0], g[2]), 2),
                'giro_guia_grados': round(dif_ang(g[3], s[3]), 2),
                'v_guia_ms': round(v_guia, 4), 'recolocaciones': recolocaciones,
                'v_cmd': round(v / escala_v, 4), 'w_cmd': round(w / escala_w, 4),
                'n_det_tick': len(nuevas), 'edad_det_s': round(time.time() - t_ult, 3),
                'timestamp': m.timestamp if m else '', 'label': m.label if m else '',
                'confidence': m.confidence if m else '', 'x': m.x if m else '',
                'y': m.y if m else '', 'width': m.width if m else '',
                'height': m.height if m else '', 'tilt': args.tilt})
            if al_tick is not None:
                al_tick(filas[-1], g, s)
            if m is not None and not foto_hecha and fase >= 0 \
                    and time.time() - t_fase > dur / 2:
                ros.foto(os.path.join(carpeta, f'f{fase:02d}_d{d_obj:.2f}_l{lat_obj:+.2f}.png'), m)
                foto_hecha = True
        if fase == -1:
            n = sum(f['n_det_tick'] for f in filas)
            print(f'Enganche: {n} detecciones en {args.enganche:.0f} s')
        elif not getattr(args, 'silencioso', False):
            resumen_fase(filas, fase, d_obj, lat_obj, args)
    ros.parar()
    return filas


def resumen_fase(filas, fase, d_obj, lat_obj, args):
    """Una línea por fase, con los ticks ya asentados (|d_camino - d_obj| < tolerancia)."""
    f = [r for r in filas if r['fase'] == fase
         and abs(r['d_camino_m'] - d_obj) < args.tolerancia]
    det = [r for r in f if r['label']]
    if not f:
        print(f'fase {fase:2d} d={d_obj:.2f} lat={lat_obj:+.2f} | no se alcanza la separación')
        return

    def med(k):
        return statistics.median(r[k] for r in det) if det else float('nan')
    print(f'fase {fase:2d} d={d_obj:.2f} lat={lat_obj:+.2f} | {len(f):3d} ticks, '
          f'{len(det) / (len(f) * args.tick):4.1f} det/s | d real {med("d_real_m"):.3f} '
          f'ang {med("angulo_guia_grados"):+5.1f} | x {med("x"):5.0f} y {med("y"):5.0f} '
          f'w {med("width"):5.0f} h {med("height"):5.0f} conf {med("confidence"):.3f}')


def analisis(filas, args):
    """Ajustes globales: tamaño-distancia, x-ángulo, latencia y alcance."""
    det = [r for r in filas if r['label'] and r['fase'] >= 0]
    if len(det) < 10:
        print('Pocas detecciones para el análisis global.')
        return
    d = np.array([r['d_real_m'] for r in det])
    w = np.array([r['width'] for r in det], float)
    h = np.array([r['height'] for r in det], float)
    x = np.array([r['x'] for r in det], float)
    ang = np.array([r['angulo_guia_grados'] for r in det])
    # modelo pinhole: tamaño ~ k / d  ->  k = mediana(tamaño * d)
    for nombre, v in (('width', w), ('height', h), ('sqrt(w*h)', np.sqrt(w * h))):
        k = np.median(v * d)
        err = np.median(np.abs(k / v - d))
        print(f'{nombre:10s} ~ {k:6.1f} / d   (error mediano al invertir: {err:.3f} m)')
    a, b = np.polyfit(ang, x, 1)
    print(f'x ~ {a:.2f} * ángulo + {b:.1f}   (px por grado; centro {b:.0f} px)')

    # latencia: desfase que mejor alinea x (detección) con el ángulo real
    t_det = np.array([r['t_s'] for r in det])
    todas = [r for r in filas if r['fase'] >= 0]
    t_all = np.array([r['t_s'] for r in todas])
    ang_all = np.array([r['angulo_guia_grados'] for r in todas])
    mejor = None
    for lag in np.arange(0.0, 2.01, args.tick):
        ang_lag = np.interp(t_det - lag, t_all, ang_all)
        c = np.corrcoef(ang_lag, x)[0, 1]
        if mejor is None or c > mejor[1]:
            mejor = (lag, c)
    print(f'Latencia estimada del guía: {mejor[0]:.1f} s (correlación x-ángulo {mejor[1]:.3f})')

    for dd in (0.25, 0.35, 0.50, 0.75, 1.00):
        cerca = [r for r in filas if r['fase'] >= 0 and abs(r['d_real_m'] - dd) < 0.05]
        if cerca:
            frac = sum(1 for r in cerca if r['edad_det_s'] < 0.5) / len(cerca)
            print(f'd={dd:.2f} m: {100 * frac:3.0f} % de ticks con detección de < 0,5 s')


# ---------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ip', default='host.docker.internal')
    ap.add_argument('--etiqueta', default='sim')
    ap.add_argument('--objetivos', type=float, nargs='+',
                    default=[0.50, 0.35, 0.25, 0.35, 0.50, 0.75, 1.00],
                    help='separaciones objetivo entre centros (m), en orden')
    ap.add_argument('--laterales', type=float, nargs='+', default=[0.0],
                    help='desplazamientos laterales objetivo en cada separación (m)')
    ap.add_argument('--fase', type=float, default=8.0, help='s en cada objetivo')
    ap.add_argument('--enganche', type=float, default=6.0,
                    help='s iniciales siguiendo sin registrar (el detector engancha)')
    ap.add_argument('--tick', type=float, default=0.1, help='s por tick de control')
    ap.add_argument('--kd', type=float, default=1.5, help='(m/s)/m: ganancia de distancia')
    ap.add_argument('--adelanto', type=float, default=0.15,
                    help='m por delante del seguidor, sobre el rastro, al que se apunta')
    ap.add_argument('--kw', type=float, default=2.0, help='(rad/s)/rad: ganancia de giro')
    ap.add_argument('--v-max', type=float, default=0.35, help='m/s reales')
    ap.add_argument('--w-max', type=float, default=1.5, help='rad/s reales')
    ap.add_argument('--tolerancia', type=float, default=0.05,
                    help='m: ticks válidos de una fase si |d_camino - d_obj| < tolerancia')
    ap.add_argument('--tilt', type=float, default=105.0, help='grados (va al perfil)')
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
        # prueba de motores sobre la calzada (lejos del guía), no donde haya quedado
        colocar_detras(sim, ros, 1.5)
        ros.girar(0.5)
        escala_v, escala_w = probar_motores(ros)
        if escala_v < 0.1 or abs(escala_w) < 0.1:
            raise RuntimeError('El seguidor casi no se mueve con cmd_vel: revisa el puente.')
        filas = seguir(sim, ros, args, escala_v, escala_w, base)
        analisis(filas, args)
        ruta = base + '.csv'
        with open(ruta, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(filas[0]))
            w.writeheader()
            w.writerows(filas)
        with open(base + '_motores.txt', 'w') as fh:
            fh.write(f'escala_v {escala_v:.4f}\nescala_w {escala_w:.4f}\n')
        print(f'\nRegistro: {ruta}\nFotos: {base}/')
    finally:
        ros.parar()
        ros.destroy_node()
        rclpy.shutdown()
        sim.cerrar()


if __name__ == '__main__':
    main()
