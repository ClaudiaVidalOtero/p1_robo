#!/usr/bin/env python3
"""P3 - Entorno Gymnasium: el Robobo SEGUIDOR sigue al guía por la RoboboCity.

El MISMO código sirve en simulación y en el robot real: todo lo que cambia
(cámara, percepción, normalización, actuación, seguridad) sale del perfil
(perfil_sim.json / perfil_real.json). Cambiar de entorno = cambiar de perfil.

PERCEPCIÓN (solo sensores del seguidor, por ROS 2)
    Cada paso usa UNA imagen de smartphone/camera/image_raw recibida DESPUÉS de
    publicar la acción (ver step) y no más vieja que camara.antiguedad_max_imagen_s.
    * Guía: detector propio (p3_detector.py, CNN) sobre esa imagen; en sim se
      borra antes la pelota verde (el detector se entrenó sin ella y el guía
      real no la lleva). Variante: guia.fuente = "detected_object" (detección
      del puente, con frescura por su timestamp).
    * Carril: p3_carril.DetectorCarril (OpenCV) sobre la misma imagen, con la
      caja del guía tapada (el cuerpo blanco del guía imita una línea).

OBSERVACIÓN (Box float32, 11 componentes, normalizada)
    0  guia_visible      {0, 1}  confianza del detector >= guia.confianza_min
    1  guia_posx         [-1, 1] centro de la caja: -1 borde izquierdo, +1 derecho
                                 (imagen corregida de espejo); 0 si no se ve
    2  guia_tamano       [0, 1]  alto de la caja / alto de la imagen x guia.escala_tamano
                                 (real: la CNN ve al guía ~2 veces más pequeño que en sim a la
                                 misma distancia, CAMBIOS 41); 0 si no se ve
    3  guia_posx_ult     [-1, 1] último guia_posx visto (hacia dónde se fue)
    4  guia_t_sin_ver    [0, 1]  s desde la última detección / seguridad.tiempo_max_sin_guia_s
    5  carril_desp       [-1, 1] desplazamiento / carril.escala_desplazamiento_m
    6  carril_ang        [-1, 1] ángulo / carril.escala_angulo_rad
    7  carril_curv       [-1, 1] curvatura / carril.escala_curvatura_1m
    8  carril_validez    [0, 1]  indicador de validez de la percepción del carril
    9  a0_prev, 10 a1_prev       acción anterior (el robot tiene inercia y retardo)
    Si la validez del carril < seguridad.validez_carril_min, 5-7 valen 0 (la
    política ve que no hay carril fiable por la validez, no un valor basura).

ACCIÓN (Box float32 [-1, 1]^2, continua, sobre cmd_vel)
    v = (a0 + 1) / 2 * v_max_ms   (m/s reales, sin marcha atrás)
    w = a1 * w_max_rads           (rad/s reales)
    Se publica v / escala_v y w / escala_w: la escala (velocidad real / pedida)
    se mide en cada mundo (CAMBIOS 14), así la política pide velocidades reales.
    PARADA OPERATIVA (seguridad): sin carril válido más de tiempo_max_sin_carril_s
    o sin guía más de tiempo_max_sin_guia_s -> v = 0 (el giro se mantiene si
    seguridad.parada_permite_giro, para poder reencontrar al guía).

RECOMPENSA Y FIN (SOLO EN SIMULACIÓN, con verdad del terreno: el enunciado
permite la información privilegiada del simulador en simulación; nunca entra
en la observación). Coeficientes en la sección "recompensa" del perfil.
    separacion  +w_banda si d en banda_m; si no, -k_sep * min(excursión / 0,3 m, 1)
    carril      -k_carril * min(|e| / semiancho_carril_m, 1,5)
    cerca       -k_cerca * v / v_max si d < banda_m[0] (avanzar estando demasiado cerca:
                enseña a detenerse cuando el guía para; CAMBIOS 41)
    vista       +r_vista si el detector ve al guía
    suavidad    -k_dgiro * |a1 - a1_prev|
    terminal    -r_choque (d < colision_m), -r_salida (|e| > salida_m),
                -r_perdido (d > perdido_m)
    d = separación entre centros; e = distancia (con signo) del seguidor al
    RASTRO del guía (sus posiciones pasadas = centro de su carril).
    En el robot real no hay verdad del terreno: recompensa 0 y sin terminación
    (la decide el operador o el evaluador).

REINICIO: sim -> reinicio de la escena por conexión directa a RoboboSim y
espera a la primera detección del guía; real -> una persona coloca el
seguidor y pulsa Enter.

USO (comprobación, desde la raíz del repo, con el puente en marcha):
    python3 p3_entorno.py --pasos 50 --detalle                  # acciones aleatorias
    python3 p3_entorno.py --accion 0 0 --pasos 30 --detalle     # quieto
    python3 p3_entorno.py --perfil perfil_real.json --pasos 30  # robot real
"""

import argparse
import collections
import contextlib
import csv
import json
import math
import os
import time
from typing import ClassVar

import cv2
import gymnasium as gym
import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from gymnasium import spaces
from rclpy.node import Node
from sensor_msgs.msg import Image

from p3_carril import DetectorCarril

NS = '/robobo/robot_0'
OBJ_GUIA = 'PATHFOLLOWROBOBO'


def cargar_perfil(ruta):
    with open(ruta, encoding='utf-8') as fh:
        perfil = json.load(fh)
    perfil['_ruta'] = ruta
    return perfil


# =====================================================================
# Percepción del guía
# =====================================================================

class GuiaPropio:
    """Detector propio (CNN) sobre la imagen: dict visible, conf, cu, cv, ancho, alto (norm.)."""

    def __init__(self, perfil):
        import torch

        from p3_detector import DetectorGuia
        self.torch = torch
        g = perfil['guia']
        self.umbral = g['confianza_min']
        self.borrar = g.get('borrar_pelota', False)
        self.modelo = DetectorGuia()
        self.modelo.load_state_dict(torch.load(g['modelo'], map_location='cpu'))
        self.modelo.eval()
        torch.set_num_threads(2)

    def __call__(self, img):
        if self.borrar:                      # solo sim: el guía simulado lleva pelota
            from p3_etiquetar import RED_ALTO, RED_ANCHO, borrar_pelota
            img = borrar_pelota(img)
        else:
            from p3_etiquetar import RED_ALTO, RED_ANCHO
        x = cv2.resize(img, (RED_ANCHO, RED_ALTO), interpolation=cv2.INTER_AREA)
        with self.torch.no_grad():
            logit, caja = self.modelo(self.torch.from_numpy(x[None]))
        conf = float(self.torch.sigmoid(logit)[0])
        cu, cv, an, al = (float(t) for t in caja[0])
        return {'visible': conf >= self.umbral, 'conf': conf, 'cu': cu, 'cv': cv,
                'ancho': an, 'alto': al}


class GuiaDetectedObject:
    """Variante: smartphone/detected_object del puente (CAMBIOS 5-13).

    Sin detección el puente no publica, y a veces reenvía la última: una
    detección cuenta solo si su timestamp es nuevo y llegó hace menos de
    guia.edad_max_deteccion_s.
    """

    def __init__(self, perfil, nodo):
        from robobo_ros2_interfaces.msg import DetectedObject
        self.p = perfil
        self.ultimo = None            # (t_recepcion, msg) con timestamp nuevo
        self._ts = None
        nodo.create_subscription(DetectedObject, NS + '/smartphone/detected_object',
                                 self._cb, 10)

    def _cb(self, m):
        if self._ts is None or m.timestamp > self._ts:
            self._ts = m.timestamp
            self.ultimo = (time.time(), m)

    def __call__(self, img):
        c, g = self.p['camara'], self.p['guia']
        nada = {'visible': False, 'conf': 0.0, 'cu': 0.5, 'cv': 0.5, 'ancho': 0.0, 'alto': 0.0}
        if self.ultimo is None or time.time() - self.ultimo[0] > g.get('edad_max_deteccion_s', 0.5):
            return nada
        m = self.ultimo[1]
        if m.confidence < g['confianza_min']:
            return {**nada, 'conf': float(m.confidence)}
        return {'visible': True, 'conf': float(m.confidence), 'cu': m.x / c['ancho'],
                'cv': m.y / c['alto'], 'ancho': m.width / c['ancho'], 'alto': m.height / c['alto']}


# =====================================================================
# Verdad del terreno (SOLO simulación: recompensa, fin y métricas)
# =====================================================================

class VerdadSim:
    """Poses por ROS (sim/robot_location, sim/objects) y rastro del guía.

    Las poses se leen por ROS y no con robobosim porque su caché del robot 0 se
    congela (CAMBIOS 14). Plano (x, z) en mm; rumbo = rotation.y en grados;
    avance = (sin ry, cos ry).
    """

    def __init__(self, nodo):
        from robobo_ros2_interfaces.msg import RobotLocation, SimObjectArray
        self.seg = self.guia = None
        self.t_seg = self.t_guia = 0.0
        self.rastro = collections.deque(maxlen=4000)      # (x, z) mm del guía
        nodo.create_subscription(RobotLocation, NS + '/sim/robot_location', self._cb_seg, 10)
        nodo.create_subscription(SimObjectArray, NS + '/sim/objects', self._cb_obj, 10)

    def _cb_seg(self, m):
        self.seg = (m.position.x, m.position.z, m.rotation.y)
        self.t_seg = time.time()

    def _cb_obj(self, m):
        for o in m.objects:
            if o.object_id == OBJ_GUIA:
                self.guia = (o.position.x, o.position.z, o.rotation.y)
                self.t_guia = time.time()
                if not self.rastro or math.hypot(self.guia[0] - self.rastro[-1][0],
                                                 self.guia[1] - self.rastro[-1][1]) > 5.0:
                    self.rastro.append(self.guia[:2])

    def sembrar_rastro(self, largo_m=1.5):
        """Al reiniciar: rastro recto detrás del guía (aún no ha recorrido nada)."""
        gx, gz, ry = self.guia
        sx, sz = math.sin(math.radians(ry)), math.cos(math.radians(ry))
        self.rastro.clear()
        for k in np.arange(largo_m, -1e-9, -0.05):
            self.rastro.append((gx - 1000 * k * sx, gz - 1000 * k * sz))

    def medir(self, tramo_m=3.0):
        """(d m entre centros, e m con signo respecto al rastro, guía, seguidor)."""
        (sx, sz, _), (gx, gz, _) = self.seg, self.guia
        d = math.hypot(gx - sx, gz - sz) / 1000.0
        pts = np.array(self.rastro, dtype=float)
        # solo el último tramo del rastro (el seguidor va detrás, a < 1,5 m)
        largo = np.r_[0.0, np.cumsum(np.hypot(*np.diff(pts[::-1], axis=0).T))]
        pts = pts[::-1][largo <= tramo_m * 1000][::-1]
        mejor = (float('inf'), 0.0)
        p = np.array([sx, sz])
        for a, b in zip(pts[:-1], pts[1:]):
            ab = b - a
            t = np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-9), 0, 1)
            dist = float(np.linalg.norm(p - (a + t * ab)))
            if dist < mejor[0]:
                cruz = ab[0] * (p - a)[1] - ab[1] * (p - a)[0]
                mejor = (dist, math.copysign(dist, cruz))
        e = mejor[1] / 1000.0 if math.isfinite(mejor[0]) else float('nan')
        return d, e


# =====================================================================
# El entorno
# =====================================================================

COLUMNAS = ['config', 'episodio', 'paso', 't', 't_ros', 'edad_img_s', 'periodo_s',
            'espera_img_s', 'percepcion_s',
            'guia_visible', 'guia_conf', 'guia_cu', 'guia_alto', 'guia_t_sin_ver_s',
            'carril_validez', 'carril_desp_m', 'carril_ang_rad', 'carril_curv_1m', 'carril_lineas',
            'obs', 'a0', 'a1', 'v_ms', 'w_rads', 'v_cmd', 'w_cmd', 'parada_operativa',
            'seg_x_mm', 'seg_z_mm', 'seg_rumbo', 'guia_x_mm', 'guia_z_mm', 'd_m', 'e_m',
            'en_carril', 'r', 'terminos', 'desenlace']


class RoboboP3Env(gym.Env):
    """Seguidor de la P3. perfil: ruta del JSON; registro: CSV por paso (opcional)."""

    metadata: ClassVar[dict] = {'render_modes': []}

    def __init__(self, perfil='perfil_sim.json', pasos_max=None, registro=None,
                 config_guia='C4', verbose=False, terminaciones=None, aleatorizar=False):
        super().__init__()
        # aleatorizar: solo al ENTRENAR en sim. Cada episodio multiplica el tamaño
        # aparente del guía por un factor de guia.aleatorizar_escala_tamano (perfil),
        # para que la política tolere el error de calibración del tamaño en real.
        self.aleatorizar = aleatorizar
        self._escala_ep = 1.0
        # Causas que terminan el episodio (sim). None = todas (entrenamiento). El
        # evaluador pasa solo las que impiden seguir (perdido, fuera de calzada)
        # para contar contactos y salidas de carril dentro de un mismo recorrido.
        self.terminaciones = terminaciones
        self.p = cargar_perfil(perfil)
        self.sim = self.p['entorno'] == 'sim'
        self.pasos_max = int(pasos_max or self.p['episodio']['pasos_max'])
        self.verbose = verbose
        self.config_guia = config_guia

        if not rclpy.ok():
            rclpy.init()
        self.nodo = Node('p3_entorno')
        self.pub = self.nodo.create_publisher(Twist, NS + '/base/cmd_vel', 10)
        self._img = None            # (t_recepcion, Image)
        self.nodo.create_subscription(Image, NS + '/smartphone/camera/image_raw', self._cb_img, 1)

        self.carril = DetectorCarril(self.p)
        self.guia = (GuiaDetectedObject(self.p, self.nodo)
                     if self.p['guia'].get('fuente') == 'detected_object' else GuiaPropio(self.p))
        self.verdad = VerdadSim(self.nodo) if self.sim else None

        self.observation_space = spaces.Box(
            low=np.array([0, -1, 0, -1, 0, -1, -1, -1, 0, -1, -1], dtype=np.float32),
            high=np.ones(11, dtype=np.float32), dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)

        self._csv = self._fh = None
        if registro:
            os.makedirs(os.path.dirname(registro) or '.', exist_ok=True)
            self._fh = open(registro, 'w', newline='', encoding='utf-8')   # noqa: SIM115
            self._csv = csv.DictWriter(self._fh, fieldnames=COLUMNAS)
            self._csv.writeheader()
        self._episodio = 0
        self._t_reset_sim = None
        self._colocar_tilt()
        self._esperar_imagen(time.time(), espera=10.0, primera=True)

    # ------------------------------------------------------------- ROS

    def _cb_img(self, m):
        self._img = (time.time(), m)

    def _girar(self, segundos):
        t_fin = time.time() + segundos
        while True:
            rclpy.spin_once(self.nodo, timeout_sec=max(0.0, min(0.01, t_fin - time.time())))
            if time.time() >= t_fin:
                return

    def _esperar_imagen(self, t_min, espera=2.0, primera=False):
        """Bloquea hasta tener una imagen RECIBIDA después de t_min; devuelve (t, img BGR)."""
        t0 = time.time()
        while self._img is None or self._img[0] <= t_min:
            rclpy.spin_once(self.nodo, timeout_sec=0.01)
            if time.time() - t0 > espera:
                raise RuntimeError(
                    f'No llegan imágenes de {NS}/smartphone/camera/image_raw'
                    + (": ¿puente con el módulo 'camera'?" if primera else ' durante el episodio.'))
        t, m = self._img
        img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)
        if m.encoding == 'rgb8':
            img = img[:, :, ::-1]
        return t, m, np.ascontiguousarray(img)

    def _publicar(self, v, w):
        m = Twist()
        m.linear.x, m.angular.z = float(v), float(w)
        self.pub.publish(m)

    def _detener(self):
        for _ in range(3):
            self._publicar(0.0, 0.0)
            self._girar(0.05)

    def _colocar_tilt(self):
        from robobo_ros2_interfaces.srv import MovePan, MoveTilt
        for srv, nombre, ang in ((MoveTilt, 'move_tilt', self.p['camara']['tilt_grados']),
                                 (MovePan, 'move_pan', self.p['camara'].get('pan_grados'))):
            if ang is None:
                continue
            cli = self.nodo.create_client(srv, f'{NS}/base/{nombre}')
            if not cli.wait_for_service(timeout_sec=5.0):
                print(f'AVISO: no está base/{nombre}; no se ha fijado')
                continue
            req = srv.Request()
            tipo = int if srv is MovePan else float      # MovePan usa int32; MoveTilt, float32
            req.angle, req.speed = tipo(ang), tipo(30)
            rclpy.spin_until_future_complete(self.nodo, cli.call_async(req), timeout_sec=5.0)
        self._girar(1.5)               # que el servo llegue

    # ------------------------------------------------------------- simulador

    def _reiniciar_escena(self):
        """resetSimulation con una conexión nueva y corta (la del puente se cae; P1)."""
        import websocket
        from robobosim.RoboboSim import RoboboSim
        s = self.p['sim']
        if self._t_reset_sim is not None:      # RoboboSim corta si se encadenan reinicios
            falta = s['reset_intervalo_min_s'] - (time.time() - self._t_reset_sim)
            if falta > 0:
                self._girar(falta)
        error = None
        for _ in range(3):
            sim = RoboboSim(s['ip'])
            try:
                sim.connect()
                time.sleep(0.3)
                sim.resetSimulation()
                time.sleep(0.2)
                error = None
                break
            except (OSError, SystemExit, websocket.WebSocketException) as exc:
                error = exc
                time.sleep(1.0)
            finally:
                with contextlib.suppress(Exception):
                    sim.disconnect()
        if error is not None:
            raise RuntimeError(f'No se pudo reiniciar RoboboSim en {s["ip"]}: {error}')
        self._t_reset_sim = time.time()
        self._girar(s['reset_espera_s'])

    # ------------------------------------------------------------- percepción

    def _percibir(self, img):
        """Guía y carril sobre la misma imagen. Devuelve (guia, carril)."""
        g = self.guia(img)
        caja = None
        if g['visible']:
            c = self.p['camara']
            caja = ((g['cu'] - g['ancho'] / 2) * c['ancho'], (g['cv'] - g['alto'] / 2) * c['alto'],
                    (g['cu'] + g['ancho'] / 2) * c['ancho'], (g['cv'] + g['alto'] / 2) * c['alto'])
        car = self.carril.detectar(img, caja)
        car.pop('_debug', None)
        return g, car

    def _observacion(self, g, car, ahora, a_prev):
        c, cr, seg = self.p['camara'], self.p['carril'], self.p['seguridad']
        signo = -1.0 if c['espejo'] else 1.0           # posx en la imagen corregida
        if g['visible']:
            self._t_visto = ahora
            self._posx_ult = float(np.clip(signo * (g['cu'] - 0.5) * 2, -1, 1))
        t_sin = ahora - self._t_visto
        valido = car['validez'] >= seg['validez_carril_min']
        if valido:
            self._t_carril = ahora
        obs = [float(g['visible']),
               self._posx_ult if g['visible'] else 0.0,
               float(np.clip(g['alto'] * self.p['guia'].get('escala_tamano', 1.0) * self._escala_ep,
                             0, 1)) if g['visible'] else 0.0,
               self._posx_ult,
               float(np.clip(t_sin / seg['tiempo_max_sin_guia_s'], 0, 1)),
               float(np.clip(car['desplazamiento_m'] / cr['escala_desplazamiento_m'], -1, 1)) if valido else 0.0,
               float(np.clip(car['angulo_rad'] / cr['escala_angulo_rad'], -1, 1)) if valido else 0.0,
               float(np.clip(car['curvatura_1m'] / cr['escala_curvatura_1m'], -1, 1)) if valido else 0.0,
               float(car['validez']), float(a_prev[0]), float(a_prev[1])]
        return np.array(obs, dtype=np.float32), t_sin

    # ------------------------------------------------------------- recompensa (sim)

    def _recompensa(self, d, e, g, a, a_prev):
        r = self.p['recompensa']
        lo, hi = r['banda_m']
        exc = max(lo - d, d - hi, 0.0)
        t = {'separacion': r['w_banda'] if exc == 0 else -r['k_sep'] * min(exc / 0.3, 1.0),
             'carril': -r['k_carril'] * min(abs(e) / r['semiancho_carril_m'], 1.5),
             # castigo plano por paso fuera del carril (CAMBIOS 37), además del lineal
             'fuera_carril': -r['r_fuera_carril'] if abs(e) > r['semiancho_carril_m'] else 0.0,
             # avanzar más cerca que la banda: castigo proporcional a v (a0 = -1 -> v = 0)
             'cerca': -r.get('k_cerca', 0.0) * (float(a[0]) + 1.0) / 2.0 if d < lo else 0.0,
             'vista': r['r_vista'] if g['visible'] else 0.0,
             'suavidad': -r['k_dgiro'] * abs(float(a[1]) - float(a_prev[1]))}
        fin = None
        if d < r['colision_m']:
            fin, t['terminal'] = 'colision', -r['r_choque']
        elif abs(e) > r['salida_m']:
            fin, t['terminal'] = 'fuera_calzada', -r['r_salida']
        elif d > r['perdido_m']:
            fin, t['terminal'] = 'perdido', -r['r_perdido']
        return float(sum(t.values())), t, fin

    # ------------------------------------------------------------- Gymnasium

    def reset(self, seed=None, options=None):
        super().reset(seed=seed, options=options)
        self._detener()
        if self.sim:
            self._reiniciar_escena()
            self._colocar_tilt()                 # el reinicio puede mover el tilt
            t_r = time.time()
            while self.verdad.t_seg <= t_r or self.verdad.t_guia <= t_r:   # poses ya nuevas
                rclpy.spin_once(self.nodo, timeout_sec=0.05)
                if time.time() - t_r > 5.0:
                    raise RuntimeError('No llegan poses de sim/robot_location y sim/objects')
            self.verdad.sembrar_rastro()
        else:
            input('Coloca el seguidor detrás del guía, en su carril, y pulsa Enter... ')
        self._episodio += 1
        self._paso = 0
        rango = self.p['guia'].get('aleatorizar_escala_tamano')
        self._escala_ep = (float(self.np_random.uniform(*rango))
                           if self.aleatorizar and self.sim and rango else 1.0)
        self._a_prev = np.zeros(2, dtype=np.float32)
        self._posx_ult = 0.0
        ahora = time.time()
        self._t0 = self._t_visto = self._t_carril = self._t_paso = ahora
        # espera a la primera detección del guía (el robot está parado)
        espera = self.p['episodio']['espera_primera_deteccion_s']
        while True:
            t_img, m, img = self._esperar_imagen(time.time())
            g, car = self._percibir(img)
            if g['visible'] or time.time() - ahora > espera:
                break
        if not g['visible']:
            print(f'AVISO: el guía no se ve tras {espera} s de reinicio.')
        obs, _ = self._observacion(g, car, time.time(), self._a_prev)
        return obs, {'guia_visible': g['visible'], 'carril_validez': car['validez']}

    def step(self, accion):
        pol, seg = self.p['politica'], self.p['seguridad']
        a = np.clip(np.asarray(accion, dtype=np.float32), -1.0, 1.0)
        v = (float(a[0]) + 1.0) / 2.0 * pol['v_max_ms']
        w = float(a[1]) * pol['w_max_rads']

        # Parada operativa: con la información del paso ANTERIOR (lo que se sabía al decidir).
        ahora = time.time()
        sin_carril = ahora - self._t_carril > seg['tiempo_max_sin_carril_s']
        sin_guia = ahora - self._t_visto > seg['tiempo_max_sin_guia_s']
        parada = bool(seg.get('parada_operativa', True) and (sin_carril or sin_guia))
        if parada:
            v = 0.0
            if not seg.get('parada_permite_giro', True):
                w = 0.0
        v_cmd, w_cmd = v / pol['escala_v'], w / pol['escala_w']

        # 1. Acción. 2. Periodo de control (se reenvía por el temporizador de 0,5 s
        # de cmd_vel). 3. OBSERVACIÓN POSTERIOR A LA ACCIÓN: imagen recibida al
        # menos espera_min_accion_s después de publicar y, como mínimo, al final
        # del periodo; si la última es más vieja que la antigüedad máxima, se espera otra.
        t_a = time.time()
        self._publicar(v_cmd, w_cmd)
        self._girar(max(0.0, pol['periodo_control_s'] - 0.03))
        self._publicar(v_cmd, w_cmd)
        t_min = max(t_a + self.p['camara']['espera_min_accion_s'],
                    time.time() - self.p['camara']['antiguedad_max_imagen_s'])
        t_esp = time.time()
        t_img, msg, img = self._esperar_imagen(t_min)
        t_per = time.time()
        g, car = self._percibir(img)
        ahora = time.time()
        self._tiempos = (t_per - t_esp, ahora - t_per)     # espera de imagen, percepción
        obs, t_sin = self._observacion(g, car, ahora, a)
        self._paso += 1

        r, terminos, fin, d, e = 0.0, {}, None, float('nan'), float('nan')
        if self.sim:
            d, e = self.verdad.medir()
            r, terminos, fin = self._recompensa(d, e, g, a, self._a_prev)
            if fin is not None and self.terminaciones is not None and fin not in self.terminaciones:
                fin = None                  # se registra (d, e) pero el recorrido sigue
        terminated = fin is not None
        truncated = not terminated and self._paso >= self.pasos_max
        if terminated or truncated:
            self._detener()
        desenlace = fin or ('completado' if truncated else '')

        periodo = ahora - self._t_paso
        self._t_paso = ahora
        info = {'guia': g, 'carril': {k: car[k] for k in ('desplazamiento_m', 'angulo_rad',
                                                           'curvatura_1m', 'validez', 'lineas')},
                'edad_img_s': ahora - t_img, 'periodo_s': periodo,
                'espera_img_s': self._tiempos[0], 'percepcion_s': self._tiempos[1], 'parada_operativa': parada,
                'v_ms': v, 'w_rads': w, 'd_m': d, 'e_m': e, 'desenlace': desenlace, **terminos}
        if self._csv:
            self._registrar(obs, a, v, w, v_cmd, w_cmd, parada, g, car, t_sin, msg, t_img,
                            periodo, d, e, r, terminos, desenlace)
        if self.verbose:
            print(f'paso {self._paso:3d}  {1000 * periodo:4.0f} ms  edad {1000 * (ahora - t_img):3.0f} ms  '
                  f'(esp {1000 * self._tiempos[0]:3.0f} per {1000 * self._tiempos[1]:3.0f})  '
                  f'guía {"sí" if g["visible"] else "no"} ({g["conf"]:.2f}) posx {obs[1]:+.2f} '
                  f'tam {obs[2]:.2f}  carril val {car["validez"]:.2f} desp {car["desplazamiento_m"]:+.3f}  '
                  f'v {v:.2f} w {w:+.2f}{" PARADA" if parada else ""}'
                  + (f'  d {d:.2f} e {e:+.3f} r {r:+.2f}' if self.sim else '')
                  + (f'  -> {desenlace}' if desenlace else ''))
        self._a_prev = a
        return obs, r, terminated, truncated, info

    def _registrar(self, obs, a, v, w, v_cmd, w_cmd, parada, g, car, t_sin, msg, t_img,
                   periodo, d, e, r, terminos, desenlace):
        vs = self.verdad
        fila = {'config': self.config_guia, 'episodio': self._episodio, 'paso': self._paso,
                't': f'{time.time() - self._t0:.3f}',
                't_ros': f'{msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9:.3f}',
                'edad_img_s': f'{time.time() - t_img:.3f}', 'periodo_s': f'{periodo:.3f}',
                'espera_img_s': f'{self._tiempos[0]:.3f}', 'percepcion_s': f'{self._tiempos[1]:.3f}',
                'guia_visible': int(g['visible']), 'guia_conf': f'{g["conf"]:.3f}',
                'guia_cu': f'{g["cu"]:.4f}', 'guia_alto': f'{g["alto"]:.4f}',
                'guia_t_sin_ver_s': f'{t_sin:.2f}', 'carril_validez': f'{car["validez"]:.3f}',
                'carril_desp_m': f'{car["desplazamiento_m"]:.4f}',
                'carril_ang_rad': f'{car["angulo_rad"]:.4f}',
                'carril_curv_1m': f'{car["curvatura_1m"]:.4f}', 'carril_lineas': car['lineas'],
                'obs': ' '.join(f'{x:.4f}' for x in obs), 'a0': f'{a[0]:.4f}', 'a1': f'{a[1]:.4f}',
                'v_ms': f'{v:.4f}', 'w_rads': f'{w:.4f}', 'v_cmd': f'{v_cmd:.4f}',
                'w_cmd': f'{w_cmd:.4f}', 'parada_operativa': int(parada),
                'r': f'{r:.4f}', 'terminos': json.dumps({k: round(x, 4) for k, x in terminos.items()}),
                'desenlace': desenlace}
        if self.sim:
            fila.update({'seg_x_mm': f'{vs.seg[0]:.1f}', 'seg_z_mm': f'{vs.seg[1]:.1f}',
                         'seg_rumbo': f'{vs.seg[2]:.1f}', 'guia_x_mm': f'{vs.guia[0]:.1f}',
                         'guia_z_mm': f'{vs.guia[1]:.1f}', 'd_m': f'{d:.4f}', 'e_m': f'{e:.4f}',
                         'en_carril': int(abs(e) <= self.p['recompensa']['semiancho_carril_m'])})
        self._csv.writerow(fila)
        if desenlace:
            self._fh.flush()

    def close(self):
        with contextlib.suppress(Exception):
            self._detener()
        if self._fh:
            self._fh.close()
        with contextlib.suppress(Exception):
            self.nodo.destroy_node()


# =====================================================================
# Comprobación
# =====================================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--perfil', default='perfil_sim.json')
    ap.add_argument('--pasos', type=int, default=50)
    ap.add_argument('--episodios', type=int, default=1)
    ap.add_argument('--accion', type=float, nargs=2, default=None, help='a0 a1 fijas (si no, aleatorias)')
    ap.add_argument('--registro', default=None, help='CSV por paso')
    ap.add_argument('--detalle', action='store_true')
    args = ap.parse_args()
    env = RoboboP3Env(args.perfil, pasos_max=args.pasos, registro=args.registro, verbose=args.detalle)
    try:
        for _ in range(args.episodios):
            obs, info = env.reset()
            print('reset:', np.round(obs, 3), info)
            periodos, edades, fin = [], [], False
            while not fin:
                a = env.action_space.sample() if args.accion is None else np.array(args.accion)
                obs, r, term, trunc, info = env.step(a)
                periodos.append(info['periodo_s'])
                edades.append(info['edad_img_s'])
                fin = term or trunc
            print(f'{len(periodos)} pasos, desenlace {info["desenlace"]}; periodo mediano '
                  f'{1000 * np.median(periodos[1:] or periodos):.0f} ms (máx '
                  f'{1000 * max(periodos):.0f}); edad de la imagen mediana '
                  f'{1000 * np.median(edades):.0f} ms')
    finally:
        env.close()


if __name__ == '__main__':
    main()
