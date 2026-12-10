#!/usr/bin/env python3
"""P3 - Ver en directo si se detecta bien al guía (robot real o simulador).

Se suscribe a camera/image_raw y a detected_object del puente y dibuja sobre la
imagen las DOS detecciones del guía:
  - verde:  detector propio (CNN de p3_detector.py, el que usa la política con
            guia.fuente = "propio"), con la MISMA clase que el entorno
            (p3_entorno.GuiaPropio) y el mismo umbral guia.confianza_min.
  - azul:   detected_object del puente (modelo preentrenado del móvil), solo si
            su timestamp es nuevo y llegó hace < guia.edad_max_deteccion_s.
Encima se escriben las variables que recibe la política (posx en [-1, 1] con el
signo del espejo corregido y tamaño = alto de la caja / alto de la imagen) y el
% de imágenes con detección en los últimos 5 s de cada detector.

La imagen se muestra CORREGIDA de espejo si camara.espejo = true (como la "ve"
la política): izquierda de la imagen = izquierda del robot.

Uso (dentro del contenedor, desde la raíz del repo, con el puente en marcha:
modules:="['object_recognition','camera']"):
    python3 p3_ver_guia.py                          # perfil_real.json si existe
    python3 p3_ver_guia.py --perfil perfil_sim.json --sim     # en RoboboSim

Teclas: t vuelve a fijar el tilt; c guarda la imagen y una fila en p3_logs/ver_guia_<fecha>.csv con lo
que dan los dos detectores (anota --nota, p. ej. la distancia medida); q sale.
"""
import argparse
import collections
import csv
import os
import time
from datetime import datetime

# Qt (ventana de OpenCV) avisa en bucle si no encuentra su carpeta de fuentes.
if os.path.isdir('/usr/share/fonts/truetype/dejavu'):
    os.environ.setdefault('QT_QPA_FONTDIR', '/usr/share/fonts/truetype/dejavu')

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image

from p3_entorno import NS, GuiaPropio, cargar_perfil

VENTANA_TASA_S = 5.0          # s para el % de imágenes con detección
VERDE, AZUL, BLANCO, NARANJA = (60, 220, 60), (255, 140, 40), (255, 255, 255), (0, 200, 255)


class Visor(Node):
    def __init__(self):
        super().__init__('p3_ver_guia')
        from robobo_ros2_interfaces.msg import DetectedObject
        self.img = None                       # (t_recepcion, Image)
        self.n_img = 0
        self.det = None                       # (t_recepcion, DetectedObject) con timestamp nuevo
        self._ts = None
        self.create_subscription(Image, NS + '/smartphone/camera/image_raw', self._cb_img, 1)
        self.create_subscription(DetectedObject, NS + '/smartphone/detected_object', self._cb_det, 10)

    def tilt(self, angulo, velocidad=30.0):
        """Mueve el atril por base/move_tilt y espera a que llegue (como p3_capturar_real.py)."""
        from robobo_ros2_interfaces.srv import MoveTilt
        cli = self.create_client(MoveTilt, NS + '/base/move_tilt')
        if not cli.wait_for_service(timeout_sec=5.0):
            print('AVISO: no está base/move_tilt; el tilt NO se ha fijado')
            return False
        req = MoveTilt.Request()
        req.angle, req.speed = float(angulo), float(velocidad)
        rclpy.spin_until_future_complete(self, cli.call_async(req), timeout_sec=5.0)
        print(f'tilt {angulo:.0f} grados')
        return True

    def _cb_img(self, m):
        self.img = (time.time(), m)
        self.n_img += 1

    def _cb_det(self, m):
        if self._ts is None or m.timestamp > self._ts:      # el puente reenvía la última
            self._ts = m.timestamp
            self.det = (time.time(), m)


def a_bgr(m):
    img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)
    return np.ascontiguousarray(img[:, :, ::-1] if m.encoding == 'rgb8' else img)


def texto(img, linea, y, color=BLANCO, x=10):
    cv2.putText(img, linea, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4)
    cv2.putText(img, linea, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)


def caja(img, cu, cv, an, al, espejo, color, etiqueta):
    """Dibuja una caja dada en coordenadas normalizadas de la imagen ORIGINAL."""
    h, w = img.shape[:2]
    if espejo:
        cu = 1.0 - cu
    x0, x1 = int((cu - an / 2) * w), int((cu + an / 2) * w)
    y0, y1 = int((cv - al / 2) * h), int((cv + al / 2) * h)
    cv2.rectangle(img, (x0, y0), (x1, y1), color, 2)
    texto(img, etiqueta, max(y0 - 6, 14), color, x=max(x0, 2))


def main():
    ap = argparse.ArgumentParser(description='Ver en directo la detección del guía.')
    ap.add_argument('--perfil', default='perfil_real.json' if os.path.exists('perfil_real.json')
                    else 'perfil_sim.json')
    ap.add_argument('--sim', action='store_true',
                    help='RoboboSim: borra la pelota verde antes de la CNN (guia.borrar_pelota)')
    ap.add_argument('--tilt', type=float, default=None,
                    help='grados; por defecto camara.tilt_grados del perfil (105, el del entrenamiento)')
    ap.add_argument('--nota', default='', help='texto para las filas guardadas con c (p. ej. d=0.35 l=0)')
    ap.add_argument('--ancho', type=int, default=540, help='ancho de la ventana, px')
    a = ap.parse_args()

    perfil = cargar_perfil(a.perfil)
    cam, g = perfil['camara'], perfil['guia']
    esc_tam = g.get('escala_tamano', 1.0)     # tamaño como lo ve la política (CAMBIOS 41)
    espejo = bool(cam.get('espejo', False))
    signo = -1.0 if espejo else 1.0
    propio = GuiaPropio(perfil)
    propio.borrar = a.sim and g.get('borrar_pelota', False)   # el guía real no lleva pelota
    edad_max = g.get('edad_max_deteccion_s', 0.5)
    print(f'Perfil {a.perfil}: modelo {g["modelo"]}, confianza_min {g["confianza_min"]}, '
          f'espejo {espejo}, borrar pelota {propio.borrar}')
    if not a.perfil.endswith('real.json') and not a.sim:
        print('AVISO: perfil de simulación con el robot real (todavía no hay perfil_real.json)')

    rclpy.init()
    nodo = Visor()
    tilt = a.tilt if a.tilt is not None else cam['tilt_grados']
    nodo.tilt(tilt)                           # misma inclinación que en el entrenamiento
    hist = collections.deque()                # (t, propio_visible, do_visible)
    ruta_csv = os.path.join('p3_logs', f'ver_guia_{datetime.now():%Y%m%d}.csv')
    cv2.namedWindow('guia', cv2.WINDOW_NORMAL)
    ultimo_n, t_print = -1, 0.0
    try:
        while rclpy.ok():
            rclpy.spin_once(nodo, timeout_sec=0.02)
            if nodo.img is None or nodo.n_img == ultimo_n:
                if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
                    break
                continue
            ultimo_n = nodo.n_img
            t_img, m = nodo.img
            img = a_bgr(m)
            ahora = time.time()

            # Detector propio: misma entrada que en el entorno (imagen original, sin voltear)
            t0 = time.time()
            p = propio(img)
            ms_cnn = 1000 * (time.time() - t0)

            # detected_object: solo si es nuevo y reciente
            d = None
            if nodo.det is not None and ahora - nodo.det[0] <= edad_max:
                d = nodo.det[1]
            d_vis = d is not None and d.confidence >= g['confianza_min']

            hist.append((ahora, p['visible'], d_vis))
            while hist and ahora - hist[0][0] > VENTANA_TASA_S:
                hist.popleft()
            tasa_p = 100 * np.mean([h[1] for h in hist])
            tasa_d = 100 * np.mean([h[2] for h in hist])

            vista = cv2.flip(img, 1) if espejo else img.copy()
            posx_p = signo * (p['cu'] - 0.5) * 2
            if p['visible']:
                caja(vista, p['cu'], p['cv'], p['ancho'], p['alto'], espejo, VERDE,
                     f'CNN {p["conf"]:.2f}')
            if d is not None:
                H, W = img.shape[:2]
                caja(vista, d.x / W, d.y / H, d.width / W, d.height / H, espejo,
                     AZUL if d_vis else NARANJA, f'{d.label} {d.confidence:.2f}')

            h, w = vista.shape[:2]
            vista = cv2.resize(vista, (a.ancho, int(h * a.ancho / w)))
            texto(vista, f'CNN propia: {"SI" if p["visible"] else "no"}  conf {p["conf"]:.2f}  '
                         f'posx {posx_p:+.2f}  tam {min(p["alto"] * esc_tam, 1):.2f}  ({tasa_p:.0f}% en {VENTANA_TASA_S:.0f} s)',
                  22, VERDE)
            if d is not None:
                posx_d = signo * (d.x / img.shape[1] - 0.5) * 2
                texto(vista, f'detected_object: {"SI" if d_vis else "baja conf"}  conf {d.confidence:.2f}  '
                             f'posx {posx_d:+.2f}  tam {d.height / img.shape[0]:.2f}  ({tasa_d:.0f}%)',
                      46, AZUL)
            else:
                texto(vista, f'detected_object: no  ({tasa_d:.0f}% en {VENTANA_TASA_S:.0f} s)', 46, AZUL)
            texto(vista, f'tilt {tilt:.0f}  |  {w}x{h} px  |  edad imagen {1000 * (ahora - t_img):.0f} ms  |  CNN {ms_cnn:.0f} ms'
                         + ('  |  espejo corregido' if espejo else ''), 70)
            cv2.imshow('guia', vista)

            if ahora - t_print > 1.0:
                print(f'CNN {"SI" if p["visible"] else "no"} conf {p["conf"]:.2f} posx {posx_p:+.2f} '
                      f'tam {min(p["alto"] * esc_tam, 1):.2f} ({tasa_p:3.0f}%)  |  detected_object '
                      f'{"SI" if d_vis else "no"} ({tasa_d:3.0f}%)')
                t_print = ahora

            k = cv2.waitKey(1) & 0xFF
            if k in (ord('q'), 27):
                break
            if k == ord('t'):                         # por si el atril se ha movido
                nodo.tilt(tilt)
            if k == ord('c'):
                os.makedirs('p3_logs', exist_ok=True)
                carpeta = os.path.join('p3_datos', 'real', 'ver_guia')
                os.makedirs(carpeta, exist_ok=True)
                nombre = os.path.join(carpeta, f'{datetime.now():%Y%m%d_%H%M%S_%f}.png')
                cv2.imwrite(nombre, img)                      # original, sin dibujos ni volteo
                nuevo = not os.path.exists(ruta_csv)
                with open(ruta_csv, 'a', newline='', encoding='utf-8') as fh:
                    wr = csv.writer(fh)
                    if nuevo:
                        wr.writerow(['t_s', 'nota', 'imagen', 'ancho_px', 'alto_px',
                                     'cnn_visible', 'cnn_conf', 'cnn_cu', 'cnn_cv', 'cnn_ancho', 'cnn_alto',
                                     'cnn_posx', 'do_visible', 'do_conf', 'do_label',
                                     'do_x_px', 'do_y_px', 'do_ancho_px', 'do_alto_px'])
                    wr.writerow([f'{ahora:.3f}', a.nota, nombre, img.shape[1], img.shape[0],
                                 int(p['visible']), f'{p["conf"]:.3f}', f'{p["cu"]:.4f}', f'{p["cv"]:.4f}',
                                 f'{p["ancho"]:.4f}', f'{p["alto"]:.4f}', f'{posx_p:+.4f}',
                                 int(d_vis), f'{d.confidence:.3f}' if d else '', d.label if d else '',
                                 d.x if d else '', d.y if d else '', d.width if d else '',
                                 d.height if d else ''])
                print('guardado', nombre)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        nodo.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
