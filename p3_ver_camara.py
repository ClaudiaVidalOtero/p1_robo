#!/usr/bin/env python3
"""P3 - Ver en directo la cámara del Robobo real, mover tilt/pan y grabar datos.

Herramienta de laboratorio: elegir el tilt del perfil real, ver qué parte del
carril y del guía entra en la imagen, y guardar imágenes con su registro
(marcas temporales, tilt, pan, nombre de la toma) para calibrar y para afinar
el detector propio. No usa ROS: se conecta a la app del móvil con robobopy,
como teleop_robobo.py, así que se ejecuta en Windows sin contenedor. No tengáis
el puente ROS ni el teleop conectados al robot a la vez (la app admite uno).

Instalación (una vez):
    pip install robobopy robobopy-videostream opencv-python numpy

Uso:
    python p3_ver_camara.py --ip <IP de la app>
    python p3_ver_camara.py --ip <IP> --sesion lab1 --toma carril_recta --hz 5 --iluminacion "fluorescentes"

Teclas (con la ventana de la imagen activa):
    g        empezar / parar la GRABACIÓN continua (a --hz imágenes/s como máximo)
    c        guardar UNA imagen (foto suelta)
    s / w    tilt +5 / -5 grados      (en Robobo, más tilt = cámara más hacia el suelo;
    d / e    tilt +1 / -1 grados       en sim, tilt 105 equivale a ~19 grados hacia abajo)
    a / f    pan  -5 / +5 grados
    r        volver al tilt y pan iniciales
    q / Esc  salir

Salida: p3_datos/real/camara/<sesion>/
    sesion.json        IP, fecha, tilt/pan iniciales, iluminación, --hz
    registro.csv       una fila por imagen guardada:
                         t_pc_s       instante de recepción en el portátil (s, época Unix)
                         t_movil_ms   marca temporal del móvil que viene con la imagen (ms)
                         frame_id     contador de imágenes del móvil
                         tilt_grados, pan_grados   posición pedida al atril
                         toma         nombre de la toma (--toma + nº de grabación, o "foto")
                         archivo      ruta relativa de la imagen
                         ancho_px, alto_px
    <toma>_<n>/*.png   imágenes originales, sin texto encima

La imagen llega por el stream de robobopy (puerto 40405), que puede tener otra
resolución que camera/image_raw de ROS. Si el móvil no emite (0 imágenes), el
script lo indica en la ventana y reenvía startCamera/startStream cada 5 s.
"""
import argparse
import csv
import json
import os
import time
from datetime import datetime

import cv2
import numpy as np

TILT_MIN, TILT_MAX = 5, 105          # grados, límites del atril del Robobo
PAN_MIN, PAN_MAX = -160, 160         # grados
VELOCIDAD_ATRIL = 20                 # velocidad de movimiento del atril (0-100)
SIN_IMAGEN_AVISO_S = 3.0             # s sin imagen nueva -> aviso en pantalla
REINTENTO_STREAM_S = 5.0             # s entre reenvíos de startCamera/startStream
CAMPOS = ['t_pc_s', 't_movil_ms', 'frame_id', 'tilt_grados', 'pan_grados',
          'toma', 'archivo', 'ancho_px', 'alto_px']


def leer_imagen(video, ultimo_id):
    """(img o None si no hay imagen NUEVA, t_movil, frame_id), con cualquier versión
    de robobopy_videostream: las nuevas (1.2) esperan con get_image(timeout); las
    antiguas no aceptan timeout y devuelven al momento la última imagen recibida,
    así que la misma imagen se reconoce por su frame_id y no se cuenta dos veces."""
    try:
        res = video.socket.get_image(timeout=0.05)
    except TypeError:                                  # versión antigua: sin timeout
        res = video.socket.get_image()
        time.sleep(0.02)                               # no girar en vacío
    if res is None or len(res) < 5 or res[1] is None:
        return None, 0, ultimo_id
    img, t_movil, frame_id = res[1], res[2], res[4]
    if frame_id and frame_id == ultimo_id:             # repetida (versión antigua)
        return None, t_movil, frame_id
    return img, t_movil, frame_id


def texto(img, linea, y, color=(255, 255, 255)):
    """Texto legible sobre cualquier fondo (contorno negro)."""
    cv2.putText(img, linea, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
    cv2.putText(img, linea, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


class Registro:
    """Carpeta de la sesión + registro.csv (se abre al guardar la primera imagen)."""

    def __init__(self, sesion, meta):
        self.dir = os.path.join('p3_datos', 'real', 'camara', sesion)
        self.meta = meta
        self.fh = None
        self.csv = None
        self.n = 0

    def _abrir(self):
        os.makedirs(self.dir, exist_ok=True)
        ruta_meta = os.path.join(self.dir, 'sesion.json')
        if not os.path.exists(ruta_meta):
            with open(ruta_meta, 'w', encoding='utf-8') as fh:
                json.dump(self.meta, fh, indent=2, ensure_ascii=False)
        ruta = os.path.join(self.dir, 'registro.csv')
        nuevo = not os.path.exists(ruta)
        self.fh = open(ruta, 'a', newline='', encoding='utf-8')
        self.csv = csv.DictWriter(self.fh, fieldnames=CAMPOS)
        if nuevo:
            self.csv.writeheader()

    def guardar(self, img, t_pc, t_movil, frame_id, tilt, pan, toma):
        if self.fh is None:
            self._abrir()
        carpeta = os.path.join(self.dir, toma)
        os.makedirs(carpeta, exist_ok=True)
        nombre = f'{frame_id:07d}_{int(t_pc * 1000)}.png'
        cv2.imwrite(os.path.join(carpeta, nombre), img)
        h, w = img.shape[:2]
        self.csv.writerow({'t_pc_s': f'{t_pc:.3f}', 't_movil_ms': t_movil, 'frame_id': frame_id,
                           'tilt_grados': tilt, 'pan_grados': pan, 'toma': toma,
                           'archivo': f'{toma}/{nombre}', 'ancho_px': w, 'alto_px': h})
        self.fh.flush()                      # que no se pierda nada si se corta
        self.n += 1

    def siguiente_toma(self, base):
        """Nombre libre <base>_<n> (no pisa tomas de ejecuciones anteriores)."""
        n = 1
        while os.path.exists(os.path.join(self.dir, f'{base}_{n}')):
            n += 1
        return f'{base}_{n}'

    def cerrar(self):
        if self.fh is not None:
            self.fh.close()


def main():
    ap = argparse.ArgumentParser(description='Ver la cámara del Robobo, mover tilt/pan y grabar datos.')
    ap.add_argument('--ip', required=True, help='IP que muestra la app de Robobo')
    ap.add_argument('--tilt', type=int, default=105, help='tilt inicial, grados (105 = el de sim)')
    ap.add_argument('--pan', type=int, default=0, help='pan inicial, grados')
    ap.add_argument('--sesion', default=datetime.now().strftime('%Y%m%d'),
                    help='carpeta de salida en p3_datos/real/camara/ (por defecto, la fecha)')
    ap.add_argument('--toma', default='toma', help='nombre base de las grabaciones (g)')
    ap.add_argument('--hz', type=float, default=5.0, help='imágenes/s máximas al grabar')
    ap.add_argument('--iluminacion', default='', help='nota sobre la luz del aula (va a sesion.json)')
    ap.add_argument('--ancho', type=int, default=720, help='ancho de la ventana, px')
    a = ap.parse_args()

    from robobopy.Robobo import Robobo
    from robobopy_videostream.RoboboVideo import RoboboVideo

    print(f'Conectando con {a.ip}:40404 ... (si se queda en "wait", el portátil no '
          'llega al robot: revisa que estén en la misma wifi)')
    rob = Robobo(a.ip)
    rob.connect()
    rob.startCamera()                 # antes que el vídeo: si no, no llegan imágenes
    rob.startStream()
    video = RoboboVideo(a.ip)
    video.connect()

    tilt = max(TILT_MIN, min(TILT_MAX, a.tilt))
    pan = max(PAN_MIN, min(PAN_MAX, a.pan))
    rob.movePanTo(pan, VELOCIDAD_ATRIL, False)
    rob.moveTiltTo(tilt, VELOCIDAD_ATRIL, False)

    reg = Registro(a.sesion, {'ip': a.ip, 'fecha': datetime.now().isoformat(timespec='seconds'),
                              'tilt_inicial_grados': tilt, 'pan_inicial_grados': pan,
                              'hz_grabacion': a.hz, 'iluminacion': a.iluminacion,
                              'fuente': 'robobopy-videostream (puerto 40405)'})
    print(f'Salida: {reg.dir}')
    print('Teclas: g grabar/parar, c foto, s/w tilt ±5, d/e ±1, a/f pan, r reinicio, q salir')

    ventana = 'Robobo - camara'
    cv2.namedWindow(ventana, cv2.WINDOW_NORMAL)
    ultima = np.zeros((int(a.ancho * 4 / 3), a.ancho, 3), np.uint8)   # nada recibido aún
    t_ultima = None                   # instante de la última imagen nueva
    t_inicio = time.monotonic()
    t_reintento = time.monotonic()
    t_ultima_grabada = 0.0
    fps, n_recibidas = 0.0, 0
    ultimo_id = None                  # frame_id de la última imagen (para no repetirla)
    grabando, toma = False, None
    try:
        while True:
            # Espera corta: la ventana sigue respondiendo aunque el móvil no emita.
            img, t_movil, frame_id = leer_imagen(video, ultimo_id)
            ultimo_id = frame_id
            ahora = time.monotonic()
            if img is not None:
                meta_ultima = (t_movil, frame_id)        # para la foto suelta (c)
                if t_ultima is not None:
                    fps = 0.9 * fps + 0.1 / max(ahora - t_ultima, 1e-3)
                t_ultima, ultima = ahora, img
                n_recibidas += 1
                if grabando and ahora - t_ultima_grabada >= 1.0 / a.hz:
                    reg.guardar(img, time.time(), t_movil, frame_id, tilt, pan, toma)
                    t_ultima_grabada = ahora

            sin_imagen_s = ahora - (t_ultima if t_ultima is not None else t_inicio)
            if sin_imagen_s > SIN_IMAGEN_AVISO_S and ahora - t_reintento > REINTENTO_STREAM_S:
                rob.startCamera()             # por si la app no había arrancado la cámara
                rob.startStream()
                t_reintento = ahora

            h, w = ultima.shape[:2]
            vista = cv2.resize(ultima, (a.ancho, int(h * a.ancho / w)))
            texto(vista, f'tilt {tilt}  pan {pan}  |  {w}x{h} px  |  {fps:4.1f} img/s', 26)
            texto(vista, f'sesion {a.sesion}  |  guardadas {reg.n}', 52)
            if grabando:
                cv2.circle(vista, (a.ancho - 24, 24), 10, (0, 0, 255), -1)
                texto(vista, f'GRABANDO {toma}', 78, (0, 0, 255))
            if sin_imagen_s > SIN_IMAGEN_AVISO_S:
                texto(vista, f'SIN IMAGEN desde hace {sin_imagen_s:.0f} s', 110, (0, 200, 255))
                texto(vista, 'Movil: pantalla encendida, app delante,', 136, (0, 200, 255))
                texto(vista, 'permiso de camara y streaming activados', 162, (0, 200, 255))
            cv2.imshow(ventana, vista)

            k = cv2.waitKey(1) & 0xFF
            nuevo_tilt, nuevo_pan = tilt, pan
            if k in (ord('q'), 27):
                break
            elif k == ord('g'):
                grabando = not grabando
                if grabando:
                    os.makedirs(reg.dir, exist_ok=True)
                    toma = reg.siguiente_toma(a.toma)
                    print('GRABANDO', toma)
                else:
                    print('parada la grabación de', toma, '- guardadas en total:', reg.n)
            elif k == ord('c'):
                if t_ultima is None:
                    print('todavía no ha llegado ninguna imagen')
                else:
                    reg.guardar(ultima, time.time(), *meta_ultima, tilt, pan, 'foto')
                    print('foto guardada')
            elif k == ord('s'):
                nuevo_tilt = tilt + 5
            elif k == ord('w'):
                nuevo_tilt = tilt - 5
            elif k == ord('d'):
                nuevo_tilt = tilt + 1
            elif k == ord('e'):
                nuevo_tilt = tilt - 1
            elif k == ord('a'):
                nuevo_pan = pan - 5
            elif k == ord('f'):
                nuevo_pan = pan + 5
            elif k == ord('r'):
                nuevo_tilt, nuevo_pan = a.tilt, a.pan

            nuevo_tilt = max(TILT_MIN, min(TILT_MAX, nuevo_tilt))
            nuevo_pan = max(PAN_MIN, min(PAN_MAX, nuevo_pan))
            if nuevo_tilt != tilt:
                tilt = nuevo_tilt
                rob.moveTiltTo(tilt, VELOCIDAD_ATRIL, False)
                print('tilt', tilt)
            if nuevo_pan != pan:
                pan = nuevo_pan
                rob.movePanTo(pan, VELOCIDAD_ATRIL, False)
                print('pan', pan)
    except KeyboardInterrupt:
        pass
    finally:
        reg.cerrar()
        cv2.destroyAllWindows()
        try:
            video.disconnect()
            rob.stopStream()
        except Exception:
            pass
        rob.disconnect()
        print(f'Imágenes recibidas {n_recibidas}, guardadas {reg.n}. Último tilt {tilt}, pan {pan}.')
        print('Robot desconectado.')


if __name__ == '__main__':
    main()
