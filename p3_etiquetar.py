"""P3 - Etiquetado automático del guía en imágenes de RoboboSim (detector propio).

Las imágenes de p3_capturar_sim.py llevan la pose real del guía y del seguidor.
Con un modelo de cámara se proyecta la caja 3D del guía en cada imagen y así se
obtienen las etiquetas sin marcar nada a mano. La pelota verde, que en el
simulador va pegada al guía y no se puede quitar, se usa SOLO como referencia
para calibrar la cámara y después se BORRA de las imágenes de entrenamiento:
el detector aprende el robot sin pelota, como el guía real.

Pasos:
  calibrar   Detecta la pelota por color en cada imagen y ajusta los parámetros
             que no da camera_info (inclinación de la cámara, altura relativa,
             adelanto de la cámara respecto al centro del seguidor, posición de
             la pelota sobre el guía y el signo del eje lateral) por mínimos
             cuadrados entre la pelota proyectada y la observada. Guarda
             p3_datos/camara_sim.json.
  revisar    Dibuja la caja proyectada y la pelota en N imágenes al azar
             (p3_datos/sim/<sesion>/revision/) para comprobar las etiquetas a ojo.
  dataset    Genera p3_datos/dataset_<nombre>.npz: imágenes reducidas a 120 x 160
             con la pelota BORRADA (inpainting), etiqueta visible (0/1), caja
             normalizada (u0, v0, u1, v1) en [0, 1] y metadatos (distancia y
             ángulo reales, salida de detected_object) para evaluar.

Cámara (camera_info del puente en sim): fx = fy = 384 px, cx = 240, cy = 320,
imagen 480 x 640. Convenio de las poses: el de p3_calibrar_guia.py (mm, grados).

USO (dentro del contenedor, desde la raíz del repo):
    python3 p3_etiquetar.py calibrar --sesiones prueba s1
    python3 p3_etiquetar.py revisar --sesiones s1 --n 12
    python3 p3_etiquetar.py dataset --sesiones s1 s2 --nombre sim
"""

import argparse
import csv
import json
import math
import os
import random

import cv2
import numpy as np
from scipy.optimize import least_squares

RUTA_SIM = os.path.join('p3_datos', 'sim')
RUTA_CAMARA = os.path.join('p3_datos', 'camara_sim.json')
FX = FY = 384.0
CX, CY = 240.0, 320.0
ANCHO, ALTO = 480, 640

# Pelota verde del simulador en HSV de OpenCV (H 0-180). Calibrado a ojo con
# las imágenes de Follow City: verde saturado y claro.
VERDE_BAJO = np.array([35, 90, 70])
VERDE_ALTO = np.array([85, 255, 255])

# Caja del guía en su propio marco (mm): lateral ±ANCHO/2, longitudinal
# ±LARGO/2 respecto al centro, vertical desde el suelo hasta ALTO_ROBOT
# (incluye el móvil, la parte más reconocible también en el real). Ajustadas a
# ojo con 'revisar' (CAMBIOS 15): con 120 x 200 mm quedaban fuera una rueda y la
# parte de arriba del móvil; con 280 mm de alto aún asomaba el móvil y, con la
# cámara reajustada sobre s1 (más imágenes), también con 320 x 140 mm.
GUIA_ANCHO_MM = 160.0
GUIA_LARGO_MM = 160.0
GUIA_ALTO_MM = 360.0

# Tamaño de entrada del detector propio (p3_detector.py): imagen reducida 4x.
RED_ANCHO, RED_ALTO = 120, 160
# Etiqueta "visible" si se ve al menos esta fracción de la caja del guía.
VISIBLE_MIN = 0.3


# ---------------------------------------------------------------------
# Datos
# ---------------------------------------------------------------------

def leer_capturas(sesiones):
    filas = []
    for ses in sesiones:
        with open(os.path.join(RUTA_SIM, ses, 'capturas.csv')) as fh:
            for f in csv.DictReader(fh):
                f['sesion'] = ses
                for k in ('g_x', 'g_y', 'g_z', 'g_rumbo', 's_x', 's_y', 's_z', 's_rumbo'):
                    f[k] = float(f[k])
                filas.append(f)
    return filas


def ruta_imagen(f):
    return os.path.join(RUTA_SIM, f['sesion'], 'img', f['imagen'])


def detectar_pelota(img):
    """(u, v, radio) de la mancha verde más grande y redonda, o None."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, VERDE_BAJO, VERDE_ALTO)
    cont, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mejor = None
    for c in cont:
        area = cv2.contourArea(c)
        if area < 30:
            continue
        (u, v), r = cv2.minEnclosingCircle(c)
        redondez = area / (math.pi * r * r)
        if redondez > 0.5 and (mejor is None or area > mejor[3]):
            mejor = (u, v, r, area)
    return None if mejor is None else mejor[:3]


def mascara_pelota(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, VERDE_BAJO, VERDE_ALTO)


# ---------------------------------------------------------------------
# Modelo de cámara
# ---------------------------------------------------------------------

def a_camara(p_mundo, f, p):
    """Punto (x, y_altura, z) en mm del mundo -> coordenadas de cámara (xc, yc, zc).

    p: dict con pitch (rad; < 0 = mira hacia abajo: el horizonte queda por
    encima del centro, en v = cy + fy*tan(pitch)), h_cam (mm, altura de la cámara
    sobre el suelo), adelanto (mm, cámara por delante del centro del seguidor) y
    signo (±1, sentido del eje lateral; CAMBIOS 12).
    """
    r = math.radians(f['s_rumbo'])
    dx, dz = p_mundo[0] - f['s_x'], p_mundo[2] - f['s_z']
    delante = dx * math.sin(r) + dz * math.cos(r) - p['adelanto']
    lado = p['signo'] * (dx * math.cos(r) - dz * math.sin(r))
    arriba = p_mundo[1] - p['h_cam']
    c, s = math.cos(p['pitch']), math.sin(p['pitch'])
    zc = delante * c - arriba * s
    yc = delante * s - arriba * c          # hacia abajo en la imagen
    return lado, yc, zc


def proyectar(p_mundo, f, p):
    xc, yc, zc = a_camara(p_mundo, f, p)
    if zc <= 10.0:
        return None
    return CX + FX * xc / zc, CY + FY * yc / zc


def punto_guia(f, adelante_mm, lado_mm, altura_mm):
    """Punto del guía dado en su marco (adelante, lado, altura sobre el suelo)."""
    r = math.radians(f['g_rumbo'])
    x = f['g_x'] + adelante_mm * math.sin(r) + lado_mm * math.cos(r)
    z = f['g_z'] + adelante_mm * math.cos(r) - lado_mm * math.sin(r)
    return x, altura_mm, z


def caja_guia(f, p):
    """Caja 2D (u0, v0, u1, v1) del guía proyectando su caja 3D, recortada a la imagen.

    None si queda detrás de la cámara o fuera de la imagen. También devuelve la
    fracción visible (área recortada / área sin recortar).
    """
    pts = []
    for a in (-GUIA_LARGO_MM / 2, GUIA_LARGO_MM / 2):
        for l in (-GUIA_ANCHO_MM / 2, GUIA_ANCHO_MM / 2):
            for h in (0.0, GUIA_ALTO_MM):
                q = proyectar(punto_guia(f, a, l, h), f, p)
                if q is None:
                    return None, 0.0
                pts.append(q)
    us, vs = [q[0] for q in pts], [q[1] for q in pts]
    u0, v0, u1, v1 = min(us), min(vs), max(us), max(vs)
    area = (u1 - u0) * (v1 - v0)
    cu0, cv0, cu1, cv1 = max(u0, 0), max(v0, 0), min(u1, ANCHO), min(v1, ALTO)
    if cu1 <= cu0 or cv1 <= cv0:
        return None, 0.0
    return (cu0, cv0, cu1, cv1), (cu1 - cu0) * (cv1 - cv0) / area


# ---------------------------------------------------------------------
# Pasos
# ---------------------------------------------------------------------

def calibrar(args):
    filas = leer_capturas(args.sesiones)
    obs = []
    for f in filas:
        img = cv2.imread(ruta_imagen(f))
        b = detectar_pelota(img)
        # la pelota solo vale si está entera (no tocando el borde)
        if b and args.margen < b[0] < ANCHO - args.margen and args.margen < b[1] < ALTO - args.margen:
            obs.append((f, b))
    print(f'Pelota detectada en {len(obs)} de {len(filas)} imágenes')

    # Con la pelota sola solo se observa la DIFERENCIA de altura cámara-pelota:
    # la altura de la pelota se fija (--pelota-alto) y se ajusta la de la cámara.
    bola_alto = args.pelota_alto

    def residuos(x, signo):
        p = {'pitch': x[0], 'h_cam': x[1], 'adelanto': x[2], 'signo': signo}
        bola_atras = x[3]
        res = []
        for f, (u, v, _) in obs:
            q = proyectar(punto_guia(f, -bola_atras, 0.0, bola_alto), f, p)
            res += [500.0, 500.0] if q is None else [q[0] - u, q[1] - v]
        return np.array(res)

    mejor = None
    x0 = [math.radians(-15.0), bola_alto + 150.0, 80.0, 80.0]
    for signo in (1.0, -1.0):
        sol = least_squares(residuos, x0, args=(signo,), loss='soft_l1', f_scale=5.0)
        err = np.median(np.abs(sol.fun))
        print(f'signo {signo:+.0f}: error mediano {err:.1f} px  '
              f'pitch {math.degrees(sol.x[0]):.1f} grados, h_cam {sol.x[1]:.0f} mm, '
              f'adelanto {sol.x[2]:.0f} mm, pelota {sol.x[3]:.0f} mm detrás')
        if mejor is None or err < mejor[0]:
            mejor = (err, signo, sol.x)
    err, signo, x = mejor
    camara = {'pitch_grados': math.degrees(x[0]), 'h_cam_mm': x[1], 'adelanto_mm': x[2],
              'signo': signo, 'pelota_atras_mm': x[3], 'pelota_alto_mm': bola_alto,
              'error_mediano_px': err, 'n_imagenes': len(obs), 'sesiones': args.sesiones,
              'fx': FX, 'fy': FY, 'cx': CX, 'cy': CY}
    with open(RUTA_CAMARA, 'w') as fh:
        json.dump(camara, fh, indent=2)
    print(f'Guardado {RUTA_CAMARA}')


def cargar_camara():
    with open(RUTA_CAMARA) as fh:
        c = json.load(fh)
    return c, {'pitch': math.radians(c['pitch_grados']), 'h_cam': c['h_cam_mm'],
               'adelanto': c['adelanto_mm'], 'signo': c['signo']}


def revisar(args):
    c, p = cargar_camara()
    filas = leer_capturas(args.sesiones)
    random.Random(0).shuffle(filas)
    for f in filas[:args.n]:
        img = cv2.imread(ruta_imagen(f))
        caja, vis = caja_guia(f, p)
        if caja:
            cv2.rectangle(img, (int(caja[0]), int(caja[1])), (int(caja[2]), int(caja[3])),
                          (0, 0, 255), 2)
        q = proyectar(punto_guia(f, -c['pelota_atras_mm'], 0.0, c['pelota_alto_mm']), f, p)
        if q:
            cv2.drawMarker(img, (int(q[0]), int(q[1])), (255, 0, 255), cv2.MARKER_CROSS, 18, 2)
        cv2.putText(img, f"d={float(f['d_real_m']):.2f} vis={vis:.2f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        sal = os.path.join(RUTA_SIM, f['sesion'], 'revision')
        os.makedirs(sal, exist_ok=True)
        cv2.imwrite(os.path.join(sal, f['imagen']), img)
    print(f'{min(args.n, len(filas))} imágenes en {RUTA_SIM}/<sesion>/revision/')


def borrar_pelota(img):
    """Quita la pelota verde rellenando su zona con el entorno (inpainting de Telea).

    La máscara se dilata para no dejar un halo verde en el borde.
    """
    mask = cv2.dilate(mascara_pelota(img), np.ones((7, 7), np.uint8))
    return cv2.inpaint(img, mask, 5, cv2.INPAINT_TELEA)


def dataset(args):
    _, p = cargar_camara()
    filas = leer_capturas(args.sesiones)
    X, vis, cajas, meta = [], [], [], []
    descartadas = 0
    for f in filas:
        # seguidor perdido (se salió de la calzada o del mundo): vista irreal, fuera
        if float(f['d_real_m']) > args.d_max_valida:
            descartadas += 1
            continue
        img = cv2.imread(ruta_imagen(f))
        if img is None:
            continue
        caja, frac = caja_guia(f, p)
        visible = caja is not None and frac >= VISIBLE_MIN
        img = cv2.resize(borrar_pelota(img), (RED_ANCHO, RED_ALTO), interpolation=cv2.INTER_AREA)
        X.append(img)
        vis.append(1.0 if visible else 0.0)
        cajas.append([caja[0] / ANCHO, caja[1] / ALTO, caja[2] / ANCHO, caja[3] / ALTO]
                     if visible else [0.0, 0.0, 0.0, 0.0])
        meta.append([float(f['d_real_m']), float(f['angulo_guia_grados']),
                     # detected_object "ve" al guía si su último mensaje tiene < 0,5 s
                     # (a 5 Hz, exigir un mensaje nuevo en cada tick de 0,1 s sería injusto)
                     1.0 if float(f['edad_det_s']) < 0.5 else 0.0,
                     float(f['x']) if f['x'] else -1.0, float(f['width']) if f['width'] else -1.0,
                     args.sesiones.index(f['sesion'])])
    ruta = os.path.join('p3_datos', f'dataset_{args.nombre}.npz')
    np.savez_compressed(ruta, X=np.array(X, np.uint8), visible=np.array(vis, np.float32),
                        caja=np.array(cajas, np.float32), meta=np.array(meta, np.float32),
                        columnas_meta=np.array(['d_real_m', 'angulo_guia_grados',
                                                'det_obj_visible', 'det_obj_x', 'det_obj_w',
                                                'sesion']),
                        sesiones=np.array(args.sesiones))
    print(f'{len(X)} imágenes ({int(sum(vis))} con el guía visible; {descartadas} descartadas '
          f'por d > {args.d_max_valida} m) -> {ruta}')
    ej = os.path.join(RUTA_SIM, args.sesiones[0], 'revision')
    os.makedirs(ej, exist_ok=True)
    for i in range(0, len(X), max(1, len(X) // 4)):
        im = cv2.resize(X[i], (ANCHO, ALTO), interpolation=cv2.INTER_NEAREST)
        if vis[i]:
            u0, v0, u1, v1 = (np.array(cajas[i]) * [ANCHO, ALTO, ANCHO, ALTO]).astype(int)
            cv2.rectangle(im, (u0, v0), (u1, v1), (0, 0, 255), 2)
        cv2.imwrite(os.path.join(ej, f'dataset_{i:05d}.png'), im)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('paso', choices=['calibrar', 'revisar', 'dataset'])
    ap.add_argument('--nombre', default='sim', help='nombre del .npz (paso dataset)')
    ap.add_argument('--sesiones', nargs='+', required=True)
    ap.add_argument('--n', type=int, default=12)
    ap.add_argument('--pelota-alto', type=float, default=95.0,
                    help='mm: altura fijada del centro de la pelota sobre el suelo')
    ap.add_argument('--d-max-valida', type=float, default=2.5,
                    help='m: imágenes con el guía más lejos se descartan (seguidor perdido)')
    ap.add_argument('--margen', type=float, default=15.0,
                    help='px: pelota descartada si su centro está a menos del borde')
    args = ap.parse_args()
    {'calibrar': calibrar, 'revisar': revisar, 'dataset': dataset}[args.paso](args)


if __name__ == '__main__':
    main()
