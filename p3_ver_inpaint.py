#!/usr/bin/env python3
"""P3 - Comprobación visual del borrado de la pelota verde (inpainting).

Para cada imagen guarda una tira con tres paneles: original | zona que se
rellena (en rojo) | resultado de p3_etiquetar.borrar_pelota, y, si hay verde,
una ampliación x3 de esa zona antes/después. Sirve para revisar qué ve el
detector del guía en simulación (perfil guia.borrar_pelota = true) y para
detectar verde que NO es la pelota (p. ej. el césped de Follow City, que la
máscara por color también borra; CAMBIOS 25).

La máscara y el relleno son exactamente los de p3_etiquetar.borrar_pelota
(rango HSV VERDE_BAJO-VERDE_ALTO, dilatación 7x7 px, inpainting de Telea de
radio 5 px); aquí solo se dibujan.

USO (desde la raíz del repo, dentro del contenedor):
    python3 p3_ver_inpaint.py p3_logs/calib_guia_tilt105_20261202_153110/l+0.05_d0.65.png
    python3 p3_ver_inpaint.py p3_logs/calib_guia_tilt105_*/*.png --salida p3_logs/inpaint
Salida: <salida>/<nombre>_inpaint.png y <nombre>_inpaint_zoom.png, y por
consola los píxeles borrados de cada imagen (y su % sobre la imagen).
"""

import argparse
import os

import cv2
import numpy as np

from p3_etiquetar import borrar_pelota, mascara_pelota

ROJO = (0, 0, 255)          # BGR
AMARILLO = (0, 255, 255)
MARGEN_ZOOM_PX = 40         # px alrededor de la zona borrada en la ampliación
FACTOR_ZOOM = 3


def comparar(img):
    """(tira original | máscara | inpaint, ampliación o None, píxeles borrados)."""
    # misma máscara dilatada que usa borrar_pelota (ver p3_etiquetar.py)
    mask = cv2.dilate(mascara_pelota(img), np.ones((7, 7), np.uint8))
    out = borrar_pelota(img)
    marcada = img.copy()
    marcada[mask > 0] = ROJO
    tira = np.hstack([img, marcada, out])
    for i, texto in enumerate(['original', 'zona borrada (rojo)', 'inpaint']):
        cv2.putText(tira, texto, (10 + i * img.shape[1], 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, AMARILLO, 2)

    ys, xs = np.nonzero(mask)
    zoom = None
    if len(xs):
        x0, x1 = max(xs.min() - MARGEN_ZOOM_PX, 0), xs.max() + MARGEN_ZOOM_PX
        y0, y1 = max(ys.min() - MARGEN_ZOOM_PX, 0), ys.max() + MARGEN_ZOOM_PX
        zoom = np.hstack([img[y0:y1, x0:x1], out[y0:y1, x0:x1]])
        zoom = cv2.resize(zoom, None, fx=FACTOR_ZOOM, fy=FACTOR_ZOOM,
                          interpolation=cv2.INTER_NEAREST)
    return tira, zoom, int((mask > 0).sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('imagenes', nargs='+', help='imágenes BGR de la cámara (png/jpg)')
    ap.add_argument('--salida', default=os.path.join('p3_logs', 'inpaint'),
                    help='carpeta de salida (se crea si no existe)')
    args = ap.parse_args()

    os.makedirs(args.salida, exist_ok=True)
    for ruta in args.imagenes:
        img = cv2.imread(ruta)
        if img is None:
            print(f'{ruta}: no se puede leer')
            continue
        tira, zoom, n = comparar(img)
        base = os.path.join(args.salida, os.path.splitext(os.path.basename(ruta))[0])
        cv2.imwrite(base + '_inpaint.png', tira)
        if zoom is not None:
            cv2.imwrite(base + '_inpaint_zoom.png', zoom)
        print(f'{ruta}: {n} px borrados ({100 * n / (img.shape[0] * img.shape[1]):.2f} %)')


if __name__ == '__main__':
    main()
