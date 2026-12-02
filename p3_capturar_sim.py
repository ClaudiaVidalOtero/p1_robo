"""P3 - Captura de imágenes en RoboboSim con verdad del terreno (detector propio).

El seguidor sigue al guía por su rastro con el controlador de calibración
(p3_calibrar_guia.seguir, que usa la pose real: solo simulación) pasando por
separaciones y desplazamientos laterales ALEATORIOS. Si se atasca en el
escenario, se recoloca detrás del guía y sigue (columna recolocaciones). Cada imagen nueva de
camera/image_raw se guarda con la pose del guía y del seguidor de ese instante
y con la salida de detected_object, para:
  1. calibrar la cámara usando la pelota verde como referencia (p3_etiquetar.py),
  2. etiquetar automáticamente la caja del guía proyectando su posición real,
  3. borrar la pelota de las imágenes y entrenar el detector propio sin ella,
  4. comparar el detector propio con detected_object en las mismas imágenes.

La información privilegiada (poses) solo se usa para generar etiquetas en
simulación; nunca entra en la observación de la política.

USO (Follow City; puente con modules:="['object_recognition','camera','sim']"):
    python3 p3_capturar_sim.py --sesion s1 --duracion 300 --semilla 1
Salida: p3_datos/sim/<sesion>/img/NNNNN.png y p3_datos/sim/<sesion>/capturas.csv
"""

import argparse
import csv
import os
import random
import time

import cv2
import numpy as np
import rclpy

from p3_calibrar_guia import Ros, Simulador, colocar_detras, seguir


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ip', default='host.docker.internal')
    ap.add_argument('--sesion', required=True)
    ap.add_argument('--duracion', type=float, default=300.0, help='s de captura')
    ap.add_argument('--semilla', type=int, default=0)
    ap.add_argument('--d-min', type=float, default=0.20, help='m')
    ap.add_argument('--d-max', type=float, default=1.40, help='m')
    ap.add_argument('--lat-max', type=float, default=0.04,
                    help='m (±); con 0,08 el seguidor rozaba el borde y se atascaba')
    ap.add_argument('--fase', type=float, default=5.0, help='s por objetivo')
    ap.add_argument('--tilt', type=float, default=105.0, help='grados (el del perfil)')
    ap.add_argument('--escala-v', type=float, default=2.0,
                    help='v real / v pedida en sim (CAMBIOS 12)')
    ap.add_argument('--escala-w', type=float, default=1.9, help='w real / w pedida en sim')
    args = ap.parse_args()
    # parámetros del controlador de seguimiento (los de p3_calibrar_guia)
    args.enganche, args.tick, args.adelanto = 6.0, 0.1, 0.15
    args.kd, args.kw, args.v_max, args.w_max, args.tolerancia = 1.5, 2.0, 0.35, 1.5, 0.05
    args.silencioso = True

    rnd = random.Random(args.semilla)
    n_fases = int(args.duracion / args.fase)
    args.pares = [(round(rnd.uniform(args.d_min, args.d_max), 3),
                   round(rnd.uniform(-args.lat_max, args.lat_max), 3)) for _ in range(n_fases)]
    args.objetivos = [args.pares[0][0]]

    carpeta = os.path.join('p3_datos', 'sim', args.sesion)
    os.makedirs(os.path.join(carpeta, 'img'), exist_ok=True)
    sim = Simulador(args.ip)
    rclpy.init()
    ros = Ros()
    fh = open(os.path.join(carpeta, 'capturas.csv'), 'w', newline='')
    escritor = None
    estado = {'n_img_guardada': 0, 'i': 0}

    def al_tick(fila, g, s):
        """Guarda la imagen si es nueva, con la verdad del terreno de este tick."""
        nonlocal escritor
        if fila['fase'] < 0 or ros.img is None or ros.n_img == estado['n_img_guardada']:
            return
        estado['n_img_guardada'] = ros.n_img
        m = ros.img
        img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)
        nombre = f'{estado["i"]:05d}.png'
        cv2.imwrite(os.path.join(carpeta, 'img', nombre), img)
        estado['i'] += 1
        reg = {'imagen': nombre, 't_img_s': round(ros.t_img, 3), **fila,
               'g_x': g[0], 'g_y': g[1], 'g_z': g[2], 'g_rumbo': g[3],
               's_x': s[0], 's_y': s[1], 's_z': s[2], 's_rumbo': s[3]}
        if escritor is None:
            escritor = csv.DictWriter(fh, fieldnames=list(reg))
            escritor.writeheader()
        escritor.writerow(reg)

    try:
        ros.parar()
        ros.mover_tilt(args.tilt)
        t0 = time.time()
        seguir(sim, ros, args, args.escala_v, args.escala_w, carpeta, al_tick)
        print(f'{estado["i"]} imágenes en {time.time() - t0:.0f} s -> {carpeta}/')
    finally:
        fh.close()
        ros.parar()
        ros.destroy_node()
        rclpy.shutdown()
        sim.cerrar()


if __name__ == '__main__':
    main()
