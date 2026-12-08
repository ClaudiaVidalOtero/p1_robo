"""P3 - Detección y redescripción del carril desde camera/image_raw (OpenCV).

Por qué visión tradicional y no una red: las líneas del carril son blancas sobre
asfalto oscuro, con geometría conocida (discontinua central y continua de borde);
con el modelo de cámara se pueden medir en METROS, el cálculo es determinista y
barato (unos pocos ms por imagen) y, para pasar al robot real, basta con cambiar
los parámetros de cámara y los umbrales en el perfil, sin reentrenar nada.

Pasos:
  1. Espejo: la imagen del simulador sale volteada en horizontal (CAMBIOS 15); si
     el perfil lo indica, se voltea para trabajar con la geometría real.
  2. Máscara de blanco en HSV (saturación baja, valor alto), sin la caja del guía
     si se pasa (el guía es blanco y taparía o imitaría una línea).
  3. Vista de pájaro: homografía suelo <-> imagen calculada con el modelo de
     cámara (fx, fy, cx, cy, inclinación, altura y adelanto de la cámara). Cada
     píxel de la vista cenital mide RES m; el robot está abajo, en el centro.
  4. Líneas: histograma de columnas en la franja cercana -> línea más cercana a
     cada lado del eje del robot; ventanas deslizantes hacia delante; ajuste de
     una parábola lateral = a + b*x + c*x^2 (x = distancia hacia delante).
  5. Redescripción explícita (en el marco del robot, x hacia delante, y > 0 a la
     derecha):
       desplazamiento_m  posición del robot respecto al centro del carril a
                         x = X_REF (> 0: el robot está a la derecha del centro)
       angulo_rad        ángulo del carril respecto al eje del robot en X_REF
                         (> 0: el carril gira hacia la derecha)
       curvatura_1m      2c de la parábola del centro del carril
       validez           0-1: fracción de ventanas con línea, si están las dos
                         líneas y si el ancho medido se parece al esperado.
     Si solo se ve una línea, el centro se deduce con el ancho esperado del
     carril y la validez se multiplica por factor_una_linea (perfil; 0,5 hasta
     CAMBIOS 26).

USO (sin ROS, sobre imágenes guardadas, para depurar y calibrar):
    python3 p3_carril.py --perfil perfil_sim.json --imagenes p3_datos/sim/s1/img --n 20
Escribe imágenes de depuración en p3_datos/carril_debug/.
"""

import argparse
import glob
import json
import math
import os
import random
import time

import cv2
import numpy as np

# Valores por defecto (sim). En ejecución salen del perfil (sección "carril" y
# "camara"); todas las distancias en metros, ángulos en grados, píxeles en px.
POR_DEFECTO = {
    'camara': {'fx': 384.0, 'fy': 384.0, 'cx': 240.0, 'cy': 320.0, 'ancho': 480, 'alto': 640,
               'pitch_grados': -19.2, 'altura_m': 0.330, 'adelanto_m': -0.039, 'espejo': True},
    'carril': {
        'x_min_m': 0.12, 'x_max_m': 0.90,        # zona de suelo analizada, hacia delante
        'y_max_m': 0.45,                          # ± lateral
        'resolucion_m': 0.005,                    # m por píxel de la vista cenital
        'hsv_s_max': 60, 'hsv_v_min': 170,        # blanco: poca saturación, mucho brillo
        'ancho_esperado_m': 0.30,                 # se calibra con calibrar_ancho()
        'x_ref_m': 0.30,                          # distancia a la que se dan las medidas
        'ventanas': 12, 'margen_ventana_m': 0.04, 'pixeles_min_ventana': 6,
        'busqueda_max_m': 0.35,                   # línea más cercana a cada lado, hasta aquí
        'factor_una_linea': 0.5,                  # validez con una sola línea = factor x fracción
    },
}


class DetectorCarril:
    def __init__(self, perfil=None):
        perfil = perfil or {}
        self.cam = {**POR_DEFECTO['camara'], **perfil.get('camara', {})}
        self.p = {**POR_DEFECTO['carril'], **perfil.get('carril', {})}
        p = self.p
        self.w_top = int(round(2 * p['y_max_m'] / p['resolucion_m']))
        self.h_top = int(round((p['x_max_m'] - p['x_min_m']) / p['resolucion_m']))
        self.H = self._homografia()

    # ---------------- geometría ----------------

    def suelo_a_imagen(self, x, y):
        """Punto del suelo (x delante, y derecha, m, desde el centro del robot) -> (u, v) px.

        Imagen ya corregida de espejo. Mismo modelo que p3_etiquetar.py.
        """
        c = self.cam
        delante = x - c['adelanto_m']
        arriba = -c['altura_m']
        th = math.radians(c['pitch_grados'])
        zc = delante * math.cos(th) - arriba * math.sin(th)
        yc = delante * math.sin(th) - arriba * math.cos(th)
        return c['cx'] + c['fx'] * y / zc, c['cy'] + c['fy'] * yc / zc

    def top_a_suelo(self, col, fila):
        """Píxel de la vista cenital -> (x, y) en m. Fila 0 = x_max (arriba)."""
        p = self.p
        return (p['x_max_m'] - (fila + 0.5) * p['resolucion_m'],
                -p['y_max_m'] + (col + 0.5) * p['resolucion_m'])

    def _homografia(self):
        esquinas_top = [(0, 0), (self.w_top - 1, 0), (self.w_top - 1, self.h_top - 1),
                        (0, self.h_top - 1)]
        img = [self.suelo_a_imagen(*self.top_a_suelo(c, f)) for c, f in esquinas_top]
        return cv2.getPerspectiveTransform(np.float32(img), np.float32(esquinas_top))

    # ---------------- detección ----------------

    def mascara(self, img, caja_guia=None):
        if self.cam['espejo']:
            img = cv2.flip(img, 1)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        m = cv2.inRange(hsv, (0, 0, self.p['hsv_v_min']), (180, self.p['hsv_s_max'], 255))
        if caja_guia is not None:     # (u0, v0, u1, v1) en la imagen SIN corregir
            u0, v0, u1, v1 = [int(round(t)) for t in caja_guia]
            if self.cam['espejo']:
                u0, u1 = self.cam['ancho'] - u1, self.cam['ancho'] - u0
            m[max(v0, 0):max(v1, 0), max(u0, 0):max(u1, 0)] = 0
        return img, m

    def detectar(self, img, caja_guia=None):
        """Devuelve dict con desplazamiento_m, angulo_rad, curvatura_1m, validez y detalle."""
        p = self.p
        img_c, m = self.mascara(img, caja_guia)
        top = cv2.warpPerspective(m, self.H, (self.w_top, self.h_top), flags=cv2.INTER_NEAREST)
        # posición lateral (columna) del eje del robot
        col0 = self.w_top / 2
        # 1) columnas de partida: histograma del tercio inferior (lo más cercano)
        hist = top[2 * self.h_top // 3:, :].sum(axis=0).astype(float)
        hist = np.convolve(hist, np.ones(5) / 5, mode='same')
        busq = int(p['busqueda_max_m'] / p['resolucion_m'])
        lineas = {}
        for lado, rango in (('izq', range(int(col0) - 1, max(int(col0) - busq, 0), -1)),
                            ('der', range(int(col0), min(int(col0) + busq, self.w_top)))):
            umbral = 255 * 3
            for c in rango:            # el pico más cercano al eje por ese lado
                if hist[c] > umbral and hist[c] >= hist[max(c - 1, 0)] and \
                        hist[c] >= hist[min(c + 1, self.w_top - 1)]:
                    lineas[lado] = self._seguir_linea(top, c)
                    break
        # 2) ajuste de cada línea y centro del carril
        ajustes = {}
        for lado, pts in lineas.items():
            if pts is not None and len(pts[0]) >= 3:
                xs, ys, frac = pts
                coef = np.polyfit(xs, ys, 2 if len(xs) >= 5 else 1)
                if len(coef) == 2:
                    coef = np.r_[0.0, coef]
                ajustes[lado] = (coef, frac)
        res = {'desplazamiento_m': 0.0, 'angulo_rad': 0.0, 'curvatura_1m': 0.0, 'validez': 0.0,
               'lineas': len(ajustes), 'ancho_m': float('nan')}
        if not ajustes:
            res['_debug'] = (img_c, top, ajustes)
            return res
        xr = p['x_ref_m']
        val = lambda c, x: c[0] * x * x + c[1] * x + c[2]           # noqa: E731
        der = lambda c, x: 2 * c[0] * x + c[1]                       # noqa: E731
        media = p['ancho_esperado_m'] / 2
        if len(ajustes) == 2:
            ci, cd = ajustes['izq'][0], ajustes['der'][0]
            centro = (ci + cd) / 2
            ancho = val(cd, xr) - val(ci, xr)
            res['ancho_m'] = float(ancho)
            calidad_ancho = max(0.0, 1.0 - abs(ancho - p['ancho_esperado_m']) / (0.5 * p['ancho_esperado_m']))
            frac = (ajustes['izq'][1] + ajustes['der'][1]) / 2
            res['validez'] = float(frac * calidad_ancho)
        else:
            lado, (c, frac) = next(iter(ajustes.items()))
            centro = c + np.array([0, 0, media if lado == 'izq' else -media])
            res['validez'] = float(p['factor_una_linea'] * frac)     # una sola línea: menos fiable
        res['desplazamiento_m'] = float(-val(centro, xr))              # robot respecto al centro
        res['angulo_rad'] = float(math.atan(der(centro, xr)))
        res['curvatura_1m'] = float(2 * centro[0])
        res['_debug'] = (img_c, top, ajustes)
        return res

    def _seguir_linea(self, top, col):
        """Ventanas deslizantes hacia delante desde la columna col; devuelve (x, y, frac)."""
        p = self.p
        alto_v = self.h_top // p['ventanas']
        margen = int(p['margen_ventana_m'] / p['resolucion_m'])
        xs, ys, llenas = [], [], 0
        c = col
        for k in range(p['ventanas']):
            f1 = self.h_top - k * alto_v
            f0 = f1 - alto_v
            c0, c1 = max(int(c) - margen, 0), min(int(c) + margen, self.w_top)
            filas, cols = np.nonzero(top[f0:f1, c0:c1])
            if len(cols) >= p['pixeles_min_ventana']:
                llenas += 1
                c = c0 + cols.mean()
                x, y = self.top_a_suelo(c, f0 + filas.mean())
                xs.append(x)
                ys.append(y)
        if not xs:
            return None
        return np.array(xs), np.array(ys), llenas / p['ventanas']

    def dibujar(self, res):
        """Imagen de depuración: cámara corregida + vista cenital con las líneas."""
        img_c, top, ajustes = res['_debug']
        vista = cv2.cvtColor(top, cv2.COLOR_GRAY2BGR)
        for lado, (coef, _) in ajustes.items():
            for x in np.linspace(self.p['x_min_m'], self.p['x_max_m'], 30):
                y = coef[0] * x * x + coef[1] * x + coef[2]
                col = (y + self.p['y_max_m']) / self.p['resolucion_m']
                fila = (self.p['x_max_m'] - x) / self.p['resolucion_m']
                cv2.circle(vista, (int(col), int(fila)), 1,
                           (0, 0, 255) if lado == 'izq' else (255, 0, 0), -1)
                u, v = self.suelo_a_imagen(x, y)
                cv2.circle(img_c, (int(u), int(v)), 3,
                           (0, 0, 255) if lado == 'izq' else (255, 0, 0), -1)
        cv2.line(vista, (self.w_top // 2, 0), (self.w_top // 2, self.h_top), (0, 255, 0), 1)
        vista = cv2.resize(vista, (int(vista.shape[1] * img_c.shape[0] / vista.shape[0]),
                                   img_c.shape[0]), interpolation=cv2.INTER_NEAREST)
        txt = (f"desp {res['desplazamiento_m']:+.3f} m  ang {math.degrees(res['angulo_rad']):+.1f}"
               f"  val {res['validez']:.2f}  ancho {res['ancho_m']:.3f}")
        cv2.putText(img_c, txt, (5, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)
        return np.hstack([img_c, vista])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--perfil', help='JSON con secciones camara y carril (si no, valores de sim)')
    ap.add_argument('--imagenes', required=True, help='carpeta con .png')
    ap.add_argument('--n', type=int, default=12)
    args = ap.parse_args()
    perfil = {}
    if args.perfil:
        with open(args.perfil) as fh:
            perfil = json.load(fh)
    det = DetectorCarril(perfil)
    ficheros = sorted(glob.glob(os.path.join(args.imagenes, '*.png')))
    random.Random(0).shuffle(ficheros)
    sal = os.path.join('p3_datos', 'carril_debug')
    os.makedirs(sal, exist_ok=True)
    tiempos, anchos = [], []
    for f in ficheros[:args.n]:
        img = cv2.imread(f)
        t0 = time.time()
        res = det.detectar(img)
        tiempos.append(time.time() - t0)
        if res['lineas'] == 2:
            anchos.append(res['ancho_m'])
        cv2.imwrite(os.path.join(sal, os.path.basename(f)), det.dibujar(res))
        print(f"{os.path.basename(f)}  líneas {res['lineas']}  desp {res['desplazamiento_m']:+.3f} m  "
              f"ang {math.degrees(res['angulo_rad']):+5.1f} grados  val {res['validez']:.2f}  "
              f"ancho {res['ancho_m']:.3f} m")
    print(f'\n{1000 * np.median(tiempos):.1f} ms/imagen; ancho medido (2 líneas): mediana '
          f'{np.median(anchos) if anchos else float("nan"):.3f} m en {len(anchos)} imágenes')


if __name__ == '__main__':
    main()
