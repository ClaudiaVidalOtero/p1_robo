#!/usr/bin/env python3
"""P3 - Medición de la detección del carril frente a la verdad del terreno (sim).

Dos pasos:
  capturar  Ejecuta el entorno P3 en RoboboSim con una política (por defecto
            sac_s0 determinista + ruido en el giro, para variar la posición en
            el carril) y guarda en cada paso la imagen usada por la percepción,
            la caja del guía que dio el detector y la VERDAD del terreno: la
            posición lateral del centro del carril (rastro del guía) a varias
            distancias por delante del seguidor. La parada operativa se
            desactiva SOLO aquí, para que el seguidor no se quede quieto y
            recorra el circuito.
  comparar  Pasa p3_carril.DetectorCarril por las mismas imágenes con varias
            configuraciones del perfil (sección "carril") y, para cada una,
            calcula: % de imágenes con 0, 1 y 2 líneas, validez media, % de
            imágenes por encima de seguridad.validez_carril_min y error del
            desplazamiento y del ángulo frente a la verdad a x_ref de cada
            configuración. Guarda la tabla en CSV y la figura antes/después.

Verdad del terreno: el guía va por el centro de su carril, así que su rastro
(poses pasadas por sim/objects) es la línea central. Se pasa al marco del
seguidor (x hacia delante, y > 0 a la derecha, el mismo que p3_carril; derecha
= (cos rumbo, -sin rumbo) en el plano x-z de Unity, CAMBIOS 12) y se interpola
dónde cruza x = 0,25 ... 0,70 m. La pose del seguidor se toma justo al percibir
la imagen. Solo hay verdad a distancias menores que la del guía (el rastro
termina en él). Es información privilegiada de simulación: solo se usa para medir.

USO (desde la raíz del repo; puente con camera, object_recognition y sim):
    python3 p3_medir_carril.py capturar --sesion c1 --pasos 900
    python3 p3_medir_carril.py comparar --sesion c1 \\
        --config "actual:" \\
        --config "nuevo:x_min_m=0.33,x_ref_m=0.45,factor_una_linea=0.8"
Salida: p3_datos/sim/carril_<sesion>/{img/*.png, capturas.csv},
        p3_logs/carril_<sesion>_comparacion.csv y _detalle.csv (por imagen),
        p3_graficas/carril_<sesion>.png (paso figura; vale fuera del contenedor:
        python p3_medir_carril.py figura --sesion c1 --solo actual nuevo)
"""

import argparse
import csv
import json
import math
import os

import numpy as np

RUTA_SIM = os.path.join('p3_datos', 'sim')
X_VERDAD = [round(0.25 + 0.05 * k, 2) for k in range(10)]      # 0,25 ... 0,70 m
LAT_MAX_VERDAD_M = 0.30


def col_x(x):
    return f'lat_c_{int(round(x * 100)):03d}'


# ---------------------------------------------------------------------
# Verdad del terreno
# ---------------------------------------------------------------------

def lateral_centro(rastro_mm, seg, xs):
    """Lateral (m, > 0 derecha) del centro del carril a cada x de xs (m) en el marco del seguidor.

    rastro_mm: lista de (x, z) mm del guía (del más antiguo al más nuevo);
    seg: (x mm, z mm, rumbo grados). nan donde el rastro no llega.
    """
    sx, sz, ry = seg
    r = math.radians(ry)
    pts = np.array(rastro_mm, dtype=float) - [sx, sz]
    delante = (pts[:, 0] * math.sin(r) + pts[:, 1] * math.cos(r)) / 1000.0
    derecha = (pts[:, 0] * math.cos(r) - pts[:, 1] * math.sin(r)) / 1000.0
    salida = []
    for x in xs:
        mejor = float('nan')
        for i in range(len(pts) - 1):
            a, b = delante[i], delante[i + 1]
            if (a - x) * (b - x) <= 0 and a != b:          # el tramo cruza delante = x
                t = (x - a) / (b - a)
                y = derecha[i] + t * (derecha[i + 1] - derecha[i])
                if not math.isfinite(mejor) or abs(y) < abs(mejor):
                    mejor = y
        salida.append(mejor)
    return salida


# ---------------------------------------------------------------------
# Captura
# ---------------------------------------------------------------------

def capturar(args):
    import cv2

    from p3_entorno import RoboboP3Env

    carpeta = os.path.join(RUTA_SIM, f'carril_{args.sesion}')
    os.makedirs(os.path.join(carpeta, 'img'), exist_ok=True)
    env = RoboboP3Env(args.perfil, config_guia=args.config_guia)
    if env.p['entorno'] != 'sim':
        raise SystemExit('capturar necesita un perfil de simulación (verdad del terreno).')
    env.p['seguridad']['parada_operativa'] = False      # solo en esta medición

    ultimo = {}
    percibir_original = env._percibir

    def percibir(img):                                   # guarda lo que ve la percepción
        g, car = percibir_original(img)
        ultimo.update(img=img, g=g, car=car, seg=env.verdad.seg, rastro=list(env.verdad.rastro))
        return g, car
    env._percibir = percibir

    if args.modelo:
        from stable_baselines3 import SAC
        modelo = SAC.load(args.modelo)
    rnd = np.random.default_rng(args.semilla)
    cols = (['n', 'imagen', 'episodio', 'paso', 'guia_visible', 'guia_cu', 'guia_cv',
             'guia_ancho', 'guia_alto', 'seg_x_mm', 'seg_z_mm', 'seg_rumbo', 'd_m', 'e_m',
             'validez_perfil', 'lineas_perfil'] + [col_x(x) for x in X_VERDAD])
    ruta_csv = os.path.join(carpeta, 'capturas.csv')
    n = 0
    with open(ruta_csv, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        try:
            while n < args.pasos:
                obs, _ = env.reset()
                fin = False
                while not fin and n < args.pasos:
                    if args.modelo:
                        a = modelo.predict(obs, deterministic=True)[0]
                        a = np.clip(a + rnd.normal(0, [args.ruido_v, args.ruido_w]), -1, 1)
                    else:
                        a = env.action_space.sample()
                    obs, _, term, trunc, info = env.step(a)
                    fin = term or trunc
                    g, seg = ultimo['g'], ultimo['seg']
                    nombre = f'{n:05d}.png'
                    cv2.imwrite(os.path.join(carpeta, 'img', nombre), ultimo['img'])
                    lat = lateral_centro(ultimo['rastro'], seg, X_VERDAD)
                    w.writerow({'n': n, 'imagen': nombre, 'episodio': env._episodio,
                                'paso': env._paso, 'guia_visible': int(g['visible']),
                                'guia_cu': f'{g["cu"]:.4f}', 'guia_cv': f'{g["cv"]:.4f}',
                                'guia_ancho': f'{g["ancho"]:.4f}', 'guia_alto': f'{g["alto"]:.4f}',
                                'seg_x_mm': f'{seg[0]:.1f}', 'seg_z_mm': f'{seg[1]:.1f}',
                                'seg_rumbo': f'{seg[2]:.2f}', 'd_m': f'{info["d_m"]:.4f}',
                                'e_m': f'{info["e_m"]:.4f}',
                                'validez_perfil': f'{ultimo["car"]["validez"]:.3f}',
                                'lineas_perfil': ultimo['car']['lineas'],
                                **{col_x(x): f'{v:.4f}' for x, v in zip(X_VERDAD, lat)}})
                    n += 1
                    if n % 100 == 0:
                        print(f'  {n}/{args.pasos} imágenes')
                        fh.flush()
        finally:
            env.close()
    print(f'{n} imágenes en {carpeta}')


# ---------------------------------------------------------------------
# Comparación
# ---------------------------------------------------------------------

def leer_config(texto, perfil):
    """'nombre:clave=valor,...' -> (nombre, perfil con la sección carril modificada)."""
    from p3_carril import POR_DEFECTO
    nombre, _, resto = texto.partition(':')
    p = json.loads(json.dumps(perfil))
    for par in filter(None, resto.split(',')):
        k, _, v = par.partition('=')
        k = k.strip()
        if k not in p['carril'] and k not in POR_DEFECTO['carril']:
            raise SystemExit(f'"{k}" no es un parámetro de la sección carril')
        p['carril'][k] = int(float(v)) if isinstance(POR_DEFECTO['carril'].get(k), int) else float(v)
    return nombre.strip(), p


def verdad_en(f, x):
    """(desplazamiento_m, angulo_rad) verdaderos a x m, con el convenio de p3_carril."""
    xs = np.array(X_VERDAD)
    lat = np.array([float(f[col_x(v)]) for v in X_VERDAD])
    # cruces a más de LAT_MAX_VERDAD_M no son el carril del seguidor (rastro de otra
    # vuelta, rastro sembrado al reiniciar o seguidor muy girado): sin verdad
    ok = np.isfinite(lat) & (np.abs(lat) <= LAT_MAX_VERDAD_M)
    if ok.sum() < 2 or x < xs[ok].min() or x > xs[ok].max():
        return float('nan'), float('nan')
    y = float(np.interp(x, xs[ok], lat[ok]))
    h = 0.05
    xa, xb = max(x - h, xs[ok].min()), min(x + h, xs[ok].max())
    pend = (np.interp(xb, xs[ok], lat[ok]) - np.interp(xa, xs[ok], lat[ok])) / (xb - xa)
    return -y, float(math.atan(pend))


def comparar(args):
    import cv2

    from p3_carril import DetectorCarril

    with open(args.perfil, encoding='utf-8') as fh:     # sin p3_entorno: no hace falta ROS
        perfil = json.load(fh)
    umbral = perfil['seguridad']['validez_carril_min']
    carpeta = os.path.join(RUTA_SIM, f'carril_{args.sesion}')
    with open(os.path.join(carpeta, 'capturas.csv'), encoding='utf-8') as fh:
        filas = list(csv.DictReader(fh))
    c = perfil['camara']
    configs = [leer_config(t, perfil) for t in (args.config or ['actual:'])]
    resumen, detalle = [], []
    for nombre, p in configs:
        det = DetectorCarril(p)
        xr = p['carril']['x_ref_m']
        lin, val, e_d, e_a, pares = [], [], [], [], []
        filas_det = []
        for f in filas:
            img = cv2.imread(os.path.join(carpeta, 'img', f['imagen']))
            if img is None:
                continue
            caja = None
            if f['guia_visible'] == '1':             # la misma caja que tapó el entorno
                cu, cv_, an, al = (float(f[k]) for k in ('guia_cu', 'guia_cv', 'guia_ancho', 'guia_alto'))
                caja = ((cu - an / 2) * c['ancho'], (cv_ - al / 2) * c['alto'],
                        (cu + an / 2) * c['ancho'], (cv_ + al / 2) * c['alto'])
            r = det.detectar(img, caja)
            lin.append(r['lineas'])
            val.append(r['validez'])
            vd, va = verdad_en(f, xr)
            filas_det.append({'config': nombre, 'imagen': f['imagen'], 'lineas': r['lineas'],
                              'validez': f'{r["validez"]:.3f}',
                              'desp_medido_m': f'{r["desplazamiento_m"]:.4f}',
                              'desp_verdad_m': f'{vd:.4f}',
                              'ang_medido_rad': f'{r["angulo_rad"]:.4f}',
                              'ang_verdad_rad': f'{va:.4f}'})
            if r['validez'] >= umbral and math.isfinite(vd):
                e_d.append(r['desplazamiento_m'] - vd)
                e_a.append(r['angulo_rad'] - va)
                pares.append((vd, r['desplazamiento_m']))
        lin, val = np.array(lin), np.array(val)
        e_d, e_a = np.abs(e_d), np.degrees(np.abs(e_a))
        fila = {'config': nombre, 'x_min_m': p['carril']['x_min_m'], 'x_ref_m': xr,
                'factor_una_linea': p['carril'].get('factor_una_linea', 0.5),
                'imagenes': len(lin),
                'pct_0_lineas': round(100 * np.mean(lin == 0), 1),
                'pct_1_linea': round(100 * np.mean(lin == 1), 1),
                'pct_2_lineas': round(100 * np.mean(lin == 2), 1),
                'validez_media': round(float(val.mean()), 3),
                'pct_validas': round(100 * np.mean(val >= umbral), 1),
                'n_con_verdad': len(e_d),
                'error_desp_mediana_cm': round(100 * float(np.median(e_d)), 2) if len(e_d) else '',
                'error_desp_p90_cm': round(100 * float(np.percentile(e_d, 90)), 2) if len(e_d) else '',
                'error_ang_mediana_grados': round(float(np.median(e_a)), 2) if len(e_a) else '',
                'error_ang_p90_grados': round(float(np.percentile(e_a, 90)), 2) if len(e_a) else ''}
        resumen.append(fila)
        detalle.extend(filas_det)
        print(' | '.join(f'{k} {v}' for k, v in fila.items()))

    os.makedirs('p3_logs', exist_ok=True)
    ruta = os.path.join('p3_logs', f'carril_{args.sesion}_comparacion.csv')
    with open(ruta, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(resumen[0]))
        w.writeheader()
        w.writerows(resumen)
    ruta_det = os.path.join('p3_logs', f'carril_{args.sesion}_detalle.csv')
    with open(ruta_det, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(detalle[0]))
        w.writeheader()
        w.writerows(detalle)
    print(f'tabla: {ruta}')
    print(f'detalle por imagen: {ruta_det}')
    print('figura: python3 p3_medir_carril.py figura --sesion ' + args.sesion)


def figura(args):
    """Figura desde los registros de comparar (sin ROS ni OpenCV; vale en Windows)."""
    with open(args.perfil, encoding='utf-8') as fh:
        umbral = json.load(fh)['seguridad']['validez_carril_min']
    sesion = args.sesion
    with open(os.path.join('p3_logs', f'carril_{sesion}_comparacion.csv'), encoding='utf-8') as fh:
        resumen = list(csv.DictReader(fh))
    if args.solo:
        resumen = [r for r in resumen if r['config'] in args.solo]
    with open(os.path.join('p3_logs', f'carril_{sesion}_detalle.csv'), encoding='utf-8') as fh:
        det = list(csv.DictReader(fh))
    detalle = {}
    for r in resumen:
        fs = [f for f in det if f['config'] == r['config']]
        lin = np.array([int(f['lineas']) for f in fs])
        val = np.array([float(f['validez']) for f in fs])
        pares = np.array([(float(f['desp_verdad_m']), float(f['desp_medido_m'])) for f in fs
                          if float(f['validez']) >= umbral and math.isfinite(float(f['desp_verdad_m']))])
        detalle[r['config']] = (lin, val, pares)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    nombres = [r['config'] for r in resumen]
    colores = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac'][:len(nombres)]   # orden fijo
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    for a in ax:
        a.grid(alpha=0.25, linewidth=0.6)
        a.set_axisbelow(True)
        a.spines[['top', 'right']].set_visible(False)

    # (a) nº de líneas detectadas
    x = np.arange(3)
    ancho = 0.8 / len(nombres)
    for i, (n, col) in enumerate(zip(nombres, colores)):
        lin = detalle[n][0]
        ax[0].bar(x + (i - (len(nombres) - 1) / 2) * ancho,
                  [100 * np.mean(lin == k) for k in range(3)], ancho, color=col, label=n)
    ax[0].set_xticks(x, ['0 líneas', '1 línea', '2 líneas'])
    ax[0].set_ylabel('Imágenes (%)')
    ax[0].set_title('(a) Líneas del carril detectadas')
    ax[0].legend(title='Configuración')

    # (b) distribución de la validez
    bins = np.linspace(0, 1, 21)
    for n, col in zip(nombres, colores):
        ax[1].hist(detalle[n][1], bins=bins, histtype='step', linewidth=2, color=col,
                   weights=np.full(len(detalle[n][1]), 100 / len(detalle[n][1])), label=n)
    ax[1].axvline(umbral, color='#404040', linestyle='--', label=f'umbral parada ({umbral})')
    ax[1].set_xlabel('Validez del carril (adimensional, 0-1)')
    ax[1].set_ylabel('Imágenes (%)')
    ax[1].set_title('(b) Distribución de la validez')
    ax[1].legend()

    # (c) desplazamiento medido frente a verdad
    lim = 0.2
    for n, col in zip(nombres, colores):
        pares = detalle[n][2]
        if len(pares):
            ax[2].scatter(100 * pares[:, 0], 100 * pares[:, 1], s=6, alpha=0.4, color=col, label=n)
    ax[2].plot([-100 * lim, 100 * lim], [-100 * lim, 100 * lim], color='black', linewidth=1,
               label='medido = verdad')
    ax[2].set_xlim(-100 * lim, 100 * lim)
    ax[2].set_ylim(-100 * lim, 100 * lim)
    ax[2].set_xlabel('Desplazamiento verdadero a x_ref (cm)')
    ax[2].set_ylabel('Desplazamiento medido a x_ref (cm)')
    ax[2].set_title('(c) Desplazamiento (solo imágenes válidas)')
    ax[2].legend(markerscale=3)

    fig.suptitle(f'Detección del carril en simulación: configuraciones comparadas (sesión {sesion}, '
                 f'{resumen[0]["imagenes"]} imágenes; umbral = seguridad.validez_carril_min)')
    fig.tight_layout()
    os.makedirs('p3_graficas', exist_ok=True)
    ruta = os.path.join('p3_graficas', f'carril_{sesion}.png')
    fig.savefig(ruta, dpi=130)
    print(f'figura: {ruta}')


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='modo', required=True)
    a = sub.add_parser('capturar')
    a.add_argument('--perfil', default='perfil_sim.json')
    a.add_argument('--sesion', required=True)
    a.add_argument('--pasos', type=int, default=900)
    a.add_argument('--modelo', default='p3_modelos/politica_sac_s0.zip',
                   help='política SAC ("" = acciones aleatorias)')
    a.add_argument('--ruido-v', type=float, default=0.2, help='desviación del ruido en a0 (adim.)')
    a.add_argument('--ruido-w', type=float, default=0.4, help='desviación del ruido en a1 (adim.)')
    a.add_argument('--semilla', type=int, default=0)
    a.add_argument('--config-guia', default='C4')
    b = sub.add_parser('comparar')
    b.add_argument('--perfil', default='perfil_sim.json')
    b.add_argument('--sesion', required=True)
    b.add_argument('--config', action='append',
                   help='"nombre:clave=valor,..." sobre la sección carril (repetible)')
    c = sub.add_parser('figura')
    c.add_argument('--perfil', default='perfil_sim.json')
    c.add_argument('--sesion', required=True)
    c.add_argument('--solo', nargs='+', help='configuraciones a dibujar (por defecto, todas)')
    args = ap.parse_args()
    {'capturar': capturar, 'comparar': comparar, 'figura': figura}[args.modo](args)


if __name__ == '__main__':
    main()
