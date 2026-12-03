"""P3 - Figuras de la memoria, generadas desde los registros (sin ROS).

Reglas del enunciado: ejes con magnitud y unidad, título, leyenda y figura
generada con código propio desde los CSV/JSON (nada de capturas).

Figuras (p3_graficas/):
  calib_tasa_deteccion.png   detected_object: detecciones por segundo frente a la
                             distancia real al guía (calibración siguiendo al guía).
  calib_ancho_distancia.png  detected_object: ancho de la caja frente a la
                             distancia real, con el ajuste ancho = k / d.
  detector_recall.png        Fracción de imágenes con el guía visible en las que
                             se detecta, por distancia: detector propio frente a
                             detected_object (mismas imágenes de validación).
  detector_entrenamiento.png Pérdida y F1 de validación por época del detector.
  aprendizaje_<etiqueta>.png Curva de aprendizaje de SAC (monitor de SB3): recompensa
                             y duración por episodio frente a los pasos de step()
                             (serie cruda tenue + media móvil) y fracción de
                             episodios por desenlace; referencia: política aleatoria.

USO:
    python3 p3_graficas.py --calib p3_logs/calib_guia_sim_20261202_160014.csv
    python3 p3_graficas.py --aprendizaje sac_s0 --aleatorio p3_logs/pasos_aleatorio_s0.csv
"""

import argparse
import csv
import json
import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402

RUTA = 'p3_graficas'
AZUL, NARANJA = '#257de0', '#f47230'      # paleta categórica de referencia (slots 1 y 2)
GRIS, TINTA = '#9c9c9c', '#2b2b2b'

plt.rcParams.update({
    'font.size': 10, 'axes.titlesize': 11, 'axes.edgecolor': GRIS,
    'axes.labelcolor': TINTA, 'xtick.color': TINTA, 'ytick.color': TINTA,
    'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.6,
    'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 150,
})


def leer(ruta):
    with open(ruta) as fh:
        return list(csv.DictReader(fh))


def tasa_deteccion(filas, salida):
    """Detecciones nuevas por segundo en tramos de 0,1 m de distancia real."""
    filas = [f for f in filas if int(f['fase']) >= 0]
    d = np.array([float(f['d_real_m']) for f in filas])
    n = np.array([int(f['n_det_tick']) for f in filas])
    t = np.array([float(f['t_s']) for f in filas])
    dt = np.median(np.diff(t))
    bordes = np.arange(0.15, 1.25, 0.1)
    centros, tasas, ticks = [], [], []
    for a, b in zip(bordes[:-1], bordes[1:]):
        sel = (d >= a) & (d < b)
        if sel.sum() >= 10:
            centros.append((a + b) / 2)
            tasas.append(n[sel].sum() / (sel.sum() * dt))
            ticks.append(int(sel.sum()))
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    ax.bar(centros, tasas, width=0.08, color=AZUL, label='detected_object (sim)')
    ax.axhline(5.0, color=GRIS, lw=1, ls='--', label='máximo del puente (5 Hz)')
    for c, v, k in zip(centros, tasas, ticks):
        ax.text(c, v + 0.1, f'{v:.1f}', ha='center', va='bottom', fontsize=8, color=TINTA)
    ax.set_xlabel('Distancia real entre centros (m)')
    ax.set_ylabel('Detecciones nuevas (1/s)')
    ax.set_title('Tasa de detección de detected_object según la distancia al guía')
    ax.set_ylim(0, 6)
    ax.legend(loc='upper left', frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(RUTA, salida))
    plt.close(fig)


def ancho_distancia(filas, salida):
    det = [f for f in filas if int(f['fase']) >= 0 and f['label']]
    d = np.array([float(f['d_real_m']) for f in det])
    w = np.array([float(f['width']) for f in det])
    k = np.median(w * d)
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    ax.scatter(d, w, s=14, color=AZUL, alpha=0.6, linewidths=0, label='detecciones')
    xs = np.linspace(max(0.15, d.min()), d.max(), 100)
    ax.plot(xs, k / xs, color=NARANJA, lw=2, label=f'ajuste ancho = {k:.0f} / d')
    ax.set_xlabel('Distancia real entre centros (m)')
    ax.set_ylabel('Ancho de la caja (px, imagen 480 px)')
    ax.set_title('Tamaño aparente del guía según detected_object')
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(RUTA, salida))
    plt.close(fig)


def detector_recall(info, salida):
    tr = info['metricas_validacion']['por_distancia']
    d = np.array([t['d_m'] for t in tr])
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.bar(d - 0.021, [t['recall_propio'] for t in tr], width=0.04, color=AZUL,
           label='detector propio (CNN, sin pelota)')
    ax.bar(d + 0.021, [t['recall_detected_object'] for t in tr], width=0.04, color=NARANJA,
           label='detected_object (último mensaje < 0,5 s)')
    for x, t in zip(d, tr):          # nº de imágenes de cada tramo, bajo el eje
        ax.text(x, -0.13, f'n={t["n"]}', ha='center', va='top', fontsize=7, color=GRIS)
    ax.set_xlabel('Distancia real entre centros (m)', labelpad=14)
    ax.set_ylabel('Fracción con guía detectado')
    ax.set_title('Detección del guía en validación (sesión s2)')
    ax.set_ylim(0, 1.05)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.07), ncol=2, frameon=False,
              fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(RUTA, salida))
    plt.close(fig)


def detector_entrenamiento(filas, salida):
    ep = [int(f['epoca']) for f in filas]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 3.0))
    a1.plot(ep, [float(f['perdida_entrenamiento']) for f in filas], color=AZUL, lw=2,
            label='entrenamiento')
    a1.set_xlabel('Época')
    a1.set_ylabel('Pérdida (adimensional)')
    a1.set_title('Pérdida de entrenamiento')
    a1.legend(frameon=False)
    a2.plot(ep, [float(f['f1']) for f in filas], color=NARANJA, lw=2, label='F1 validación')
    a2.set_xlabel('Época')
    a2.set_ylabel('F1 de visibilidad (0-1)')
    a2.set_title('Detección en validación')
    a2.set_ylim(0, 1.02)
    a2.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(RUTA, salida))
    plt.close(fig)


COLOR_DESENLACE = {'completado': '#2a9d5c', 'colision': '#c03b3b',
                   'fuera_calzada': AZUL, 'perdido': NARANJA}
NOMBRE_DESENLACE = {'completado': 'completado (300 pasos)', 'colision': 'colisión',
                    'fuera_calzada': 'fuera de la calzada', 'perdido': 'guía perdido'}


def media_movil(x, v):
    """Media de los últimos v valores (ventana creciente al principio)."""
    c = np.cumsum(np.insert(np.asarray(x, float), 0, 0.0))
    i = np.arange(1, len(x) + 1)
    return (c[i] - c[np.maximum(i - v, 0)]) / np.minimum(i, v)


def episodios_registro(ruta):
    """Recompensa total y longitud de cada episodio de un registro por paso del entorno."""
    ep = {}
    for f in leer(ruta):
        r, n = ep.get(f['episodio'], (0.0, 0))
        ep[f['episodio']] = (r + float(f['r']), n + 1)
    return np.array([v[0] for v in ep.values()]), np.array([v[1] for v in ep.values()])


def aprendizaje(etiqueta, ruta_aleatorio, salida, ventana=20):
    with open(os.path.join('p3_logs', f'monitor_{etiqueta}.monitor.csv')) as fh:
        fh.readline()                                     # línea JSON de cabecera de SB3
        filas = list(csv.DictReader(fh))
    r = np.array([float(f['r']) for f in filas])
    lon = np.array([int(f['l']) for f in filas])
    des = [f['desenlace'] for f in filas]
    x = np.cumsum(lon)                                    # pasos de step() al acabar cada episodio
    ra, la = episodios_registro(ruta_aleatorio) if ruta_aleatorio else (None, None)

    fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(7.0, 7.8), sharex=True)
    a1.plot(x, r, color=AZUL, lw=0.8, alpha=0.3, label='episodio')
    a1.plot(x, media_movil(r, ventana), color=AZUL, lw=2, label=f'media móvil ({ventana} ep.)')
    if ra is not None:
        a1.axhline(ra.mean(), color=GRIS, ls='--', lw=1.2,
                   label=f'política aleatoria (media de {len(ra)} ep.)')
    a1.set_ylabel('Recompensa del episodio\n(adimensional)')
    a1.set_title(f'Curva de aprendizaje de SAC en C4 (semilla 0, {x[-1]} pasos, {len(r)} episodios)')
    a1.legend(frameon=False, fontsize=8, loc='lower right')

    a2.plot(x, lon, color=NARANJA, lw=0.8, alpha=0.3, label='episodio')
    a2.plot(x, media_movil(lon, ventana), color=NARANJA, lw=2, label=f'media móvil ({ventana} ep.)')
    if la is not None:
        a2.axhline(la.mean(), color=GRIS, ls='--', lw=1.2, label='política aleatoria')
    a2.set_ylabel('Duración del episodio\n(pasos de step())')
    a2.set_title('Duración por episodio (máximo 300 pasos)')
    a2.legend(frameon=False, fontsize=8, loc='upper left')

    base = np.zeros(len(r))
    for d in ['completado', 'colision', 'fuera_calzada', 'perdido']:
        frac = media_movil([1.0 if v == d else 0.0 for v in des], ventana)
        a3.fill_between(x, base, base + frac, color=COLOR_DESENLACE[d], alpha=0.85, lw=0,
                        label=NOMBRE_DESENLACE[d])
        base = base + frac
    a3.set_ylim(0, 1)
    a3.set_ylabel(f'Fracción de episodios\n(últimos {ventana})')
    a3.set_xlabel('Pasos de step() acumulados')
    a3.set_title('Causa de fin del episodio')
    a3.legend(frameon=False, fontsize=8, ncol=4, loc='upper center', bbox_to_anchor=(0.5, -0.3))
    fig.tight_layout()
    fig.savefig(os.path.join(RUTA, salida))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--calib', help='CSV de p3_calibrar_guia.py')
    ap.add_argument('--detector', default=os.path.join('p3_modelos', 'detector_guia.json'))
    ap.add_argument('--aprendizaje', nargs='*', default=[], help='etiquetas de monitor_<etiqueta>')
    ap.add_argument('--aleatorio', help='registro por paso de la política aleatoria (referencia)')
    ap.add_argument('--ventana', type=int, default=20, help='episodios de la media móvil')
    args = ap.parse_args()
    os.makedirs(RUTA, exist_ok=True)
    if args.calib:
        filas = leer(args.calib)
        tasa_deteccion(filas, 'calib_tasa_deteccion.png')
        ancho_distancia(filas, 'calib_ancho_distancia.png')
    if os.path.exists(args.detector):
        with open(args.detector) as fh:
            detector_recall(json.load(fh), 'detector_recall.png')
    ruta_ent = os.path.join('p3_logs', 'detector_entrenamiento.csv')
    if os.path.exists(ruta_ent):
        detector_entrenamiento(leer(ruta_ent), 'detector_entrenamiento.png')
    for et in args.aprendizaje:
        aprendizaje(et, args.aleatorio, f'aprendizaje_{et}.png', args.ventana)
    print(f'Figuras en {RUTA}/')


if __name__ == '__main__':
    main()
