#!/usr/bin/env python3
"""Figuras y tablas de la memoria, generadas a partir de los registros.

Dos pasos:

  calibrar  (necesita torch y opencv, no ROS) Pasa el detector del guía y el de
            carril, con perfil_real.json, por las imágenes del robot real tomadas
            en posiciones conocidas (p3_datos/real/lab1/guia y
            p3_datos/real/lab1_carril_recta/carril) y guarda lo que da cada uno:
              p3_logs/calib_real_lab1_guia.csv    distancia y lateral medidos -> conf, posx, alto
              p3_logs/calib_real_lab1_carril.csv  lateral y ángulo medidos -> desplazamiento,
                                                  ángulo, validez, líneas, ancho
            Se dejan fuera los laterales positivos del guía: en el anillo exterior
            el guía solo gira a la izquierda y esas tomas salieron con la imagen
            congelada.

  figuras   (solo numpy, pandas y matplotlib) Lee p3_logs/ y p3_modelos/ y escribe
            en p3_graficas/memoria/:
              fig_detector.png     recall por distancia (CNN y detected_object) y
                                   métricas de validación por época
              fig_carril_sim.png   carril en simulación con la configuración inicial y
                                   la final, y error del desplazamiento
              fig_aprendizaje.png  curva de aprendizaje de sac_s1 y desenlaces por tramo
              fig_eval_sim.png     un recorrido de C4 en simulación: separación,
                                   velocidades y paradas
              fig_calibracion.png  tamaño aparente frente a distancia (sim y real),
                                   motores y carril real en laterales conocidos
              fig_real.png         robot real antes y después de calibrar: tamaño que
                                   recibe la política y velocidad según el tamaño
              fig_real_traza.png   recorrido real de sac_s1 (11/12, 13:08)
            y las tablas que se citan en la memoria (tablas_memoria.txt).

Uso (desde la raíz del repo):
    python p3_figuras_memoria.py calibrar
    python p3_figuras_memoria.py figuras
"""

import argparse
import json
import os

import numpy as np

SALIDA = os.path.join('p3_graficas', 'memoria')
LOGS = 'p3_logs'

# Colores (paleta Okabe-Ito, que se distingue bien con daltonismo). Cada uno
# significa lo mismo en todas las figuras.
SIM = '#0072B2'       # simulación
REAL = '#D55E00'      # robot real (después del ajuste)
ANTES = '#999999'     # robot real antes del ajuste
VERDE = '#009E73'
AMARILLO = '#E69F00'
ROSA = '#CC79A7'
CELESTE = '#56B4E9'

R_SIM_OFFSET_M = -0.10    # sim: r = d_centros - 0,10 m (cámara del seguidor -> trasera del guía)
R_REAL_OFFSET_M = 0.07    # real: r = distancia medida con cinta + 0,07 m


# =====================================================================
# calibrar (detectores sobre las imágenes reales a posiciones conocidas)
# =====================================================================

def paso_calibrar(args):
    import csv

    import cv2
    import torch

    from p3_carril import DetectorCarril
    from p3_detector import DetectorGuia
    red_ancho, red_alto = 120, 160            # mismos valores que p3_etiquetar.RED_ANCHO / RED_ALTO (copiados para no importar scipy)

    with open(args.perfil, encoding='utf-8') as fh:
        perfil = json.load(fh)
    signo = -1.0 if perfil['camara']['espejo'] else 1.0

    modelo = DetectorGuia()
    modelo.load_state_dict(torch.load(perfil['guia']['modelo'], map_location='cpu'))
    modelo.eval()

    # ---- guía a distancias conocidas
    filas = []
    with open(os.path.join('p3_datos', 'real', 'lab1', 'guia.csv'), encoding='utf-8') as fh:
        for f in csv.DictReader(fh):
            if f['tipo'] != 'imagen' or float(f['lateral_cm']) > 0:
                continue
            img = cv2.imread(f['fichero'])
            if img is None:
                continue
            x = cv2.resize(img, (red_ancho, red_alto), interpolation=cv2.INTER_AREA)
            with torch.no_grad():
                logit, caja = modelo(torch.from_numpy(x[None]))
            conf = float(torch.sigmoid(logit)[0])
            cu, cv, an, al = (float(t) for t in caja[0])
            filas.append({'distancia_m': f['distancia_m'], 'lateral_cm': f['lateral_cm'],
                          'fichero': f['fichero'], 'conf': round(conf, 4),
                          'visible': int(conf >= perfil['guia']['confianza_min']),
                          'posx': round(signo * (cu - 0.5) * 2, 4), 'cv': round(cv, 4),
                          'ancho': round(an, 4), 'alto': round(al, 4)})
    ruta = os.path.join(LOGS, 'calib_real_lab1_guia.csv')
    with open(ruta, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)
    print(f'{ruta}: {len(filas)} imágenes')

    # ---- carril a laterales y ángulos conocidos
    det = DetectorCarril(perfil)
    filas = []
    with open(os.path.join('p3_datos', 'real', 'lab1_carril_recta', 'carril.csv'), encoding='utf-8') as fh:
        for f in csv.DictReader(fh):
            if f['tipo'] != 'imagen':
                continue
            img = cv2.imread(f['fichero'])
            if img is None:
                continue
            r = det.detectar(img)
            # en estas imágenes no está el guía: lo que detecte la CNN son falsos positivos
            x = cv2.resize(img, (red_ancho, red_alto), interpolation=cv2.INTER_AREA)
            with torch.no_grad():
                conf = float(torch.sigmoid(modelo(torch.from_numpy(x[None]))[0])[0])
            filas.append({'lateral_cm': f['lateral_cm'], 'angulo_grados': f['angulo_grados'],
                          'guia_conf_sin_guia': round(conf, 4),
                          'fichero': f['fichero'], 'lineas': r['lineas'],
                          'validez': round(r['validez'], 4),
                          'desplazamiento_m': round(r['desplazamiento_m'], 4),
                          'angulo_rad': round(r['angulo_rad'], 4),
                          'ancho_m': round(r['ancho_m'], 4)})
    ruta = os.path.join(LOGS, 'calib_real_lab1_carril.csv')
    with open(ruta, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)
    print(f'{ruta}: {len(filas)} imágenes')


# =====================================================================
# figuras
# =====================================================================

def estilo(plt):
    plt.rcParams.update({
        'font.family': 'Arial', 'font.size': 8.5, 'axes.titlesize': 10,
        'axes.titleweight': 'bold', 'axes.labelsize': 9, 'legend.fontsize': 7.5,
        'xtick.labelsize': 8, 'ytick.labelsize': 8, 'axes.spines.top': False,
        'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e5e5e5',
        'grid.linewidth': 0.6, 'axes.axisbelow': True, 'lines.linewidth': 1.6,
        'figure.dpi': 200, 'savefig.bbox': 'tight', 'axes.formatter.use_locale': False,
    })


def obs_de(df):
    return np.array([np.array(o.split(), dtype=float) for o in df['obs']])


def guardar(fig, nombre):
    ruta = os.path.join(SALIDA, nombre)
    fig.savefig(ruta)
    print(ruta)


def fig_detector(plt, pd):
    with open(os.path.join('p3_modelos', 'detector_guia.json'), encoding='utf-8') as fh:
        info = json.load(fh)
    pdist = info['metricas_validacion']['por_distancia']
    ep = pd.read_csv(os.path.join(LOGS, 'detector_entrenamiento.csv'))
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw={'width_ratios': [1.4, 1]})
    d = np.array([p['d_m'] for p in pdist])
    n = [p['n'] for p in pdist]
    a.bar(d - 0.022, [p['recall_propio'] for p in pdist], 0.04, color=SIM, label='Detector propio (CNN)')
    a.bar(d + 0.022, [p['recall_detected_object'] for p in pdist], 0.04, color=AMARILLO,
          label='detected_object (puente)')
    for x, k in zip(d, n):
        a.text(x, 1.03, f'n={k}', ha='center', fontsize=6.5, color='#555555')
    a.set(xlabel='Distancia real entre centros (m)', ylabel='Recall (fracción detectada)',
          ylim=(0, 1.15), title='(a) Detección del guía por distancia (validación, sim)')
    a.legend(loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)
    b.plot(ep['epoca'], ep['f1'], color=SIM, label='F1')
    b.plot(ep['epoca'], ep['precision'], color=VERDE, ls='--', label='Precisión')
    b.plot(ep['epoca'], ep['recall'], color=ROSA, ls=':', label='Recall')
    b.axvline(info['mejor_epoca'], color='#555555', lw=0.8)
    b.text(info['mejor_epoca'] - 0.4, 0.884, 'época elegida', fontsize=7, color='#555555', ha='right')
    b.set(xlabel='Época', ylabel='Métrica (adimensional)', ylim=(0.88, 1.0),
          title='(b) Validación por época')
    b.legend(loc='lower right', frameon=False)
    fig.tight_layout()
    guardar(fig, 'fig_detector.png')


def fig_carril_sim(plt, pd):
    comp = pd.read_csv(os.path.join(LOGS, 'carril_c1_comparacion.csv')).set_index('config')
    det = pd.read_csv(os.path.join(LOGS, 'carril_c1_detalle.csv'))
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.6))
    cats = ['pct_0_lineas', 'pct_1_linea', 'pct_2_lineas', 'pct_validas']
    nombres = ['0 líneas', '1 línea', '2 líneas', 'válidas\n(validez ≥ 0,3)']
    x = np.arange(len(cats))
    a.bar(x - 0.2, comp.loc['actual', cats], 0.38, color=ANTES,
          label='Inicial (x_min 0,12 m, x_ref 0,30 m)')
    a.bar(x + 0.2, comp.loc['nuevo', cats], 0.38, color=SIM,
          label='Final (x_min 0,33 m, x_ref 0,40 m)')
    a.set_xticks(x, nombres)
    a.set(ylabel='Imágenes (%)', ylim=(0, 75), title='(a) Líneas detectadas (900 imágenes de sim)')
    a.legend(loc='upper left', frameon=False)
    nv = det[(det.config == 'nuevo') & (det.validez >= 0.3)].dropna(subset=['desp_verdad_m'])
    nv = nv[nv.desp_verdad_m.abs() <= 0.30]
    for k, col, et in ((1, AMARILLO, '1 línea'), (2, SIM, '2 líneas')):
        s = nv[nv.lineas == k]
        b.scatter(100 * s.desp_verdad_m, 100 * s.desp_medido_m, s=6, alpha=0.5, color=col,
                  label=f'{et} (n={len(s)})', edgecolors='none')
    lim = [-15, 15]
    b.plot(lim, lim, color='#333333', lw=0.8, label='medido = verdad')
    b.set(xlim=lim, ylim=lim, xlabel='Desplazamiento real (cm)', ylabel='Desplazamiento medido (cm)',
          title='(b) Desplazamiento a x_ref (perfil final)')
    b.legend(loc='upper left', frameon=False, markerscale=2)
    fig.tight_layout()
    guardar(fig, 'fig_carril_sim.png')


def fig_aprendizaje(plt, pd):
    m = pd.read_csv(os.path.join(LOGS, 'monitor_sac_s1.monitor.csv'), skiprows=1)
    pasos = m['l'].cumsum()
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw={'width_ratios': [1.5, 1]})
    a.plot(pasos, m['r'], color=SIM, alpha=0.25, lw=0.8, label='Episodio')
    a.plot(pasos, m['r'].rolling(20, min_periods=5).mean(), color=SIM, lw=2,
           label='Media móvil (20 episodios)')
    a.axhline(0, color='#555555', lw=0.6)
    a.set(xlabel='Pasos de control acumulados (1 paso ≈ 0,24 s)', ylabel='Recompensa por episodio (puntos)',
          title='(a) Recompensa durante el entrenamiento (sac_s1, C4)')
    a.legend(loc='upper left', frameon=False)
    tramos = np.arange(0, 30001, 5000)
    idx = np.digitize(pasos, tramos[1:-1])
    orden = [('completado', VERDE), ('fuera_calzada', AMARILLO), ('perdido', CELESTE), ('colision', REAL)]
    base = np.zeros(len(tramos) - 1)
    centros = (tramos[:-1] + tramos[1:]) / 2 / 1000
    for des, col in orden:
        frac = np.array([(m.desenlace[idx == i] == des).mean() if (idx == i).any() else 0
                         for i in range(len(tramos) - 1)]) * 100
        b.bar(centros, frac, 4.6, bottom=base, color=col, label=des.replace('_', ' '),
              edgecolor='white', linewidth=0.8)
        base += frac
    b.set(xlabel='Tramo de pasos (miles)', ylabel='Episodios del tramo (%)', ylim=(0, 100),
          title='(b) Desenlace de los episodios')
    b.legend(loc='upper center', bbox_to_anchor=(0.5, -0.25), ncol=2, frameon=False)
    fig.tight_layout()
    guardar(fig, 'fig_aprendizaje.png')


def fig_eval_sim(plt, pd):
    import p3_evaluar as ev
    d = pd.read_csv(os.path.join(LOGS, 'eval_sac_s1_C4.csv'))
    g = d[d.episodio == 1].reset_index(drop=True)
    filas = g.astype(str).to_dict('records')
    par = ev.paradas(filas, 0.20)
    t = g.t.values
    vg = np.r_[np.nan, ev._velocidad(t, g.guia_x_mm.values, g.guia_z_mm.values)]
    vs = np.r_[np.nan, ev._velocidad(t, g.seg_x_mm.values, g.seg_z_mm.values)]
    suav = lambda x: pd.Series(x).rolling(5, center=True, min_periods=1).median().values  # noqa: E731
    fig, (a, b) = plt.subplots(2, 1, figsize=(7.0, 3.6), sharex=True)
    for ax in (a, b):
        for p in par:
            col = {'superada': VERDE, 'fallida': REAL, 'no_juzgable': '#bbbbbb'}[p['estado']]
            ax.axvspan(p['inicio_s'], p['fin_s'], color=col, alpha=0.18, lw=0)
    a.axhspan(0.30, 0.60, color=SIM, alpha=0.07, lw=0)
    a.plot(t, g.d_m, color=SIM, label='Separación entre centros')
    a.axhline(0.20, color=REAL, lw=0.8, ls='--', label='Umbral de contacto (0,20 m)')
    a.text(1, 0.585, 'banda segura 0,30-0,60 m', fontsize=7, color=SIM, va='top')
    a.set(ylabel='Separación (m)', ylim=(0.15, 0.8),
          title='Recorrido 1 de C4 en simulación (sac_s1): separación, velocidades y paradas del guía')
    a.legend(loc='upper right', frameon=False, ncol=2)
    b.plot(t, suav(vg), color='#333333', lw=1.2, label='Guía (verdad del terreno)')
    b.plot(t, suav(vs), color=SIM, label='Seguidor (verdad del terreno)')
    b.set(xlabel='Tiempo (s)', ylabel='Velocidad (m/s)', ylim=(0, 0.35))
    from matplotlib.patches import Patch
    h, lab = b.get_legend_handles_labels()
    h += [Patch(color=VERDE, alpha=0.3), Patch(color=REAL, alpha=0.3), Patch(color='#bbbbbb', alpha=0.5)]
    lab += ['Parada superada', 'Parada fallida', 'Parada no juzgable']
    b.legend(h, lab, loc='upper center', bbox_to_anchor=(0.5, -0.32), ncol=5, frameon=False)
    fig.tight_layout()
    guardar(fig, 'fig_eval_sim.png')


def ajuste_k(r, alto):
    """alto = k / r por mínimos cuadrados."""
    x = 1.0 / np.asarray(r)
    return float((x * alto).sum() / (x * x).sum())


def fig_calibracion(plt, pd, tablas):
    sim = pd.read_csv(os.path.join(LOGS, 'eval_sac_s1_C4.csv'))
    sim = sim[sim.guia_visible == 1]
    r_sim = sim.d_m + R_SIM_OFFSET_M
    real = pd.read_csv(os.path.join(LOGS, 'calib_real_lab1_guia.csv'))
    real0 = real[(real.lateral_cm == 0) & (real.visible == 1)]
    r_real = real0.distancia_m + R_REAL_OFFSET_M
    k_sim, k_real = ajuste_k(r_sim, sim.guia_alto), ajuste_k(r_real, real0.alto)

    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.0, 2.6))
    a.scatter(r_sim, sim.guia_alto, s=3, alpha=0.15, color=SIM, edgecolors='none')
    a.scatter(r_real, real0.alto, s=10, alpha=0.8, color=REAL, edgecolors='none')
    rr = np.linspace(0.18, 1.1, 100)
    a.plot(rr, np.clip(k_sim / rr, 0, 1), color=SIM, label=f'Sim: {k_sim:.3f}/r'.replace('.', ','))
    a.plot(rr, np.clip(k_real / rr, 0, 1), color=REAL, label=f'Real: {k_real:.3f}/r'.replace('.', ','))
    a.plot(rr, np.clip(k_real * 2.02 / rr, 0, 1), color=REAL, ls='--', lw=1, label='Real × 2,02')
    a.set(xlabel='Distancia cámara-trasera del guía r (m)', ylabel='Alto de la caja / alto imagen',
          ylim=(0, 1.05), title='(a) Tamaño aparente del guía')
    a.legend(loc='upper right', frameon=False)

    mot = pd.read_csv(os.path.join('p3_datos', 'real', 'lab1', 'motores.csv'))
    rec = mot[mot.prueba == 'recta']
    gir = mot[mot.prueba == 'giro']
    x = np.array([0.05, 0.10, 0.15])
    b.plot(x, x, color='#333333', lw=0.8, label='Ideal (real = pedida)')
    b.plot(x, 2.0 * x, color=SIM, marker='o', label='Sim: × 2,0')
    b.plot(rec.v_cmd, rec.v_real_ms, color=REAL, marker='s', label='Real (lab1)')
    b.set(xlabel='v pedida en cmd_vel (m/s)', ylabel='v real medida (m/s)',
          title='(b) Motores: avance en recta')
    b.legend(loc='upper left', frameon=False)

    car = pd.read_csv(os.path.join(LOGS, 'calib_real_lab1_carril.csv'))
    car = car[car.angulo_grados == 0]
    grp = car.groupby('lateral_cm')
    lat = np.array(sorted(car.lateral_cm.unique()))
    med = np.array([100 * grp.get_group(v).desplazamiento_m.median() for v in lat])
    q1 = np.array([100 * grp.get_group(v).desplazamiento_m.quantile(0.25) for v in lat])
    q3 = np.array([100 * grp.get_group(v).desplazamiento_m.quantile(0.75) for v in lat])
    c.plot([-7, 7], [-7, 7], color='#333333', lw=0.8, label='medido = colocado')
    c.errorbar(lat, med, yerr=[med - q1, q3 - med], color=REAL, marker='s', capsize=3,
               label='Real: mediana (P25-P75)')
    c.set(xlabel='Lateral colocado con cinta (cm)', ylabel='Desplazamiento medido (cm)',
          ylim=(-8, 10), title='(c) Carril real (recta, perfil real)')
    c.legend(loc='upper left', frameon=False)
    fig.tight_layout()
    guardar(fig, 'fig_calibracion.png')

    lineas = ['CALIBRACIÓN (fig_calibracion)',
              f'  tamaño: k_sim = {k_sim:.4f} m, k_real = {k_real:.4f} m, k_sim/k_real = {k_sim / k_real:.2f}'
              f' (imágenes reales con guía detectado a lateral 0: {len(real0)} de '
              f'{(real.lateral_cm == 0).sum()})',
              '  detección real por distancia (lateral 0): ' + ', '.join(
                  f'{dd:.2f} m {100 * real[(real.lateral_cm == 0) & (real.distancia_m == dd)].visible.mean():.0f} %'
                  for dd in sorted(real.distancia_m.unique()) if ((real.lateral_cm == 0) & (real.distancia_m == dd)).any()),
              '  posx real a lateral 0 (media): ' + f'{real[real.lateral_cm == 0].posx.mean():+.3f}',
              '  motores real: ' + ', '.join(f'v {a:.2f} -> {b:.3f} m/s (x{b / a:.2f})'
                                            for a, b in zip(rec.v_cmd, rec.v_real_ms))
              + '; ' + ', '.join(f'w {a:+.1f} -> {b:.2f} rad/s (x{b / abs(a):.2f})'
                                 for a, b in zip(gir.w_cmd, gir.w_real_rads)),
              '  carril real (ángulo 0): ' + ', '.join(
                  f'lat {v:+.0f} cm -> {100 * grp.get_group(v).desplazamiento_m.median():+.1f} cm '
                  f'(validez {grp.get_group(v).validez.median():.2f}, 2 líneas '
                  f'{100 * (grp.get_group(v).lineas == 2).mean():.0f} %, ancho '
                  f'{grp.get_group(v).ancho_m.median():.3f} m)' for v in lat),
              f'  falsos positivos del guía en imágenes reales SIN guía (carril): '
              f'{100 * (pd.read_csv(os.path.join(LOGS, "calib_real_lab1_carril.csv")).guia_conf_sin_guia >= 0.5).mean():.0f} %'
              f' de {len(pd.read_csv(os.path.join(LOGS, "calib_real_lab1_carril.csv")))} imágenes']
    tablas.extend(lineas + [''])


def resumen_real(df, escala):
    """Métricas medibles desde el registro real (sin verdad del terreno)."""
    o = obs_de(df)
    tam = o[:, 2]
    val = df.carril_validez >= 0.3
    cerca = tam >= 0.85
    return {'pasos': len(df), 'duracion_s': df.t.iloc[-1],
            'periodo_s': df.periodo_s.iloc[1:].median(),
            'edad_img_p95_s': df.edad_img_s.quantile(0.95),
            'guia_visible_pct': 100 * df.guia_visible.mean(),
            'tam_obs_medio': tam[tam > 0].mean() if (tam > 0).any() else np.nan,
            'validez_media': df.carril_validez.mean(), 'carril_valido_pct': 100 * val.mean(),
            'dos_lineas_pct': 100 * (df.carril_lineas == 2).mean(),
            'fuera_est_pct': 100 * ((df.carril_desp_m.abs() > 0.13) & val)[val].mean() if val.any() else np.nan,
            'parada_op_pct': 100 * df.parada_operativa.mean(), 'v_media_ms': df.v_ms.mean(),
            'pasos_cerca': int(cerca.sum()),
            'v_cerca_ms': df.v_ms[cerca].mean() if cerca.any() else np.nan, 'escala_tamano': escala}


def fig_real(plt, pd, tablas):
    # Mismo modelo (sac_s2) antes (10/12, escala_tamano 1,0, v_max 0,30) y después
    # (11/12, escala_tamano 2,02, v_max 0,25) de calibrar; sac_s1 es el modelo final.
    antes = pd.read_csv(os.path.join(LOGS, 'eval_real_antes_C4.csv'))
    desp_s2 = pd.read_csv(os.path.join(LOGS, 'eval_real_s2_repe_C4.csv'))
    despues = {k: pd.read_csv(os.path.join(LOGS, f'eval_real_s1_{k}_C4.csv')) for k in ('tam', 'repe', 'tarde')}
    tarde = despues['tarde'][despues['tarde'].episodio == 1]
    todo_s1 = pd.concat([despues['tam'], despues['repe'], tarde])
    oa, o2, o1 = obs_de(antes), obs_de(desp_s2), obs_de(todo_s1)
    simdf = pd.read_csv(os.path.join(LOGS, 'eval_sac_s1_C4.csv'))
    sim = obs_de(simdf)
    S1 = '#009E73'

    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.7))
    bins = np.linspace(0, 1, 21)
    a.hist(oa[:, 2][oa[:, 0] > 0], bins, color=ANTES, alpha=0.9, density=True,
           label='sac_s2 antes (escala 1,0)')
    a.hist(o2[:, 2][o2[:, 0] > 0], bins, color=REAL, alpha=0.6, density=True,
           label='sac_s2 después (escala 2,02)')
    a.hist(sim[:, 2][sim[:, 0] > 0], bins, histtype='step', color=SIM, lw=1.6, density=True,
           label='Simulación (sac_s1)')
    a.set(xlabel='Tamaño aparente en la observación (adimensional)', ylabel='Densidad (1/unidad)',
          title='(a) Lo que ve la política del guía')
    a.legend(loc='upper left', frameon=False)

    def curva(df, o):
        vis = o[:, 0] > 0
        tam, v = o[vis, 2], df.v_ms.values[vis]
        cen, med = [], []
        for lo in np.arange(0.2, 1.0, 0.1):
            s = (tam >= lo) & (tam < lo + 0.1)
            if s.sum() >= 8:
                cen.append(lo + 0.05)
                med.append(v[s].mean())
        return cen, med
    for df, o, col, et in ((antes, oa, ANTES, 'sac_s2 antes'), (desp_s2, o2, REAL, 'sac_s2 después'),
                           (todo_s1, o1, S1, 'sac_s1 después'), (simdf, sim, SIM, 'Simulación (sac_s1)')):
        b.plot(*curva(df, o), color=col, marker='o', label=et)
    b.set(xlabel='Tamaño aparente en la observación (adimensional)', ylabel='v ordenada media (m/s)',
          ylim=(0, 0.3), title='(b) Velocidad ordenada según el tamaño')
    b.legend(loc='upper right', frameon=False)
    fig.tight_layout()
    guardar(fig, 'fig_real.png')

    filas = [('antes (sac_s2)', resumen_real(antes, 1.0)), ('s2_repe (sac_s2)', resumen_real(desp_s2, 2.02))]
    for k in ('tam', 'repe'):
        filas.append((f's1_{k}', resumen_real(despues[k], 2.02)))
    for ep, g in despues['tarde'].groupby('episodio'):
        filas.append((f's1_tarde rec. {ep}', resumen_real(g, 2.02)))
    claves = list(filas[0][1])
    tablas.append('ROBOT REAL (desde los registros por paso): ' + ', '.join(claves))
    for n, m in filas:
        tablas.append(f'  {n:<20}' + '  '.join(f'{k}={m[k]:.3f}' if isinstance(m[k], float) else f'{k}={m[k]}'
                                                for k in claves))
    tablas.append('')


def fig_real_traza(plt, pd):
    d = pd.read_csv(os.path.join(LOGS, 'eval_real_s1_tarde_C4.csv'))
    g = d[d.episodio == 1]
    o = obs_de(g)
    t = g.t.values
    fig, (a, b, c) = plt.subplots(3, 1, figsize=(7.0, 4.2), sharex=True)
    a.plot(t, o[:, 2], color=REAL, label='Tamaño aparente del guía (obs. 2)')
    a.fill_between(t, 0, 1, where=o[:, 0] == 0, color='#bbbbbb', alpha=0.5, lw=0, label='Guía no visible')
    a.set(ylabel='Tamaño (adim.)', ylim=(0, 1.4),
          title='Recorrido real en C4 (sac_s1, 11/12/2026 13:08, perfil_real.json)')
    a.legend(loc='upper right', frameon=False, ncol=2)
    b.plot(t, g.v_ms, color=REAL, label='v ordenada')
    b.fill_between(t, 0, 0.3, where=g.parada_operativa.values == 1, color=AMARILLO, alpha=0.35, lw=0,
                   label='Parada operativa')
    b.set(ylabel='v (m/s)', ylim=(0, 0.33))
    b.legend(loc='upper right', frameon=False, ncol=2)
    c.plot(t, g.carril_validez, color=VERDE, label='Validez del carril (obs. 8)')
    c.axhline(0.3, color='#333333', lw=0.8, ls='--', label='validez_carril_min 0,3')
    c.plot(t, o[:, 5], color=SIM, lw=1, alpha=0.8, label='Desplazamiento normalizado (obs. 5)')
    c.set(xlabel='Tiempo (s)', ylabel='Adimensional', ylim=(-1.05, 1.7))
    c.legend(loc='upper right', frameon=False, ncol=3)
    fig.tight_layout()
    guardar(fig, 'fig_real_traza.png')


def tabla_sim(pd, tablas):
    ag = pd.read_csv(os.path.join(LOGS, 'eval_metricas_sac_s1_agregado.csv'))
    rec = pd.read_csv(os.path.join(LOGS, 'eval_metricas_sac_s1_recorridos.csv'))
    tablas.append('SIMULACIÓN C4 (eval_metricas_sac_s1)')
    tablas.append(ag.to_string(index=False))
    tablas.append(rec.drop(columns=['detalle_paradas']).to_string(index=False))
    m = pd.read_csv(os.path.join(LOGS, 'monitor_sac_s1.monitor.csv'), skiprows=1)
    tablas.append(f'ENTRENAMIENTO sac_s1: {len(m)} episodios, {m.l.sum()} pasos, {m.t.iloc[-1] / 60:.1f} min; '
                  f'desenlaces {m.desenlace.value_counts().to_dict()}; últimos 30: '
                  f'{m.desenlace.tail(30).value_counts().to_dict()}, r media {m.r.tail(30).mean():.1f}')
    tablas.append('')


def paso_figuras(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import pandas as pd
    estilo(plt)
    os.makedirs(SALIDA, exist_ok=True)
    tablas = []
    fig_detector(plt, pd)
    fig_carril_sim(plt, pd)
    fig_aprendizaje(plt, pd)
    fig_eval_sim(plt, pd)
    fig_calibracion(plt, pd, tablas)
    fig_real(plt, pd, tablas)
    fig_real_traza(plt, pd)
    tabla_sim(pd, tablas)
    ruta = os.path.join(SALIDA, 'tablas_memoria.txt')
    with open(ruta, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(tablas))
    print(ruta)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('paso', choices=['calibrar', 'figuras'])
    ap.add_argument('--perfil', default='perfil_real.json', help='calibrar: perfil del robot real')
    args = ap.parse_args()
    (paso_calibrar if args.paso == 'calibrar' else paso_figuras)(args)


if __name__ == '__main__':
    main()
