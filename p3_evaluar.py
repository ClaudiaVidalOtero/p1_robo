#!/usr/bin/env python3
"""P3 - Evaluación de la política (prioridad C4) en simulación y en el robot real.

Métricas del enunciado (apartados 3.3 y 4), por recorrido y agregadas por
configuración:
    completado     recorrido terminado SIN INTERVENCIÓN (sim: sin guía perdido ni
                   salida de la calzada; real: lo dice el operador)
    salidas_carril nº de salidas del carril (entradas en "fuera" que duran al
                   menos MIN_PASOS_SALIDA pasos, para no contar el ruido)
    pct_fuera      % de pasos de tiempo con el seguidor fuera de su carril
    contactos      nº de contactos seguidor-guía (entradas en d < colision_m)
    paradas        paradas del guía, superadas, fallidas y no juzgables
    separación     media, mínima y % de pasos en la banda segura del perfil
Más diagnóstico: % de pasos con el guía visible, validez media del carril,
% de pasos en parada operativa y periodo de control medido.

En SIMULACIÓN todo sale de la verdad del terreno que registra el entorno (solo
aquí y en la recompensa; nunca en la observación): d = separación entre
centros, e = distancia al rastro del guía (en carril si |e| <= semiancho del
carril). Los contactos NO cortan el recorrido (se cuentan); sí lo cortan el
guía perdido y la salida de la calzada, porque no se puede seguir sin
intervenir.

En el ROBOT REAL no hay verdad del terreno: el recorrido acaba al cumplirse la
duración o con Ctrl-C, y el operador teclea si hubo intervención, las salidas
de carril, los contactos y las paradas (superadas / totales). El % fuera del
carril se ESTIMA con la propia percepción (|desplazamiento| > semiancho con
validez suficiente) y se declara como estimación.

USO (RoboboSim con el guía en la configuración indicada, puesta a mano; mismo
multiplicador y físicas que en el entrenamiento):
    python3 p3_evaluar.py ejecutar --modelo p3_modelos/politica_sac_s0.zip --etiqueta sac_s0
    python3 p3_evaluar.py ejecutar --aleatorio --etiqueta aleatorio
    python3 p3_evaluar.py ejecutar --perfil perfil_real.json --modelo ... --etiqueta real_antes
    python3 p3_evaluar.py metricas --etiquetas aleatorio sac_s0
    python3 p3_evaluar.py metricas --csv p3_logs/pasos_aleatorio_s0.csv     # cualquier registro del entorno

Salida: p3_logs/eval_<etiqueta>_<C>.csv (por paso, el del entorno),
p3_logs/eval_<etiqueta>_<C>_operador.csv (real) y
p3_logs/eval_metricas_<etiquetas>.csv (por recorrido y agregadas).
"""

import argparse
import csv
import glob
import json
import math
import os

import numpy as np

RUTA_LOGS = 'p3_logs'

# Salidas de carril: una salida cuenta si el seguidor está fuera al menos estos
# pasos seguidos (~0,4 s), para que el ruido de la pose no la multiplique.
MIN_PASOS_SALIDA = 2

# Paradas del guía (anexo B.4 de la P2, ampliado con contacto y reanudación).
V_PARADA = 0.01            # m/s: el guía está parado por debajo de esto
T_PARADA_MIN = 0.5         # s: duración mínima de una parada
T_TRAS_PARADA = 10.0       # s: sin fallo tras reanudar el guía
V_SEGUIDOR_PARADO = 0.02   # m/s: el seguidor "se detiene" si baja de esto
V_SEGUIDOR_REANUDA = 0.03  # m/s: el seguidor "reanuda" si pasa de esto tras la parada


# =====================================================================
# Métricas desde el registro por paso
# =====================================================================

def leer(ruta):
    with open(ruta, encoding='utf-8') as fh:
        return list(csv.DictReader(fh))


def por_recorrido(filas):
    """Agrupa las filas por (config, episodio), en orden."""
    grupos = {}
    for f in filas:
        grupos.setdefault((f['config'], int(f['episodio'])), []).append(f)
    return grupos


def _num(filas, col):
    return np.array([float(f[col]) if f.get(col) not in (None, '') else np.nan for f in filas])


def _velocidad(t, x, z):
    """Velocidad (m/s) entre filas consecutivas a partir de posiciones en mm."""
    dt = np.maximum(np.diff(t), 1e-6)
    return np.hypot(np.diff(x), np.diff(z)) / 1000.0 / dt


def entradas(mascara, min_pasos=1):
    """Nº de tramos True de al menos min_pasos pasos seguidos."""
    n, largo = 0, 0
    for m in list(mascara) + [False]:
        if m:
            largo += 1
        else:
            n += largo >= min_pasos
            largo = 0
    return int(n)


def paradas(filas, colision_m):
    """Paradas del guía de un recorrido y su estado (superada / fallida / no_juzgable).

    Parada: tramo con el guía a < V_PARADA durante más de T_PARADA_MIN s.
    Superada (detención segura + reanudación sin intervención): el seguidor se
    detiene durante la parada sin contacto, vuelve a moverse tras reanudar el
    guía y no hay fallo en los T_TRAS_PARADA s siguientes.
    Fallida: no se detiene, hay contacto, no reanuda, o el recorrido acaba en
    fallo durante la parada o antes de T_TRAS_PARADA s.
    No juzgable: el recorrido termina bien antes de poder comprobar los T s.
    El tramo inicial con el guía quieto (antes de arrancar tras el reinicio) no
    cuenta como parada.
    """
    t = _num(filas, 't')
    if len(t) < 3 or np.isnan(_num(filas, 'guia_x_mm')).all():
        return []
    vg = _velocidad(t, _num(filas, 'guia_x_mm'), _num(filas, 'guia_z_mm'))
    vs = _velocidad(t, _num(filas, 'seg_x_mm'), _num(filas, 'seg_z_mm'))
    d = _num(filas, 'd_m')
    t_fin, desenlace = t[-1], filas[-1]['desenlace']
    fallo = desenlace not in ('completado', '')
    # El guía arranca parado tras reiniciar la escena: ese primer tramo quieto no
    # es una parada de C4. Solo cuentan las paradas DESPUÉS de que haya echado a andar.
    en_marcha = np.nonzero(vg >= V_PARADA)[0]
    if len(en_marcha) == 0:
        return []
    res, i = [], int(en_marcha[0])
    while i < len(vg):
        if vg[i] >= V_PARADA:
            i += 1
            continue
        j = i
        while j < len(vg) and vg[j] < V_PARADA:
            j += 1
        ts, te = t[i], (t[j] if j < len(t) else t_fin)
        if te - ts > T_PARADA_MIN:
            reanuda = j < len(vg)
            visto_tras = t_fin >= te + T_TRAS_PARADA
            tras = (t[1:] > te) & (t[1:] <= te + T_TRAS_PARADA)
            contacto = bool(np.nanmin(d[i:j + 1]) < colision_m)
            se_detiene = float(vs[i:j].min()) < V_SEGUIDOR_PARADO
            sigue = bool(tras.any() and vs[tras].max() > V_SEGUIDOR_REANUDA)
            if fallo and (not reanuda or not visto_tras):
                estado = 'fallida'
            elif not reanuda or not visto_tras:
                estado = 'no_juzgable'
            elif se_detiene and not contacto and sigue:
                estado = 'superada'
            else:
                estado = 'fallida'
            res.append({'inicio_s': round(float(ts), 1), 'fin_s': round(float(te), 1),
                        'estado': estado, 'contacto': contacto, 'se_detiene': se_detiene,
                        'reanuda': sigue})
        i = j
    return res


def metricas_recorrido(filas, perfil, operador=None):
    """Métricas de un recorrido. operador: dict con lo tecleado en el real (o None)."""
    r = perfil['recompensa']
    seg = perfil['seguridad']
    t = _num(filas, 't')
    m = {'config': filas[0]['config'], 'episodio': int(filas[0]['episodio']),
         'pasos': len(filas), 'duracion_s': round(float(t[-1]), 1),
         'desenlace': filas[-1]['desenlace'] or 'abortado',
         'periodo_medio_s': round(float(np.nanmean(_num(filas, 'periodo_s')[1:])), 3)
         if len(filas) > 1 else float('nan'),
         'pct_guia_visible': round(100 * float(np.nanmean(_num(filas, 'guia_visible'))), 1),
         'validez_carril_media': round(float(np.nanmean(_num(filas, 'carril_validez'))), 3),
         'pct_parada_operativa': round(100 * float(np.nanmean(_num(filas, 'parada_operativa'))), 1)}
    d = _num(filas, 'd_m')
    if not np.isnan(d).all():                         # simulación: verdad del terreno
        e = _num(filas, 'e_m')
        fuera = np.abs(e) > r['semiancho_carril_m']
        lo, hi = r['banda_m']
        par = paradas(filas, r['colision_m'])
        m.update({
            'fuente': 'verdad_terreno',
            'completado': int(m['desenlace'] == 'completado'),
            'salidas_carril': entradas(fuera, MIN_PASOS_SALIDA),
            'pct_fuera_carril': round(100 * float(fuera.mean()), 1),
            'contactos': entradas(d < r['colision_m']),
            'sep_media_m': round(float(np.nanmean(d)), 3),
            'sep_min_m': round(float(np.nanmin(d)), 3),
            'pct_en_banda': round(100 * float(((d >= lo) & (d <= hi)).mean()), 1),
            'paradas': len(par),
            'paradas_superadas': sum(p['estado'] == 'superada' for p in par),
            'paradas_fallidas': sum(p['estado'] == 'fallida' for p in par),
            'paradas_no_juzgables': sum(p['estado'] == 'no_juzgable' for p in par),
            'detalle_paradas': json.dumps(par)})
    else:                                             # robot real: operador + estimación
        desp = np.abs(_num(filas, 'carril_desp_m'))
        val = _num(filas, 'carril_validez') >= seg['validez_carril_min']
        fuera_est = (desp > r['semiancho_carril_m']) & val
        o = operador or {}
        m.update({
            'fuente': 'operador+percepcion',
            'completado': int(o.get('intervencion', 'n') == 'n' and m['desenlace'] == 'completado'),
            'salidas_carril': o.get('salidas_carril', ''),
            'pct_fuera_carril': round(100 * float(fuera_est[val].mean()), 1) if val.any() else '',
            'contactos': o.get('contactos', ''),
            'paradas': o.get('paradas', ''), 'paradas_superadas': o.get('paradas_superadas', ''),
            'pct_fuera_carril_nota': 'estimado con la percepción (pasos con carril válido)'})
    return m


def agregar(recorridos, nombre):
    """Totales y medias de una lista de métricas por recorrido."""
    def suma(c):
        v = [x[c] for x in recorridos if isinstance(x.get(c), (int, float)) and not
             (isinstance(x.get(c), float) and math.isnan(x[c]))]
        return sum(v) if v else ''

    def media(c):
        v = [x[c] for x in recorridos if isinstance(x.get(c), (int, float))]
        return round(float(np.mean(v)), 3) if v else ''
    n = len(recorridos)
    desenlaces = {}
    for x in recorridos:
        desenlaces[x['desenlace']] = desenlaces.get(x['desenlace'], 0) + 1
    return {'grupo': nombre, 'recorridos': n, 'completados': suma('completado'),
            'desenlaces': json.dumps(desenlaces),
            'salidas_carril_por_recorrido': round(suma('salidas_carril') / n, 2)
            if suma('salidas_carril') != '' else '',
            'pct_fuera_carril': media('pct_fuera_carril'),
            'contactos_por_recorrido': round(suma('contactos') / n, 2) if suma('contactos') != '' else '',
            'paradas': suma('paradas'), 'paradas_superadas': suma('paradas_superadas'),
            'paradas_fallidas': suma('paradas_fallidas'),
            'paradas_no_juzgables': suma('paradas_no_juzgables'),
            'sep_media_m': media('sep_media_m'), 'pct_en_banda': media('pct_en_banda'),
            'pct_guia_visible': media('pct_guia_visible'),
            'validez_carril_media': media('validez_carril_media'),
            'pct_parada_operativa': media('pct_parada_operativa'),
            'periodo_medio_s': media('periodo_medio_s')}


def modo_metricas(args):
    from p3_entorno import cargar_perfil
    perfil = cargar_perfil(args.perfil)
    fuentes = []                                       # (nombre, ruta)
    for et in args.etiquetas or []:
        rutas = sorted(r for r in glob.glob(os.path.join(RUTA_LOGS, f'eval_{et}_C*.csv'))
                       if not r.endswith('_operador.csv'))
        if not rutas:
            raise SystemExit(f'No hay {RUTA_LOGS}/eval_{et}_C*.csv')
        fuentes += [(et, r) for r in rutas]
    fuentes += [(os.path.basename(r).removesuffix('.csv'), r) for r in args.csv or []]
    filas_rec, filas_agr = [], []
    for nombre in dict.fromkeys(n for n, _ in fuentes):
        recs = []
        for _, ruta in (x for x in fuentes if x[0] == nombre):
            oper = {}
            r_op = ruta.replace('.csv', '_operador.csv')
            if os.path.exists(r_op):
                oper = {int(f['episodio']): f for f in leer(r_op)}
            for (_, ep), filas in por_recorrido(leer(ruta)).items():
                recs.append({'etiqueta': nombre, **metricas_recorrido(filas, perfil, oper.get(ep))})
        filas_rec += recs
        for cfg in sorted({x['config'] for x in recs}):
            filas_agr.append({'etiqueta': nombre, **agregar([x for x in recs if x['config'] == cfg], cfg)})
        filas_agr.append({'etiqueta': nombre, **agregar(recs, 'total')})
    # consola
    print(f'\n{"etiqueta":<22}{"grupo":<7}{"rec":>4}{"compl":>6}{"salidas/r":>10}{"%fuera":>8}'
          f'{"contac/r":>9}{"paradas sup/tot":>16}{"sep m":>7}{"%banda":>7}{"%visto":>7}')
    for a in filas_agr:
        print(f'{a["etiqueta"]:<22}{a["grupo"]:<7}{a["recorridos"]:>4}{a["completados"]!s:>6}'
              f'{a["salidas_carril_por_recorrido"]!s:>10}{a["pct_fuera_carril"]!s:>8}'
              f'{a["contactos_por_recorrido"]!s:>9}'
              f'{str(a["paradas_superadas"]) + "/" + str(a["paradas"]):>16}'
              f'{a["sep_media_m"]!s:>7}{a["pct_en_banda"]!s:>7}{a["pct_guia_visible"]!s:>7}')
        print(f'{"":<29}desenlaces {a["desenlaces"]}')
    nombre = '_'.join(dict.fromkeys(n for n, _ in fuentes))[:80]
    for sufijo, filas in (('recorridos', filas_rec), ('agregado', filas_agr)):
        ruta = os.path.join(RUTA_LOGS, f'eval_metricas_{nombre}_{sufijo}.csv')
        campos = list(dict.fromkeys(k for f in filas for k in f))
        with open(ruta, 'w', newline='', encoding='utf-8') as fh:
            w = csv.DictWriter(fh, fieldnames=campos)
            w.writeheader()
            w.writerows(filas)
        print(f'-> {ruta}')


# =====================================================================
# Ejecución de los recorridos
# =====================================================================

def pedir_entero(texto):
    while True:
        r = input(texto).strip()
        if r.isdigit():
            return int(r)
        print('  escribe un número')


def modo_ejecutar(args):
    from p3_entorno import RoboboP3Env, cargar_perfil
    perfil = cargar_perfil(args.perfil)
    real = perfil['entorno'] != 'sim'
    if args.aleatorio:
        politica, etiqueta = None, args.etiqueta or 'aleatorio'
    else:
        if not args.modelo:
            raise SystemExit('Hace falta --modelo o --aleatorio')
        from stable_baselines3 import SAC
        modelo = SAC.load(args.modelo)
        politica = lambda o: modelo.predict(o, deterministic=True)[0]   # noqa: E731
        etiqueta = args.etiqueta or os.path.basename(args.modelo).removesuffix('.zip')
    pasos = int(round(args.duracion / perfil['politica']['periodo_control_s']))
    os.makedirs(RUTA_LOGS, exist_ok=True)
    for cfg in args.configs:
        if not args.sin_pausa:
            input(f'\nPon el guía en {cfg} (RoboboSim o guía real) y pulsa Enter... ')
        ruta = os.path.join(RUTA_LOGS, f'eval_{etiqueta}_{cfg}.csv')
        env = RoboboP3Env(args.perfil, pasos_max=pasos, registro=ruta, config_guia=cfg,
                          verbose=args.detalle, terminaciones={'perdido', 'fuera_calzada'})
        if args.aleatorio:
            env.action_space.seed(args.semilla)
        operador = []
        try:
            for n in range(1, args.recorridos + 1):
                obs, _ = env.reset()
                print(f'{cfg} recorrido {n}/{args.recorridos}'
                      + (' (Ctrl-C para terminar antes)' if real else ''))
                fin, info = False, {'desenlace': ''}
                try:
                    while not fin:
                        a = env.action_space.sample() if politica is None else politica(obs)
                        obs, _, term, trunc, info = env.step(a)
                        fin = term or trunc
                except KeyboardInterrupt:
                    env._detener()
                    print('\n  detenido por el operador')
                print(f'  -> {info["desenlace"] or "interrumpido"}'
                      + (f'  (d {info["d_m"]:.2f} m)' if not real else ''))
                if real:
                    operador.append({
                        'episodio': n,
                        'intervencion': 's' if input('  ¿Intervención? (s/n): ').strip().lower()
                                        .startswith('s') else 'n',
                        'salidas_carril': pedir_entero('  Salidas de carril: '),
                        'contactos': pedir_entero('  Contactos con el guía: '),
                        'paradas': pedir_entero('  Paradas del guía: '),
                        'paradas_superadas': pedir_entero('  Paradas superadas: ')})
        finally:
            env.close()
        if operador:
            with open(ruta.replace('.csv', '_operador.csv'), 'w', newline='', encoding='utf-8') as fh:
                w = csv.DictWriter(fh, fieldnames=list(operador[0]))
                w.writeheader()
                w.writerows(operador)
        print(f'registro: {ruta}')
    args.etiquetas, args.csv = [etiqueta], None
    modo_metricas(args)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('modo', choices=['ejecutar', 'metricas'])
    ap.add_argument('--perfil', default='perfil_sim.json')
    ap.add_argument('--modelo', default=None)
    ap.add_argument('--aleatorio', action='store_true')
    ap.add_argument('--etiqueta', default=None)
    ap.add_argument('--configs', nargs='+', default=['C4'], choices=['C1', 'C2', 'C3', 'C4'])
    ap.add_argument('--recorridos', type=int, default=5, help='recorridos por configuración')
    ap.add_argument('--duracion', type=float, default=120.0,
                    help='s por recorrido (se convierte en pasos de control)')
    ap.add_argument('--semilla', type=int, default=0)
    ap.add_argument('--detalle', action='store_true')
    ap.add_argument('--sin-pausa', action='store_true',
                    help='no esperar Enter antes de cada configuración (sim, guía ya en C4)')
    ap.add_argument('--etiquetas', nargs='*', help='metricas: etiquetas de eval_<etiqueta>_C*.csv')
    ap.add_argument('--csv', nargs='*', help='metricas: registros del entorno cualesquiera')
    args = ap.parse_args()
    (modo_ejecutar if args.modo == 'ejecutar' else modo_metricas)(args)


if __name__ == '__main__':
    main()
