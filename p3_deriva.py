#!/usr/bin/env python3
"""P3 - Prueba de deriva del seguidor SIN política (solo simulación).

Envía una velocidad lineal constante con giro nulo (w = 0) y mide cuánto se
desvía el robot. Si el seguidor no va recto con w = 0, el sesgo viene de la
calibración de los motores (no de la política ni de la percepción).

Mide con la pose real del seguidor (sim/pose, solo simulación; es solo
diagnóstico, nunca entra en la observación):
    rumbo_deg       orientación del seguidor (grados). Con w = 0 debería ser constante.
    deriva_rumbo    variación de rumbo por segundo (deg/s) -> sesgo de giro.
    desv_lat_m      desviación lateral del punto final respecto a la recta inicial (m);
                    + = derecha (convenio de p3_carril).
    v_medida        distancia recorrida / tiempo (m/s) frente a v_cmd -> escala de avance.

Repite cada velocidad --repeticiones veces con reinicio de la escena entre medias.
Funciona SIN guía en la escena (el reinicio no espera al guía).

USO (RoboboSim abierto; puente con camera, object_recognition y sim):
    python3 p3_deriva.py
    python3 p3_deriva.py --velocidades 0.10 0.20 --segundos 20 --repeticiones 2 --etiqueta s1
    # punto de inicio concreto (mm y grados, convenio de sim/robot_location):
    python3 p3_deriva.py --x 1590 --z -1250 --rumbo 0 --velocidades 0.10 --segundos 5 --repeticiones 3 --etiqueta s1_recta
Con --x/--z/--rumbo el seguidor se teletransporta a ese punto tras cada reinicio
(robobosim, como en p3_calibrar_guia.py); la altura y se toma de la pose actual.

Salida: p3_logs/deriva_<etiqueta>.csv (muestras) y p3_logs/deriva_<etiqueta>_resumen.csv.
"""

import argparse
import contextlib
import csv
import math
import os
import time

COLUMNAS_MUESTRA = ['etiqueta', 'v_cmd', 'rep', 't_s', 'x_mm', 'z_mm', 'rumbo_deg']
COLUMNAS_RESUMEN = ['etiqueta', 'v_cmd', 'rep', 'segundos', 'distancia_m', 'v_medida',
                    'v_medida_sobre_cmd', 'deriva_rumbo_degs', 'rumbo_inicio_deg',
                    'rumbo_fin_deg', 'desv_lat_m', 'tramo_util_s', 'tramo_total_s']


def _wrap(grados):
    return (grados + 180.0) % 360.0 - 180.0


def ejecutar_tramo(env, v, segundos, periodo):
    """Publica (v, 0) durante `segundos` y devuelve las muestras de pose."""
    muestras = []
    t0 = time.time()
    while time.time() - t0 < segundos:
        env._publicar(v, 0.0)
        env._girar(periodo)
        x, z, rumbo = env.verdad.seg
        muestras.append((time.time() - t0, float(x), float(z), float(rumbo)))
    env._detener()
    return muestras


def tramo_util(muestras, umbral_ms=0.05, ventana=3):
    """Corta el tramo cuando el robot se para (choque con algo o final de la recta).

    Se mira la velocidad entre una muestra y `ventana` muestras después; si baja de
    umbral_ms, el tramo útil acaba ahí. Así la deriva y la velocidad no incluyen el
    golpe ni los segundos parado.
    """
    for i in range(len(muestras) - ventana):
        t0, x0, z0, _ = muestras[i]
        t1, x1, z1, _ = muestras[i + ventana]
        v = math.hypot(x1 - x0, z1 - z0) / 1000.0 / max(t1 - t0, 1e-9)
        if v < umbral_ms:
            return muestras[:i + 1]
    return muestras


def resumir(muestras_todas):
    muestras = tramo_util(muestras_todas)
    t_fin, x1, z1, r1 = muestras[-1]
    _, x0, z0, r0 = muestras[0]
    dist_m = math.hypot(x1 - x0, z1 - z0) / 1000.0
    # convenio de p3_entorno/p3_medir_carril: avance = (sin r, cos r); derecha = (cos r, -sin r)
    rr = math.radians(r0)
    desv_lat_m = ((x1 - x0) * math.cos(rr) - (z1 - z0) * math.sin(rr)) / 1000.0
    deriva = _wrap(r1 - r0) / max(t_fin, 1e-9)
    return dict(segundos=t_fin, distancia_m=dist_m, v_medida=dist_m / max(t_fin, 1e-9),
                deriva_rumbo_degs=deriva, rumbo_inicio_deg=r0, rumbo_fin_deg=r1,
                desv_lat_m=desv_lat_m, tramo_util_s=t_fin,
                tramo_total_s=muestras_todas[-1][0])


def recalcular(ruta_muestras):
    """Rehace el resumen desde un CSV de muestras guardado (sin simulador)."""
    from collections import defaultdict
    grupos = defaultdict(list)
    for r in csv.DictReader(open(ruta_muestras, encoding='utf-8')):
        grupos[(r['etiqueta'], r['v_cmd'], r['rep'])].append(
            (float(r['t_s']), float(r['x_mm']), float(r['z_mm']), float(r['rumbo_deg'])))
    filas = []
    for (etiqueta, v, rep), muestras in grupos.items():
        res = resumir(muestras)
        res.update(etiqueta=etiqueta, v_cmd=float(v), rep=int(rep),
                   v_medida_sobre_cmd=res['v_medida'] / float(v))
        filas.append(res)
    return filas


def escribir_resumen(ruta, filas):
    with open(ruta, 'w', newline='', encoding='utf-8') as fr:
        w_r = csv.DictWriter(fr, fieldnames=COLUMNAS_RESUMEN, extrasaction='ignore')
        w_r.writeheader()
        for r in filas:
            w_r.writerow({k: (f'{v:.4f}' if isinstance(v, float) else v) for k, v in r.items()})
    print(f'-> {ruta}')


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--perfil', default='perfil_sim.json')
    ap.add_argument('--velocidades', nargs='+', type=float, default=[0.10, 0.20],
                    help='velocidades lineales de consigna (m/s, reales)')
    ap.add_argument('--segundos', type=float, default=20.0)
    ap.add_argument('--repeticiones', type=int, default=2)
    ap.add_argument('--periodo', type=float, default=0.2, help='s entre órdenes de cmd_vel')
    ap.add_argument('--etiqueta', default='deriva')
    ap.add_argument('--x', type=float, default=None, help='x inicial (mm); con --z y --rumbo')
    ap.add_argument('--z', type=float, default=None, help='z inicial (mm)')
    ap.add_argument('--rumbo', type=float, default=None, help='rumbo inicial (grados)')
    ap.add_argument('--ip', default='host.docker.internal')
    ap.add_argument('--recalcular', default=None, metavar='CSV_MUESTRAS',
                    help='rehace el resumen de una prueba guardada (sin simulador)')
    args = ap.parse_args()

    if args.recalcular:
        ruta_r = args.recalcular.replace('.csv', '_resumen.csv')
        escribir_resumen(ruta_r, recalcular(args.recalcular))
        return

    colocar = all(v is not None for v in (args.x, args.z, args.rumbo))
    if not colocar and any(v is not None for v in (args.x, args.z, args.rumbo)):
        raise SystemExit('Para colocar el seguidor hacen falta --x, --z y --rumbo a la vez.')

    from p3_entorno import RoboboP3Env
    env = RoboboP3Env(args.perfil, config_guia='C4')
    if env.verdad is None:
        raise SystemExit('p3_deriva necesita simulación (pose real del seguidor).')
    sim_api = None
    if colocar:
        from robobosim.RoboboSim import RoboboSim
        from robobo_ros2_interfaces.msg import RobotLocation
        from p3_entorno import NS
        alturas = []
        env.nodo.create_subscription(RobotLocation, NS + '/sim/robot_location',
                                     lambda m: alturas.append(m.position.y), 10)
        env._girar(1.0)
        y0 = alturas[-1] if alturas else 0.0
        sim_api = RoboboSim(args.ip)
        sim_api.connect()
        time.sleep(0.5)
        print(f'Seguidor a x {args.x:.0f} z {args.z:.0f} rumbo {args.rumbo:.1f} (y {y0:.1f} mm)')
    os.makedirs('p3_logs', exist_ok=True)
    ruta_m = f'p3_logs/deriva_{args.etiqueta}.csv'
    ruta_r = f'p3_logs/deriva_{args.etiqueta}_resumen.csv'

    filas_resumen = []
    try:
        with open(ruta_m, 'w', newline='', encoding='utf-8') as fm:
            w_m = csv.DictWriter(fm, fieldnames=COLUMNAS_MUESTRA)
            w_m.writeheader()
            for v in args.velocidades:
                for rep in range(1, args.repeticiones + 1):
                    # Reinicio solo de la escena: env.reset() espera la pose del guía,
                    # y esta prueba se hace sin guía. Luego se espera la pose del seguidor.
                    env._detener()
                    env._reiniciar_escena()
                    t_r = time.time()
                    while env.verdad.t_seg <= t_r:
                        env._girar(0.05)
                        if time.time() - t_r > 5.0:
                            raise RuntimeError('No llegan poses de sim/robot_location')
                    if sim_api is not None:
                        sim_api.setRobotLocation(0, position={'x': args.x, 'y': y0, 'z': args.z},
                                                 rotation={'x': 0.0, 'y': args.rumbo, 'z': 0.0})
                        env._girar(1.5)             # que la pose de ROS se actualice
                    env._detener()
                    muestras = ejecutar_tramo(env, v, args.segundos, args.periodo)
                    for t, x, z, r in muestras:
                        w_m.writerow({'etiqueta': args.etiqueta, 'v_cmd': v, 'rep': rep,
                                      't_s': f'{t:.3f}', 'x_mm': f'{x:.1f}',
                                      'z_mm': f'{z:.1f}', 'rumbo_deg': f'{r:.2f}'})
                    res = resumir(muestras)
                    res.update(etiqueta=args.etiqueta, v_cmd=v, rep=rep,
                               v_medida_sobre_cmd=res['v_medida'] / v)
                    filas_resumen.append(res)
                    print(f"v_cmd {v:.2f} rep {rep}: deriva rumbo {res['deriva_rumbo_degs']:+.2f} deg/s"
                          f" | desv. lateral {res['desv_lat_m']:+.3f} m"
                          f" | v medida {res['v_medida']:.3f} m/s"
                          f" ({res['v_medida_sobre_cmd']:.2f} x cmd)")
    finally:
        env._detener()
        env.close()
        if sim_api is not None:
            with contextlib.suppress(Exception):
                sim_api.disconnect()

    escribir_resumen(ruta_r, filas_resumen)
    print(f'-> {ruta_m}')


if __name__ == '__main__':
    main()
