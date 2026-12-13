#!/usr/bin/env python3
"""Entrenamiento de la política con SAC (Stable-Baselines3) sobre RoboboP3Env.

Usamos SAC porque la acción es continua (v, w) y aprende fuera de política: cada
paso cuesta unos 0,2 s de tiempo real, y con el búfer de repetición cada
transición se aprovecha muchas veces. El coeficiente de entropía se ajusta solo,
así que no hay que regular la exploración a mano.

Modos (RoboboSim en Follow City con el guía en C4 y el puente con
modules:="['camera','sim']"; 'object_recognition' solo si el perfil usa
guia.fuente = detected_object):

    python3 p3_entrenar.py aleatorio --episodios 8            # línea base
    python3 p3_entrenar.py entrenar --pasos 30000 --semilla 1 --etiqueta sac_s1
    python3 p3_entrenar.py entrenar --pasos 10000 --continuar p3_checkpoints/<etiqueta>/<etiqueta>_10000_steps.zip
    python3 p3_entrenar.py probar --episodios 2               # sin --modelo usa el del perfil

Salidas:
    p3_logs/monitor_<etiqueta>.monitor.csv   una fila por episodio (r, l, t, desenlace)
    p3_logs/pasos_<etiqueta>.csv             una fila por paso (registro del entorno)
    p3_modelos/politica_<etiqueta>.zip       modelo final (+ _buffer.pkl para continuar)
    p3_checkpoints/<etiqueta>/                copias intermedias (modelo y búfer)
"""

import argparse
import json
import os
import time

import numpy as np

from p3_entorno import RoboboP3Env, cargar_perfil

RUTA_LOGS = 'p3_logs'
RUTA_MODELOS = 'p3_modelos'
RUTA_CHECKPOINTS = 'p3_checkpoints'

# Hiperparámetros de SAC. Como cada paso es tiempo real, se hace una
# actualización por paso (da tiempo antes del corte de 0,5 s de cmd_vel) y
# los primeros pasos son aleatorios para llenar el búfer.
HIPER_SAC = {
    'learning_rate': 3e-4,
    'buffer_size': 100_000,
    'learning_starts': 1000,
    'batch_size': 256,
    'tau': 0.005,
    'gamma': 0.99,
    'train_freq': 1,
    'gradient_steps': 1,
    'ent_coef': 'auto',
    'policy_kwargs': {'net_arch': [256, 256]},
}


def crear_env(args, etiqueta, registro=True):
    ruta = os.path.join(RUTA_LOGS, f'pasos_{etiqueta}.csv') if registro else None
    return RoboboP3Env(args.perfil, pasos_max=args.pasos_max, registro=ruta,
                       config_guia=args.config_guia, verbose=args.detalle,
                       aleatorizar=args.modo == 'entrenar')   # aleatorización solo al entrenar


def resumen_episodios(env, politica, n, titulo):
    """Ejecuta n episodios (politica=None: aleatoria) e imprime el desenlace de cada uno."""
    print(f'\n{titulo}\n' + '-' * len(titulo))
    res = []
    t0 = time.time()
    pasos_tot = 0
    for ep in range(n):
        obs, _ = env.reset()
        total, pasos, fin, info = 0.0, 0, False, {}
        while not fin:
            a = env.action_space.sample() if politica is None else politica(obs)
            obs, r, term, trunc, info = env.step(a)
            total += r
            pasos += 1
            fin = term or trunc
        pasos_tot += pasos
        res.append((total, pasos, info['desenlace']))
        print(f'episodio {ep + 1:2d}  pasos {pasos:4d}  recompensa {total:8.2f}  {info["desenlace"]}')
    r = np.array([x[0] for x in res])
    print(f'\nrecompensa media {r.mean():.2f} (desv. {r.std():.2f}); longitud media '
          f'{np.mean([x[1] for x in res]):.1f} pasos; desenlaces '
          f'{ {d: sum(x[2] == d for x in res) for d in {x[2] for x in res}} }; '
          f'{(time.time() - t0) / max(pasos_tot, 1):.3f} s/paso (con reinicios)')


def crear_callback_resumen(perfil, ventana=20):
    """Callback que imprime un resumen al terminar cada episodio de entrenamiento.

    Usa la verdad del terreno que el entorno deja en info (solo en simulación):
    % de pasos en la banda de separación, % en el carril, contactos, % en parada
    operativa y velocidad media, además de la recompensa, su media en los
    últimos `ventana` episodios y el desenlace. Solo informa; no afecta al
    entrenamiento.
    """
    from stable_baselines3.common.callbacks import BaseCallback

    r = perfil['recompensa']
    lo, hi = r['banda_m']

    class ResumenEpisodio(BaseCallback):
        def _on_training_start(self):
            self.t0 = time.time()
            self.recompensas = []
            self._nuevo()

        def _nuevo(self):
            self.n = self.banda = self.carril = self.contactos = self.parada = 0
            self.v = 0.0
            self.cerca_prev = False

        def _on_step(self):
            for info in self.locals['infos']:
                d, e = info.get('d_m'), info.get('e_m')
                self.n += 1
                if d is not None:
                    self.banda += lo <= d <= hi
                    cerca = d < r['colision_m']
                    self.contactos += cerca and not self.cerca_prev
                    self.cerca_prev = cerca
                if e is not None:
                    self.carril += abs(e) <= r['semiancho_carril_m']
                self.parada += bool(info.get('parada_operativa'))
                self.v += info.get('v_ms', 0.0)
                if 'episode' in info:                    # lo añade Monitor al terminar
                    ep = info['episode']
                    self.recompensas.append(ep['r'])
                    media = np.mean(self.recompensas[-ventana:])
                    n = max(self.n, 1)
                    print(f'ep {len(self.recompensas):4d} | paso {self.num_timesteps:6d} | '
                          f'{(time.time() - self.t0) / 60:5.1f} min | r {ep["r"]:8.1f} '
                          f'(media {min(ventana, len(self.recompensas))}: {media:7.1f}) | '
                          f'{ep["l"]:3d} pasos | {info.get("desenlace", "?"):13s} | '
                          f'banda {100 * self.banda / n:3.0f}% | carril {100 * self.carril / n:3.0f}% | '
                          f'contactos {self.contactos} | parada op {100 * self.parada / n:3.0f}% | '
                          f'v media {self.v / n:.3f} m/s', flush=True)
                    self._nuevo()
            return True

    return ResumenEpisodio()


def modo_aleatorio(args):
    env = crear_env(args, f'aleatorio_s{args.semilla}')
    env.action_space.seed(args.semilla)
    try:
        resumen_episodios(env, None, args.episodios, 'POLÍTICA ALEATORIA (línea base)')
    finally:
        env.close()


def modo_entrenar(args):
    from stable_baselines3 import SAC
    from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback
    from stable_baselines3.common.monitor import Monitor

    etiqueta = args.etiqueta or f'sac_s{args.semilla}'
    os.makedirs(RUTA_LOGS, exist_ok=True)
    os.makedirs(RUTA_MODELOS, exist_ok=True)
    env = Monitor(crear_env(args, etiqueta),
                  filename=os.path.join(RUTA_LOGS, f'monitor_{etiqueta}'),
                  info_keywords=('desenlace',), override_existing=not args.continuar)
    try:
        if args.continuar:
            modelo = SAC.load(args.continuar, env=env)
            buf = args.continuar.replace('.zip', '_buffer.pkl')
            buf = buf if os.path.exists(buf) else os.path.join(
                os.path.dirname(args.continuar),
                os.path.basename(args.continuar).replace('_steps.zip', '_steps.pkl')
                .replace(etiqueta, f'{etiqueta}_replay_buffer'))
            if os.path.exists(buf):
                modelo.load_replay_buffer(buf)
                print(f'Búfer cargado: {buf} ({modelo.replay_buffer.size()} transiciones)')
            else:
                print('AVISO: sin búfer de repetición; se continúa con el búfer vacío.')
        else:
            modelo = SAC('MlpPolicy', env, verbose=1, seed=args.semilla,
                         tensorboard_log=None, **HIPER_SAC)
        # Se guarda la configuración junto al modelo
        with open(os.path.join(RUTA_MODELOS, f'politica_{etiqueta}.json'), 'w', encoding='utf-8') as fh:
            json.dump({'algoritmo': 'SAC', 'hiperparametros': HIPER_SAC, 'semilla': args.semilla,
                       'perfil': args.perfil, 'config_guia': args.config_guia,
                       'pasos': args.pasos, 'pasos_max_episodio': args.pasos_max,
                       'continuar': args.continuar}, fh, indent=2, ensure_ascii=False)
        cb = CallbackList([
            CheckpointCallback(save_freq=args.checkpoint,
                               save_path=os.path.join(RUTA_CHECKPOINTS, etiqueta),
                               name_prefix=etiqueta, save_replay_buffer=True),
            crear_callback_resumen(cargar_perfil(args.perfil)),   # una línea por episodio
        ])
        print(f'\nEntrenando SAC {args.pasos} pasos ({etiqueta}); copias cada {args.checkpoint} '
              f'pasos en {RUTA_CHECKPOINTS}/{etiqueta}/. Ctrl-C guarda y sale.\n')
        t0, pasos0 = time.time(), modelo.num_timesteps
        try:
            modelo.learn(total_timesteps=args.pasos, callback=cb,
                         reset_num_timesteps=not args.continuar, log_interval=5)
        except KeyboardInterrupt:
            print('\nInterrumpido por el usuario.')
        except Exception:
            modelo.save(os.path.join(RUTA_MODELOS, f'politica_{etiqueta}_interrumpido'))
            modelo.save_replay_buffer(os.path.join(RUTA_MODELOS, f'politica_{etiqueta}_interrumpido_buffer'))
            print('\nERROR: modelo y búfer guardados como *_interrumpido.')
            raise
        ruta = os.path.join(RUTA_MODELOS, f'politica_{etiqueta}')
        modelo.save(ruta)
        modelo.save_replay_buffer(ruta + '_buffer')
        dt = time.time() - t0
        print(f'\nModelo: {ruta}.zip  ({dt / 60:.1f} min, {dt / max(modelo.num_timesteps - pasos0, 1):.3f} '
              f's por paso con reinicios y actualizaciones)')
    finally:
        env.close()


def modo_probar(args):
    from stable_baselines3 import SAC
    if not args.modelo:
        # Sin --modelo se usa el que indica el perfil.
        args.modelo = cargar_perfil(args.perfil)['politica']['modelo']
    etiqueta = args.etiqueta or 'prueba_' + os.path.basename(args.modelo).removesuffix('.zip')
    env = crear_env(args, etiqueta)
    try:
        modelo = SAC.load(args.modelo)
        resumen_episodios(env, lambda o: modelo.predict(o, deterministic=True)[0],
                          args.episodios, f'POLÍTICA {args.modelo} (determinista)')
    finally:
        env.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('modo', choices=['aleatorio', 'entrenar', 'probar'])
    ap.add_argument('--perfil', default='perfil_sim.json')
    ap.add_argument('--config-guia', default='C4', help='configuración del guía en RoboboSim (se pone a mano)')
    ap.add_argument('--pasos', type=int, default=30000)
    ap.add_argument('--pasos-max', type=int, default=None, help='pasos por episodio (si no, el del perfil)')
    ap.add_argument('--semilla', type=int, default=0)
    ap.add_argument('--etiqueta', default=None)
    ap.add_argument('--checkpoint', type=int, default=2500)
    ap.add_argument('--continuar', default=None, help='.zip de un checkpoint o modelo')
    ap.add_argument('--episodios', type=int, default=8)
    ap.add_argument('--modelo', default=None, help='probar: .zip de SAC (por defecto, politica.modelo del perfil)')
    ap.add_argument('--detalle', action='store_true')
    args = ap.parse_args()
    {'aleatorio': modo_aleatorio, 'entrenar': modo_entrenar, 'probar': modo_probar}[args.modo](args)


if __name__ == '__main__':
    main()
