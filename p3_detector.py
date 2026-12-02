"""P3 - Detector propio del Robobo guía sobre camera/image_raw (CNN en PyTorch).

Por qué (docs/CAMBIOS.txt 13): detected_object en el simulador solo es fiable con
el guía a >= 0,9 m y la política trabaja más cerca. Como solo hay UN guía, basta
una CNN de localización de un objeto: a partir de la imagen reducida (120 x 160)
predice si el guía es visible y su caja (centro u, v, ancho y alto, normalizados
a [0, 1]). De ahí salen las variables que pide el enunciado (2.2): visible,
posición horizontal y tamaño aparente, más una confianza.

Datos: p3_etiquetar.py (etiquetas automáticas en sim, SIN pelota). Aumentos de
imagen (brillo, contraste, color, desenfoque, ruido, desplazamiento y volteo
horizontal) para que no dependa de detalles del render y aguante mejor el paso
al robot real.

USO:
    python3 p3_detector.py entrenar --datos sim --validacion s2 --epocas 30
Salida: p3_modelos/detector_guia.pt, p3_modelos/detector_guia.json (configuración
y métricas) y p3_logs/detector_<etapa>.csv (pérdidas por época).
"""

import argparse
import csv
import json
import os
import time

import numpy as np
import torch
from torch import nn

RUTA_MODELOS = 'p3_modelos'
ANCHO, ALTO = 480, 640          # imagen original (px), para expresar errores en px


# ---------------------------------------------------------------------
# Red
# ---------------------------------------------------------------------

def bloque(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride=2, padding=1, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class DetectorGuia(nn.Module):
    """Imagen BGR uint8 (N, 160, 120, 3) -> (logit visible, cu, cv, ancho, alto)."""

    def __init__(self):
        super().__init__()
        self.rasgos = nn.Sequential(bloque(3, 16), bloque(16, 32), bloque(32, 64),
                                    bloque(64, 96), bloque(96, 128))   # 160x120 -> 5x4
        self.cabeza = nn.Sequential(nn.Flatten(), nn.Linear(128 * 5 * 4, 128),
                                    nn.ReLU(inplace=True), nn.Dropout(0.2), nn.Linear(128, 5))

    def forward(self, x):
        x = x.permute(0, 3, 1, 2).float() / 255.0 - 0.5
        y = self.cabeza(self.rasgos(x))
        return y[:, 0], torch.sigmoid(y[:, 1:])


def caja_a_cuvwh(caja):
    """(u0, v0, u1, v1) -> (cu, cv, ancho, alto), todo normalizado."""
    return np.stack([(caja[:, 0] + caja[:, 2]) / 2, (caja[:, 1] + caja[:, 3]) / 2,
                     caja[:, 2] - caja[:, 0], caja[:, 3] - caja[:, 1]], axis=1)


# ---------------------------------------------------------------------
# Aumentos (numpy, por lote)
# ---------------------------------------------------------------------

def aumentar(X, vis, cuvwh, rng):
    X = X.astype(np.float32)
    n = len(X)
    cuvwh = cuvwh.copy()
    # brillo, contraste y ganancia por canal (cambios de iluminación y de color)
    X = X * rng.uniform(0.6, 1.4, (n, 1, 1, 1)) * rng.uniform(0.85, 1.15, (n, 1, 1, 3))
    media = X.mean(axis=(1, 2, 3), keepdims=True)
    X = (X - media) * rng.uniform(0.7, 1.3, (n, 1, 1, 1)) + media
    # desplazamiento entero de hasta ±12 px en u y ±16 px en v (la caja se mueve igual)
    for i in range(n):
        du, dv = rng.integers(-12, 13), rng.integers(-16, 17)
        X[i] = np.roll(X[i], (dv, du), axis=(0, 1))
        if vis[i]:
            cuvwh[i, 0] += du / X.shape[2]
            cuvwh[i, 1] += dv / X.shape[1]
        if rng.random() < 0.5:                       # volteo horizontal
            X[i] = X[i, :, ::-1]
            cuvwh[i, 0] = 1.0 - cuvwh[i, 0]
        if rng.random() < 0.3:                       # desenfoque 3x3
            X[i] = (X[i] + np.roll(X[i], 1, 0) + np.roll(X[i], -1, 0)
                    + np.roll(X[i], 1, 1) + np.roll(X[i], -1, 1)) / 5
    X += rng.normal(0, rng.uniform(0, 8), (n, 1, 1, 1)) * rng.standard_normal(X.shape)
    # si la caja sale del todo de la imagen tras desplazarla, deja de ser visible
    fuera = (cuvwh[:, 0] < 0) | (cuvwh[:, 0] > 1) | (cuvwh[:, 1] < 0) | (cuvwh[:, 1] > 1)
    vis = np.where(fuera, 0.0, vis)
    return np.clip(X, 0, 255).astype(np.uint8), vis, np.clip(cuvwh, 0, 1)


# ---------------------------------------------------------------------
# Datos
# ---------------------------------------------------------------------

def cargar(nombres):
    partes = [np.load(os.path.join('p3_datos', f'dataset_{n}.npz')) for n in nombres]
    X = np.concatenate([p['X'] for p in partes])
    vis = np.concatenate([p['visible'] for p in partes])
    cuvwh = caja_a_cuvwh(np.concatenate([p['caja'] for p in partes]))
    meta = np.concatenate([p['meta'] for p in partes])
    # nombre de sesión de cada imagen (el índice en meta es por fichero)
    sesiones = np.concatenate([p['sesiones'][p['meta'][:, 5].astype(int)] for p in partes])
    return X, vis, cuvwh, meta, sesiones


def perdida(logit, pred, vis, cuvwh, peso_caja=5.0):
    l_vis = nn.functional.binary_cross_entropy_with_logits(logit, vis)
    if vis.sum() == 0:
        return l_vis, l_vis.detach() * 0
    l_caja = nn.functional.smooth_l1_loss(pred[vis > 0], cuvwh[vis > 0], beta=0.02)
    return l_vis + peso_caja * l_caja, l_caja.detach()


@torch.no_grad()
def predecir(modelo, X, lote=256):
    modelo.eval()
    logits, preds = [], []
    for i in range(0, len(X), lote):
        lg, pr = modelo(torch.from_numpy(X[i:i + lote]))
        logits.append(lg)
        preds.append(pr)
    return torch.sigmoid(torch.cat(logits)).numpy(), torch.cat(preds).numpy()


def metricas(prob, pred, vis, cuvwh, meta, umbral=0.5):
    """Métricas globales y por distancia; compara con detected_object (meta)."""
    det = prob >= umbral
    vp = (det & (vis > 0)).sum()
    m = {'n': int(len(vis)), 'n_visibles': int(vis.sum()),
         'precision': float(vp / max(det.sum(), 1)), 'recall': float(vp / max(vis.sum(), 1))}
    ok = det & (vis > 0)
    if ok.any():
        m['error_u_px_mediana'] = float(np.median(np.abs(pred[ok, 0] - cuvwh[ok, 0])) * ANCHO)
        m['error_ancho_rel_mediana'] = float(np.median(np.abs(pred[ok, 2] / cuvwh[ok, 2] - 1)))
        m['error_alto_rel_mediana'] = float(np.median(np.abs(pred[ok, 3] / cuvwh[ok, 3] - 1)))
    tramos = []
    for d0 in np.arange(0.2, 1.4, 0.1):
        sel = (vis > 0) & (meta[:, 0] >= d0) & (meta[:, 0] < d0 + 0.1)
        if sel.sum() >= 5:
            tramos.append({'d_m': round(float(d0 + 0.05), 2), 'n': int(sel.sum()),
                           'recall_propio': float(det[sel].mean()),
                           'recall_detected_object': float(meta[sel, 2].mean())})
    m['por_distancia'] = tramos
    return m


def entrenar(args):
    torch.manual_seed(args.semilla)
    torch.set_num_threads(os.cpu_count() or 4)
    rng = np.random.default_rng(args.semilla)
    X, vis, cuvwh, meta, ses = cargar(args.datos)
    val = np.isin(ses, args.validacion) if args.validacion else \
        np.arange(len(X)) >= int(0.8 * len(X))       # último 20 % (bloque temporal)
    print(f'Entrenamiento {int((~val).sum())} imágenes, validación {int(val.sum())} '
          f'({int(vis[val].sum())} con guía)')
    Xe, ve, ce = X[~val], vis[~val], cuvwh[~val]
    modelo = DetectorGuia()
    opt = torch.optim.AdamW(modelo.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, epochs=args.epocas,
                                                steps_per_epoch=int(np.ceil(len(Xe) / args.lote)))
    os.makedirs(RUTA_MODELOS, exist_ok=True)
    os.makedirs('p3_logs', exist_ok=True)
    registro = []
    mejor = None
    for ep in range(args.epocas):
        modelo.train()
        orden = rng.permutation(len(Xe))
        t0, suma, n = time.time(), 0.0, 0
        for i in range(0, len(orden), args.lote):
            idx = orden[i:i + args.lote]
            xb, vb, cb = aumentar(Xe[idx], ve[idx], ce[idx], rng)
            logit, pred = modelo(torch.from_numpy(xb))
            loss, _ = perdida(logit, pred, torch.from_numpy(vb.astype(np.float32)),
                              torch.from_numpy(cb.astype(np.float32)))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            suma += loss.item() * len(idx)
            n += len(idx)
        prob, pred = predecir(modelo, X[val])
        m = metricas(prob, pred, vis[val], cuvwh[val], meta[val])
        f1 = 2 * m['precision'] * m['recall'] / max(m['precision'] + m['recall'], 1e-9)
        registro.append({'epoca': ep + 1, 'perdida_entrenamiento': suma / n, 'precision': m['precision'],
                         'recall': m['recall'], 'f1': f1,
                         'error_u_px': m.get('error_u_px_mediana', float('nan')),
                         'error_ancho_rel': m.get('error_ancho_rel_mediana', float('nan')),
                         's_epoca': time.time() - t0})
        print(f'época {ep + 1:2d}  pérdida {suma / n:.4f}  P {m["precision"]:.3f} '
              f'R {m["recall"]:.3f}  err u {m.get("error_u_px_mediana", float("nan")):.1f} px  '
              f'err ancho {100 * m.get("error_ancho_rel_mediana", float("nan")):.1f} %  '
              f'({time.time() - t0:.0f} s)')
        if mejor is None or f1 > mejor[0]:
            mejor = (f1, ep + 1, m)
            torch.save(modelo.state_dict(), os.path.join(RUTA_MODELOS, 'detector_guia.pt'))
    with open(os.path.join('p3_logs', 'detector_entrenamiento.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(registro[0]))
        w.writeheader()
        w.writerows(registro)
    # velocidad de inferencia en CPU (1 imagen, como en ejecución)
    modelo.load_state_dict(torch.load(os.path.join(RUTA_MODELOS, 'detector_guia.pt')))
    modelo.eval()
    with torch.no_grad():
        x1 = torch.from_numpy(X[:1])
        for _ in range(5):
            modelo(x1)
        t0 = time.time()
        for _ in range(50):
            modelo(x1)
    ms = (time.time() - t0) / 50 * 1000
    info = {'datos': args.datos, 'validacion': args.validacion, 'epocas': args.epocas,
            'lote': args.lote, 'lr': args.lr, 'semilla': args.semilla, 'mejor_epoca': mejor[1],
            'entrada': [160, 120, 3], 'inferencia_ms_cpu': ms, 'metricas_validacion': mejor[2]}
    with open(os.path.join(RUTA_MODELOS, 'detector_guia.json'), 'w') as fh:
        json.dump(info, fh, indent=2)
    print(f'\nMejor época {mejor[1]} (F1 {mejor[0]:.3f}); inferencia {ms:.1f} ms/imagen en CPU')
    print('Recall por distancia (propio frente a detected_object):')
    for t in mejor[2]['por_distancia']:
        print(f'  d={t["d_m"]:.2f} m  n={t["n"]:4d}  propio {t["recall_propio"]:.2f}  '
              f'detected_object {t["recall_detected_object"]:.2f}')


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('paso', choices=['entrenar'])
    ap.add_argument('--datos', nargs='+', default=['sim'], help='nombres de dataset_<n>.npz')
    ap.add_argument('--validacion', nargs='*', default=None,
                    help='sesiones de validación (si no, último 20 %% en orden temporal)')
    ap.add_argument('--epocas', type=int, default=30)
    ap.add_argument('--lote', type=int, default=64)
    ap.add_argument('--lr', type=float, default=3e-3)
    ap.add_argument('--semilla', type=int, default=0)
    args = ap.parse_args()
    entrenar(args)


if __name__ == '__main__':
    main()
