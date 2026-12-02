# Estado de la P3 (resumen vivo; el histórico está en docs/CAMBIOS.txt)

Entrega: domingo 13/12/2026 23:59 · Prioridad: C4 · Última actualización: 2026-12-02

## Dónde estamos
- Repo reorganizado (CAMBIOS 1). Aún no hay entorno, percepción ni política de la P3.
- `p3_sondear_guia.py` escrito (CAMBIOS 2, 5), **aún sin datos**. Topic real:
  `/robobo/robot_0/smartphone/detected_object` (DetectedObject: x, y, width, height,
  confidence, label, timestamp). Solo publica si detecta; puede repetir detecciones viejas.

## Siguiente paso
1. ~~Puente + `--descubrir`~~ HECHO 01/12: publica `smartphone/detected_object`, `camera/image_raw`,
   `base/odom`, `sim/objects` (este último privilegiado: solo métricas/reinicio en sim).
2. ~~`--escuchar` cerca~~ HECHO (CAMBIOS 6): 5 Hz de mensajes, ~3,5 Hz de detecciones nuevas, label 'robobo'.
   Sin guía HECHO (CAMBIOS 7): no publica nada; x = centro horizontal en px (0-480).
   Calibración por BARRIDO (CAMBIOS 10): el guía nunca se para. Latencia ~0,25 s cuando detecta,
   hasta ~1,5-2 s tras un cambio brusco; con tilt 75 casi no detecta de cerca.
   Barrido tilt 105 HECHO (CAMBIOS 11): la caja = base del guía, (x,y) = centro. PROBLEMA: muy pocas
   detecciones y casi ninguna < 0,7 m. DECISIÓN PENDIENTE: detected_object tal cual / detector propio / ambos.
3. Con la salida: tipo/campos de `detected_object`, frecuencia y si publica sin detección →
   diseñar la parte del guía en la observación (visible, posx, tamaño) y su normalización.
4. A la vez: detección de carril desde `camera/image_raw`.

## Decisiones tomadas
- Guía visible = DetectedObject con timestamp nuevo hace < X ms (perfil); sin detección no llega mensaje.
- Registro de cambios de la P3: `docs/CAMBIOS.txt` (P1/P2 en `P1/docs/CAMBIOS.txt`).
- Algoritmo previsto: SAC (es lo que presupone el enunciado; pendiente confirmar).

## Dudas abiertas
- ¿Por qué el detector deja de dar detecciones de cerca y tras recolocar? ¿Mejora con tilt 105?
- Pelota: el guía REAL no la lleva (confirmado 02/12). En sim no se quita con setObjectLocation.
  NO hay escena sin pelota (confirmado 02/12). Pendiente: (2) con la calibración,
  ver si la caja de detected_object envuelve el cuerpo del guía o la pelota; (3) si depende de la
  pelota -> detector propio sobre image_raw, borrando la pelota de las imágenes de sim.
- y, width, height: ¿qué miden? (y = 640 fijo con el tilt actual; w ~100, h ~37 con el guía muy cerca)
- Escala angular de cmd_vel en sim: 3,3 rad pedidos dieron ~15-20 grados (medir)
- Tilt: con el actual, media imagen es cielo.
- ¿Qué `label` y `confidence` da el guía en el simulador?
