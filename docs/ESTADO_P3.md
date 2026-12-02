# Estado de la P3 (resumen vivo; el histórico está en docs/CAMBIOS.txt)

Entrega: domingo 13/12/2026 23:59 · Prioridad: C4 · Última actualización: 2026-12-02

## Dónde estamos
- Repo reorganizado (CAMBIOS 1). Aún no hay entorno, percepción ni política de la P3.
- `p3_sondear_guia.py` escrito (CAMBIOS 2, 5), **aún sin datos**. Topic real:
  `/robobo/robot_0/smartphone/detected_object` (DetectedObject: x, y, width, height,
  confidence, label, timestamp). Solo publica si detecta; puede repetir detecciones viejas.

## Siguiente paso
1. Calibración COMPLETA siguiendo al guía con el puente CON cámara:
   `python3 p3_calibrar_guia.py --etiqueta sim --objetivos 0.25 0.35 0.5 0.65 0.8 1.0 1.2 --fase 10`
   -> tasa de detección y latencia frente a distancia; elegir la separación objetivo.
2. Detección de carril (OpenCV) sobre image_raw con tilt 105 + indicador de validez.
3. Entorno Gymnasium P3 (guía + carril, edad de la detección en la observación,
   reset que espera a la 1ª detección), perfiles perfil_sim.json / perfil_real.json.
4. SAC en sim (C4) -> evaluación -> real.
5. Si el pipeline funciona en sim antes del ~07/12: detector propio del guía sobre image_raw
   (se valora; además no depende de la pelota) como variante comparada.

## Decisiones tomadas
- 02/12: la separación objetivo NO está fijada en la P3 ("separación segura"): se elegirá
  donde el detector es fiable según la calibración (la banda 0,25-0,50 era de la P1).
- 02/12: percepción del guía principal = detected_object (lo que recomienda el enunciado);
  detector propio = mejora posterior si da tiempo (ver Siguiente paso 5).
- 02/12: cmd_vel en sim mueve x2,0 (v) y x1,9 (w) lo pedido -> escalado en el perfil.
- 02/12: tilt 105 (se ve el guía entero y el carril).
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
