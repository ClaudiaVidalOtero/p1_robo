# Estado de la P3 (resumen vivo; el histórico está en docs/CAMBIOS.txt)

Entrega: domingo 13/12/2026 23:59 · Prioridad: C4 · Última actualización: 2026-12-02

## Próximas citas
- Jue 03/12 17:30: revisión con el profesor -> resultados + figuras + decisión del detector.
- Jue 03/12 19:00: laboratorio con Robobos reales -> p3_capturar_real.py (guía a distancias
  conocidas, carril, motores, detected_object real).

## Dónde estamos
- 02/12 noche: detector propio entrenado (CAMBIOS 18): recall >= 0,88 de 0,35 a 1,35 m frente a
  0-0,6 de detected_object por debajo de 0,85 m. Carril OpenCV v1 (CAMBIOS 17). perfil_sim.json.
- Repo reorganizado (CAMBIOS 1). Aún no hay entorno, percepción ni política de la P3.
- `p3_sondear_guia.py` escrito (CAMBIOS 2, 5), **aún sin datos**. Topic real:
  `/robobo/robot_0/smartphone/detected_object` (DetectedObject: x, y, width, height,
  confidence, label, timestamp). Solo publica si detecta; puede repetir detecciones viejas.

## Siguiente paso
1. Laboratorio 03/12 19:00: p3_capturar_real.py guia / carril / motores (+ comprobar si la
   imagen real sale en espejo: poner algo escrito delante).
2. Detector propio: más datos a 0,2-0,35 m; criterio de mejor época con la localización;
   evaluarlo en imágenes reales (sin reentrenar) y afinarlo con ellas.
3. Carril: quitar la caja del guía antes de buscar líneas; calibrarlo en real.
4. Entorno Gymnasium P3 (guía con el detector propio + carril, edad de las detecciones,
   reset que espera a la 1ª detección) + perfil_real.json -> SAC en sim (C4) -> real.

## Decisiones tomadas
- 02/12: la separación objetivo NO está fijada en la P3 ("separación segura"): se elegirá
  donde el detector es fiable según la calibración (la banda 0,25-0,50 era de la P1).
- 02/12 (CAMBIOS 13): detected_object en sim solo es fiable a >= 0,9 m -> percepción del guía
  principal = DETECTOR PROPIO sobre image_raw; detected_object queda como variante comparada.
- 02/12: cmd_vel en sim: w x1,9 lo pedido; v x2,0 en una pasada y x0,57 en otra -> medir aparte.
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
