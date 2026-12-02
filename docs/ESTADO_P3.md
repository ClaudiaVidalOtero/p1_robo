# Estado de la P3 (resumen vivo; el histórico está en docs/CAMBIOS.txt)

Entrega: domingo 13/12/2026 23:59 · Prioridad: C4 · Última actualización: 2026-12-02

## Próximas citas
- Jue 03/12 17:30: revisión con el profesor -> resultados + figuras + decisión del detector.
- Jue 03/12 19:00: laboratorio con Robobos reales -> p3_capturar_real.py (guía a distancias
  conocidas, carril, motores, detected_object real).

## Dónde estamos
- Repo reorganizado (CAMBIOS 1). Aún no hay entorno, percepción ni política de la P3.
- `p3_sondear_guia.py` escrito (CAMBIOS 2, 5), **aún sin datos**. Topic real:
  `/robobo/robot_0/smartphone/detected_object` (DetectedObject: x, y, width, height,
  confidence, label, timestamp). Solo publica si detecta; puede repetir detecciones viejas.

## Siguiente paso
1. DETECTOR PROPIO DEL GUÍA sobre image_raw (CAMBIOS 13):
   a. Captura de imágenes en sim siguiendo al guía (p3_calibrar_guia ya lo hace) a 0,2-1,2 m,
      con la pose real guardada por imagen.
   b. Etiquetado automático en sim (caja del guía desde la verdad del terreno / segmentación)
      y borrado de la pelota verde de las imágenes de entrenamiento.
   c. CNN ligera (p. ej. YOLOv8n con ultralytics, CPU) -> salida: visible, x, tamaño, confianza.
   d. Imágenes del robot real etiquetadas a mano para afinar y medir la transferencia.
2. Detección de carril (OpenCV) sobre image_raw con tilt 105 + indicador de validez.
3. Entorno Gymnasium P3 + perfiles perfil_sim.json / perfil_real.json.
4. SAC en sim (C4) -> evaluación -> real.
5. Medir motores aparte (varias repeticiones) para el escalado de la acción.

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
