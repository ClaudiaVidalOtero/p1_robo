# Estado de la P3 (resumen vivo; el histórico está en docs/CAMBIOS.txt)

Entrega: domingo 13/12/2026 23:59 · Prioridad: C4 · Última actualización: 2026-12-03 (madrugada)

## Próximas citas
- Jue 03/12 17:30: revisión con el profesor -> resultados + figuras + decisión del detector.
- Jue 03/12 19:00: laboratorio con Robobos reales -> p3_capturar_real.py (guía a distancias
  conocidas, carril, motores, detected_object real).

## Dónde estamos
- PERCEPCIÓN (sim) hecha:
  * Guía: detector propio (CNN sobre image_raw, pelota borrada; CAMBIOS 15-18): F1 0,976 en
    validación; recall >= 0,88 de 0,35 a 1,35 m frente a 0-0,6 de detected_object por debajo
    de 0,85 m; 15 ms/imagen. Modelo: p3_modelos/detector_guia.pt.
  * Carril: OpenCV, vista cenital en metros (CAMBIOS 17): desplazamiento, ángulo, curvatura,
    validez; ~2 ms/imagen. Ancho entre centros de línea 0,26 m.
  * Cámara sim calibrada (p3_datos/camara_sim.json); imagen sim en ESPEJO horizontal.
  * Motores sim: v real ~x2,0, w real ~x1,7-1,9 de lo pedido (CAMBIOS 14).
- perfil_sim.json creado. Falta perfil_real.json.
- Entorno Gymnasium p3_entorno.py hecho y probado en sim con acciones aleatorias (CAMBIOS 20):
  periodo ~0,21 s, recompensa con verdad del terreno, parada operativa, registro por paso.
- p3_entrenar.py hecho (CAMBIOS 22): aleatorio / entrenar / probar; prueba de humo OK (0,30 s/paso).
- Captura continua en real con el guía teleoperado (teleop_robobo.py del profesorado, CAMBIOS 21).
- p3_evaluar.py hecho (CAMBIOS 23): métricas del enunciado por recorrido y configuración.
- PRIMER SAC (sac_s0, 30000 pasos C4, CAMBIOS 24): aprende (recompensa -79 -> +24; en
  evaluación 5,4 % fuera de carril frente a 25,9 %, 70,6 % en banda frente a 27,5 %, 2/5
  paradas superadas) pero 0/5 recorridos completados: todos acaban en guía perdido.
- PROBLEMA DETECTADO: la parada operativa salta el ~40 % de los pasos porque la validez
  del carril con una sola línea es <= 0,38 y el umbral es 0,3 -> el seguidor se queda
  quieto y pierde al guía. Hay que recalibrar (umbral y/o validez con una línea) y
  reentrenar (sac_s1).
- CARRIL RECALIBRADO (03/12 tarde, CAMBIOS 26): la cámara no ve el suelo a < 0,32 m; el
  detector buscaba ahí. perfil_sim: x_min_m 0,33, x_ref_m 0,40, factor_una_linea 0,8 ->
  dos líneas 17 -> 41 %, imágenes válidas 38 -> 60 % (p3_medir_carril.py, figura
  p3_graficas/carril_c1.png). Cambia la observación: hay que reentrenar (sac_s1).
- AÚN NO HAY: nada en real, perfil_real.json.
- Datos: capturas s1 (3856 img) y s2 (821 válidas) en p3_datos/sim; los .npz se regeneran con
  p3_etiquetar.py dataset (no se versionan).

## Siguiente paso
1. Laboratorio 03/12 19:00: p3_capturar_real.py guia / carril / motores (+ comprobar si la
   imagen real sale en espejo: poner algo escrito delante).
2. Detector propio: más datos a 0,2-0,35 m (a 0,25 m solo 7 imágenes de validación, recall
   0,57); criterio de mejor época con la localización; evaluarlo en imágenes reales (sin
   reentrenar) y afinarlo con ellas.
3. Carril: calibrarlo en real (la caja del guía ya se tapa en p3_entorno.py).
4. (Carril ya recalibrado, CAMBIOS 26.) Revisar si con un 60 % de válidas la parada
   operativa sigue saltando demasiado (validez_carril_min / tiempo_max_sin_carril_s) y reentrenar
   SAC en C4 (~2,5 h), continuando desde sac_s0 o desde cero; evaluar con p3_evaluar.py
   --sin-pausa -> perfil_real.json -> real.
5. Detector: añadir negativos (seguidor girado, guía fuera de imagen): falso positivo a 1,47 m.

## Decisiones tomadas
- 02/12: la separación objetivo NO está fijada en la P3 ("separación segura"): se elegirá
  donde el detector es fiable según la calibración (la banda 0,25-0,50 era de la P1).
- 02/12 (CAMBIOS 13): detected_object en sim solo es fiable a >= 0,9 m -> percepción del guía
  principal = DETECTOR PROPIO sobre image_raw; detected_object queda como variante comparada.
- 02/12 (CAMBIOS 17): carril con OpenCV (no red): geometría conocida, en metros, barato, y en
  real se ajusta con el perfil sin reentrenar.
- 02/12: tilt 105 (se ve el guía entero y el carril).
- 02/12: poses de sim por ROS (sim/robot_location, sim/objects); robobosim solo para
  teletransportar (su caché se congela, CAMBIOS 14).
- Guía visible (detected_object) = timestamp nuevo hace < X ms (perfil); sin detección no llega mensaje.
- Registro de cambios de la P3: `docs/CAMBIOS.txt` (P1/P2 en `P1/docs/CAMBIOS.txt`).
- Algoritmo previsto: SAC (es lo que presupone el enunciado; pendiente confirmar).

## Dudas abiertas
- Pelota: el guía REAL no la lleva; en sim no se puede quitar (se borra de las imágenes).
  ¿El detector entrenado sin pelota en sim funciona con el guía real? -> lab 03/12.
- ¿La imagen del robot real también sale en espejo? -> lab 03/12.
- ¿Qué `label`/`confidence` da detected_object en el real (modelo preentrenado)?
- Banda 0,30-0,60 m y periodo 0,2 s fijados en perfil_sim.json (provisional: revisar tras entrenar).
- Recompensa con verdad del terreno (no con la percepción como en la P1): confirmar con el profesor.
- Escala de v en sim: una pasada dio x0,57 (descartada como asentamiento); confirmar.
- PAN/TILT en el espacio de acción: hay que estudiarlo (enunciado 2.3).
