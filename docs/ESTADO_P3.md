# Estado de la P3 (resumen vivo; el histórico está en docs/CAMBIOS.txt)

Entrega: domingo 13/12/2026 23:59 · Prioridad: C4 · Última actualización: 2026-12-01

## Dónde estamos
- Repo reorganizado (CAMBIOS 1). Aún no hay entorno, percepción ni política de la P3.
- `p3_sondear_guia.py` escrito (CAMBIOS 2, 5), **aún sin datos**. Topic real:
  `/robobo/robot_0/smartphone/detected_object` (DetectedObject: x, y, width, height,
  confidence, label, timestamp). Solo publica si detecta; puede repetir detecciones viejas.

## Siguiente paso
1. ~~Puente + `--descubrir`~~ HECHO 01/12: publica `smartphone/detected_object`, `camera/image_raw`,
   `base/odom`, `sim/objects` (este último privilegiado: solo métricas/reinicio en sim).
2. ~~`--escuchar` cerca~~ HECHO (CAMBIOS 6): 5 Hz de mensajes, ~3,5 Hz de detecciones nuevas, label 'robobo'.
   FALTA: `--escuchar` sin guía, y medir a varias distancias/desplazamientos para saber qué son x, y, w, h.
3. Con la salida: tipo/campos de `detected_object`, frecuencia y si publica sin detección →
   diseñar la parte del guía en la observación (visible, posx, tamaño) y su normalización.
4. A la vez: detección de carril desde `camera/image_raw`.

## Decisiones tomadas
- Registro de cambios de la P3: `docs/CAMBIOS.txt` (P1/P2 en `P1/docs/CAMBIOS.txt`).
- Algoritmo previsto: SAC (es lo que presupone el enunciado; pendiente confirmar).

## Dudas abiertas
- ¿(x, y) de DetectedObject es el centro, una esquina u otro marco? (con el guía cerca: x 241, y 640, w 97, h 38 en una imagen de 480x640)
- Tilt: con el actual, media imagen es cielo.
- ¿El `timestamp` se queda fijo cuando el guía desaparece? (que se repite ya está confirmado)
- ¿Qué `label` y `confidence` da el guía en el simulador?
