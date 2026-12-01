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
2. `python3 p3_sondear_guia.py --descubrir`, y después `--escuchar 30` con el guía cerca y sin guía.
3. Con la salida: tipo/campos de `detected_object`, frecuencia y si publica sin detección →
   diseñar la parte del guía en la observación (visible, posx, tamaño) y su normalización.
4. A la vez: detección de carril desde `camera/image_raw`.

## Decisiones tomadas
- Registro de cambios de la P3: `docs/CAMBIOS.txt` (P1/P2 en `P1/docs/CAMBIOS.txt`).
- Algoritmo previsto: SAC (es lo que presupone el enunciado; pendiente confirmar).

## Dudas abiertas
- ¿El `timestamp` cambia en cada detección nueva y se queda fijo cuando el guía desaparece?
- ¿Qué `label` y `confidence` da el guía en el simulador?
