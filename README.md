# RIA — Robótica Inteligente Aplicada (Robobo seguidor)

Grado en IA, UDC, 2026/27. Prácticas por parejas sobre un Robobo seguidor que
circula detrás de un Robobo guía por la RoboboCity.

## Estructura

```
RIA_P3_enunciado.pdf   Enunciado de la Práctica 3 (fuente de verdad de lo que se está haciendo)
CLAUDE.md              Resumen del enunciado de la P3 y restricciones
docs/CAMBIOS.txt       Registro de cambios de la P3
P1/                    Práctica 1: SAC/PPO con blobs (entregada). Ver P1/README.md
P2/                    Práctica 2: neuroevolución NEAT, C1-C4 (entregada). Ver P2/README.md
```

Cada práctica anterior es una carpeta autocontenida y sus comandos se lanzan
desde dentro de ella (`cd P1` o `cd P2`). El código de la P3 irá en la raíz.

## Práctica 3 — Seguimiento autónomo con percepción del guía y del carril

Entrega: domingo 13/12/2026, 23:59. Objetivo prioritario: configuración C4
(variable con paradas). Detección del guía sin pelota verde (`detected_object`)
y del carril desde `camera/image_raw`, política aprendida (RL o EA) con acción
continua sobre `cmd_vel`, perfiles `perfil_sim` / `perfil_real` y demostración
obligatoria en la RoboboCity real.

Instrucciones de reproducción: pendientes (se añadirán con el código).
