# Memoria P2 — textos para completar (revisión del 14/11)

Revisar y pegar en `Memoria_P2.docx`; después exportar de nuevo el PDF.
Este fichero no va en la entrega.

## 1. Apartado 2 — sustituir «Pendiente. Semillas 2 y 3 (s12, s13)…»

**Segunda semilla (s12).** Repetimos la línea final con la semilla 2: mismo
p2_neat.ini (solo cambia seed), calidad C, W_MAX 0,3 y el mismo calendario
(C3 en las generaciones 0–14, C4 en la 15–24 y C1 en la 25–28 con episodios de
75 s). La figura 2 muestra la media de las dos semillas con la banda entre el
mínimo y el máximo. La semilla 2 encuentra pronto a su mejor genoma (el 11, con
86,0 en la generación 5) y no lo supera en ninguna etapa; la semilla 1 sube más
despacio, pero en C1 encuentra el 627 (95,4). La media de la población sigue el
mismo patrón en las dos: sube en C3 (de 2,1 a 7,2 en s12; de −1,2 a 6,2 en
s14), sube al pasar a C4 (9,0 y 9,4) y cae en la última generación de C1 (0,8
y 7,7), cuando parte de la población deja de arrancar. Las especies se mantienen
entre 2 y 7 y los mejores siguen sin nodos ocultos (2 nodos y 8 conexiones en
s12). Coste de s12: 29 generaciones, 2 610 evaluaciones, 55 406 pasos y 10,0 h;
con las dos semillas, 118 442 pasos y 21,1 h. En el anexo B, el genoma 11
completa C3 y una de las dos ejecuciones de C4 (2/5; 3/5 en una segunda sesión,
en la que también completa C2) y pasa más tiempo en banda que el 243 (85 %
frente a 58 %), pero en C1 se acerca demasiado al arrancar (0,21 m), la pelota
sale cortada de la imagen y la pierde a los 12 s. Por eso los controladores
finales salen de la semilla 1.

**Figura 2.** Calidad del mejor individuo y media de la población con las dos
semillas (s14, semilla 1; s12, semilla 2): media entre semillas y banda entre
el mínimo y el máximo; cada semilla en trazo tenue. Guía en C3 (gen. 0–14), C4
(15–24) y C1 (25–28). Línea discontinua: reto en C3 (88,0). Población 30,
3 episodios por individuo de 30 s (75 s en C1); 2 × 2 610 evaluaciones,
118 442 pasos y 21,1 h en total.

Figura: `entrega/p2_graficas/memoria/fig_evolucion.png`.

Para no pasar de 6 páginas: la actual figura 2 (causas de fin) y su párrafo
pasan al anexo C, y la nueva figura de semillas ocupa su lugar. Opcional en el
anexo C: `fig_evolucion_s12.png`, `fig_especies_s12.png`, `fig_causas_s12.png`.

## 2. Pie de la figura 1 — añadir las evaluaciones

«… Población 30, 3 episodios por individuo de 30 s (75 s en C1); 29
generaciones, 2 610 evaluaciones, 63 036 pasos y 11,1 h.»

## 3. Tabla 3 — falta la separación media (métrica del anexo B)

Añadir la columna «Sep. media (m)» (TOTAL de cada fila):

| Controlador | Sep. media (m) |
|---|---|
| Aleatorio | 0,389 |
| Reto | 0,395 |
| 243, sesión 1 | 0,435 |
| 243, sesión 2 | 0,442 |
| 627 (s14) | 0,450 |

## 4. Anexo A — filas pendientes

- s9, columna «Anexo B»: «0/1 (solo C3, pérdida por distancia)».
- Sustituir la fila «s12, s13» por:
  s12 | Igual que s14 (línea final) con otra semilla | 2 | 29 | 86,0 |
  93/2610 | 2/5 (3/5 en otra sesión) | Mejor genoma 11 desde la gen. 5;
  más tiempo en banda que el 243, pero falla en C1
- El texto del apartado 2 dice «Desde ahí comparamos todas las variantes con la
  semilla 1», pero s7 aparece en el anexo A con semilla 2. Corregir lo que no
  sea cierto.
- El apartado 2 dice «tras 12 evoluciones»: con s12 son 13.

## 5. Apartado 5 — transferencia al robot real

Sigue «Pendiente». Si no se hace la prueba, explicar por qué y dejar el
análisis de lo que se espera que se degrade. Si se hace, pasar `p2_evaluar.py
--real` y `p2_graficas.py --real`, y grabar el vídeo (el apartado 9.2 lo pide).

## 6. PDF

El PDF es anterior al último cambio del .docx: sigue diciendo
«[Nombres de las autoras]» y el título antiguo. Exportar de nuevo.
