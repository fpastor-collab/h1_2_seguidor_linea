# Nivel 2 (R 1 m, 90° a la derecha, rectas de 1.5 m, --escala 0.5): métricas sección 9 — 2 de diciembre de 2026

Error lateral = distancia del robot al camino del mapa (e_d del estimador), en toda la tirada. En la curva el
"desplazamiento" de la percepción (extrapolado a los pies con el ajuste) no es una distancia lateral real, así que
no se usa; el e_d sí lo es. Son valores ESTIMADOS por el propio robot: el pie máximo real se mide/observa.

| Tirada | Registro | Error lat. medio | Error lat. máx. (dónde) | Conf. >= umbral | Tiempo | Giro total (IMU) | Roll/pitch máx. | Estado | Parada vs barra | Pie máx. | Mando |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | real_n2_20261203_071432 | 5.9 cm | 27 cm (salida, colocación) | 86 % | 21.9 s | -80° | 2.5° / 2.5° | FIN | < 10 cm (estimado) | < 30 cm (estimado < 10) | no |
| 2 | real_n2_20261203_071821 | 4.8 cm | 14 cm (curva) | 86 % | 22.6 s | -98° | 2.6° / 2.2° | FIN | < 10 cm (estimado) | < 30 cm (estimado < 10) | no |
| 3 | real_n2_20261203_072026 | 4.8 cm | 15 cm (recta inicial) | 87 % | 23.4 s | -93° | 2.4° / 2.3° | FIN | < 10 cm (estimado) | < 30 cm (estimado < 10) | no |
| 4 | real_n2_20261203_072149 | 4.5 cm | 24 cm (salida, colocación) | 84 % | 22.6 s | -103° | 2.3° / 1.8° | FIN | < 10 cm (estimado) | < 30 cm (estimado < 10) | no |

En la curva (yaw de -15° a -85°) el error estimado no pasó de ~10 cm en ninguna. Los máximos de 24-27 cm son
al arrancar: el robot se colocó corrido respecto de la cinta y lo corrigió en ~2 s.
Pasadas previas con cámara (simulacro, llevado con el mando): real_n2_20261203_070346 y _070545.

Anotado por el equipo (2026-12-02): las 4 son repeticiones, todas con parada a menos de 10 cm de la barra
(estimado con el video del celular, no con cinta) y sin intervención con el mando. Éxito (sección 9): las 4.
Pista del laboratorio: R 1 m y rectas de 1.5 m (el enunciado pide R 2 m y rectas de 2 m: la curva real es más cerrada).
