# Métricas nivel 4 (recta ~2.2 m, esquina 90° a la derecha, recta ~2 m, barra), escala 0.5

Desvío = |m_desp| (línea respecto del centro de los pies, percepción, solo fotogramas con conf >= 0.6; sin el giro en la esquina).
Criterio del reto: pie a menos de 30 cm de la línea, sin mando. Parada con cinta: pendiente.

| Tirada | Estado | Tiempo (s) | Mando | Recta 1 medio / máx (cm) | Recta 2 medio / máx (cm) | ¿Cumple? |
|---|---|---|---|---|---|---|
| 002003 | EMERGENCIA | 19.1 | 0 | — | — | No (mapa invertido tras el giro) |
| 002409 | EMERGENCIA | 18.7 | 0 | — | ~40 | No |
| 002952 | FIN | — | 0 | — | — | Giro de más al final |
| 003722 | FIN | 23.4 | 0 | — | ~30 al salir del giro | Justo |
| 004030 | FIN | 24.8 | 0 | 6.3 / 14.8 | 19.9 / 28.0 | Sí (justo) |
| 004722 | FIN | 23.4 | 0 | 9.6 / 16.4 | 22.1 / 30.5 | Al límite |
| 005521 | FIN | 23.1 | 0 | 5.8 / 14.1 | 36.2 / 46.2 | No |
| 005622 | FIN | 23.2 | 0 | 5.5 / 13.6 | 30.3 / 39.6 | No |
| 005817 | FIN | 23.5 | 0 | 7.3 / 14.2 | 37.5 / 46.4 | No |

Problema: tras el giro en la esquina el 2.º tramo queda 25-45 cm a un lado y no se corrige en la recta.
