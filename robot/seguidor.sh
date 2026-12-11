#!/usr/bin/env bash
# Seguidor de línea en el H1-2 REAL, con la marcha de fábrica (LocoClient -> PC1). MUEVE EL ROBOT salvo con --simulacro.
#   ./robot/seguidor.sh --nivel 1 --simulacro      hito 3: cámara en vivo, el operador lleva el robot, Move NO se manda
#   ./robot/seguidor.sh --nivel 1 --escala 0.5     primeras tiradas de cada nivel
# Antes: ./robot/camara.sh   y el robot en FSM 201 con el mando (L2 + arriba). L2 + B = parada de emergencia.
# Nunca con sudo: el DDS no arranca como root.
source "$(dirname "$0")/comun.sh"
[ "$(id -u)" -ne 0 ] || { echo "No lo lances como root."; exit 1; }
cd "$DESTINO" && exec "$PY" correr.py --robot "$@"
