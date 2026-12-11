#!/usr/bin/env bash
# Prueba SOLO de la cámara (sin IMU, sin DDS, sin marcha): fps, retraso y fotos con la detección en datos/camara_<fecha>/.
#   ./robot/probar_camara.sh                      20 s, una foto por segundo
#   ./robot/probar_camara.sh --segundos 60 --video
# Antes: ./robot/camara.sh. Nunca con sudo.
source "$(dirname "$0")/comun.sh"
[ "$(id -u)" -ne 0 ] || { echo "No lo lances como root."; exit 1; }
cd "$DESTINO" && exec "$PY" robot/probar_camara.py "$@"
