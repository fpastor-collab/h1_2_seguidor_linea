#!/usr/bin/env bash
# Entorno común de los lanzadores del robot real. FUERA del robot, el lanzador se reenvía por SSH al PC2
# y ejecuta allí la copia instalada con robot/instalar.sh.
#   ROBOT_SSH=unitree@192.168.123.164   por el cable de depuración (por defecto)
#   ROBOT_SSH=unitree@<ip-wifi> ./robot/seguidor.sh ...
ROBOT_SSH=${ROBOT_SSH:-unitree@192.168.123.164}
DESTINO=${DESTINO:-/home/unitree/h1_2_seguidor}      # carpeta propia: ~/robotics40 NO se toca (reto, sec. 10)
if [ "$(whoami)" != "unitree" ]; then
    _base="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
    _yo="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
    _rel="${_yo#"$_base"/}"
    _args=""; for _a in "$@"; do _args+=" $(printf '%q' "$_a")"; done
    echo "(en el robot $ROBOT_SSH) $DESTINO/$_rel$_args" >&2
    exec ssh -t -o ConnectTimeout=10 -o ServerAliveInterval=5 "$ROBOT_SSH" "cd $DESTINO && ./$_rel$_args"
fi
PY=/home/unitree/teleop_venv/bin/python   # tiene unitree_sdk2py.h1 (LocoClient), pyrealsense2, zmq, cv2, yaml
export PYTHONNOUSERSITE=1                  # ~/.local se cuela en el python 3.10 del PC2
unset CYCLONEDDS_URI RMW_IMPLEMENTATION    # el del .bashrc es el del SLAM de fábrica
