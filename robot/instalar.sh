#!/usr/bin/env bash
# Copia el código al PC2 (sin el simulador ni los datos). Se lanza desde el PC.
ROBOT_SSH=${ROBOT_SSH:-unitree@192.168.123.164}
DESTINO=${DESTINO:-/home/unitree/h1_2_seguidor}
cd "$(dirname "$0")/.." && rsync -av --delete --exclude datos --exclude sim/modelo --exclude .git \
    --exclude __pycache__ --exclude "*.pdf" --exclude "*.tar.gz" ./ "$ROBOT_SSH:$DESTINO/" && ssh "$ROBOT_SSH" "mkdir -p $DESTINO/datos"
