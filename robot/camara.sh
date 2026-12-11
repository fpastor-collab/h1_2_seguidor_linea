#!/usr/bin/env bash
# D435i -> ZMQ (127.0.0.1:5556). Necesita sudo (pyrealsense2 no ve la cámara como usuario).
#   ./robot/camara.sh            arranca en segundo plano (sobrevive al corte de SSH)
#   ./robot/camara.sh --profundidad --emisor     para calibrar
#   ./robot/camara.sh parar | log
source "$(dirname "$0")/comun.sh"
LOG=/tmp/h1_2_seguidor_camara.log
case "${1:-}" in
  parar) sudo pkill -f "h1_2_seguido[r]/robot/camara_servidor[.]py" && echo parado || echo "no estaba" ;;
  log)   tail -40 "$LOG" ;;
  *)
    if pgrep -f "robotics40/camar[a]" >/dev/null; then echo "camara.py de robotics40 tiene la cámara: ~/robotics40/camara.sh parar"; exit 1; fi
    sudo pkill -f "h1_2_seguido[r]/robot/camara_servidor[.]py"; sleep 1
    sudo PYTHONNOUSERSITE=1 setsid nohup "$PY" -u "$DESTINO/robot/camara_servidor.py" "$@" > "$LOG" 2>&1 < /dev/null &
    for _ in $(seq 1 15); do sleep 1; grep -q "en marcha" "$LOG" && break; done
    tail -3 "$LOG" ;;
esac
