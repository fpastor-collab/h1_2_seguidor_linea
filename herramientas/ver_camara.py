"""Ver EN VIVO, en esta PC, la cámara del H1-2 real (la que publica robot/camara.sh en el PC2).

Abre un túnel SSH al robot (puerto ZMQ 5556 del robot -> 15556 local) y muestra la imagen con la misma
detección que usa el seguidor (verde: línea, rojo: barra). No toca la marcha ni el DDS: solo mira.
    export ROBOT_SSH=unitree@<ip-wifi-del-robot>
    python3 herramientas/ver_camara.py            # con detección
    python3 herramientas/ver_camara.py --crudo    # solo la imagen
Teclas: q/ESC salir, s guardar foto (cruda y dibujada) en datos/robot/vistas/.
Antes: ./robot/camara.sh (la cámara tiene que estar en marcha en el robot).
"""
import argparse
import datetime
import os
import subprocess
import sys
import time

import cv2

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)

from robot.probar_camara import cargar_cfg, dibujar  # noqa: E402
from robot.robot_real import _Camara  # noqa: E402
from seguidor.percepcion import Percepcion  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ssh", default=os.environ.get("ROBOT_SSH", "unitree@<ip-wifi-del-robot>"))
    ap.add_argument("--puerto", type=int, default=15556)
    ap.add_argument("--crudo", action="store_true")
    ap.add_argument("--sin-tunel", action="store_true", help="si ya tienes el túnel abierto")
    a = ap.parse_args()

    tunel = None
    if not a.sin_tunel:
        print(f"Túnel SSH a {a.ssh} (puede pedir la contraseña del robot)...")
        tunel = subprocess.Popen(["ssh", "-N", "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=5",
                                  "-L", f"{a.puerto}:127.0.0.1:5556", a.ssh])
    per = None if a.crudo else Percepcion(cargar_cfg())
    carpeta = os.path.join(RAIZ, "datos", "robot", "vistas")
    try:
        cam = _Camara(f"tcp://127.0.0.1:{a.puerto}")
        t_ult, n, fps = time.monotonic(), 0, 0.0
        while True:
            if tunel is not None and tunel.poll() is not None:
                raise SystemExit("El túnel SSH se cerró (¿contraseña, IP o red?).")
            try:
                f = cam.esperar_fotograma(timeout_s=2.0)
            except TimeoutError:
                print("Sin fotogramas todavía... (¿./robot/camara.sh en marcha?)")
                continue
            img = f.color if per is None else dibujar(f.color, per.procesar(f.color, f.t))
            n += 1
            if time.monotonic() - t_ult >= 1.0:
                fps, n, t_ult = n / (time.monotonic() - t_ult), 0, time.monotonic()
            img = img.copy()
            cv2.putText(img, f"{fps:.0f} fps", (570, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            cv2.imshow("H1-2 camara (q: salir, s: foto)", img)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            if k == ord("s"):
                os.makedirs(carpeta, exist_ok=True)
                base = os.path.join(carpeta, f"{datetime.datetime.now():%Y%m%d_%H%M%S}")
                cv2.imwrite(base + "_crudo.png", f.color)
                cv2.imwrite(base + "_dibujo.png", img)
                print("foto:", base)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        if tunel is not None:
            tunel.terminate()


if __name__ == "__main__":
    main()
