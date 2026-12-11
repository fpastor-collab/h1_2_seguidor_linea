"""Prueba SOLO de la cámara en el PC2: sin IMU, sin DDS y sin marcha (no importa unitree_sdk2py).

Lee los fotogramas que publica robot/camara_servidor.py (lanzado con robot/camara.sh), les pasa la misma
percepción que usa el seguidor y guarda en datos/camara_<fecha>/:
  - una foto .jpg cada --cada segundos, con los puntos de la línea (verde) y de la barra (rojo) dibujados;
  - una foto crudo_*.png sin dibujos a la vez;
  - camara.mp4 con todo y camara_crudo.mp4 sin dibujos, si se pide --video;
  - resumen.txt: fps reales, retraso, tamaño de imagen y confianza de la detección.
Sirve para comprobar la cámara antes del simulacro y para ver qué detecta con la luz real del laboratorio.
"""
import argparse
import datetime
import os
import sys
import time

import cv2
import numpy as np
import yaml

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)

from robot.robot_real import _Camara  # noqa: E402
from seguidor.percepcion import Percepcion  # noqa: E402


def cargar_cfg():
    cfg = yaml.safe_load(open(os.path.join(RAIZ, "seguidor", "config.yaml")))
    extra = yaml.safe_load(open(os.path.join(RAIZ, "seguidor", "config_robot.yaml")))
    for sec, vals in extra.items():
        cfg.setdefault(sec, {}).update(vals)
    return cfg


def dibujar(img, med):
    img = img.copy()
    for q in med.puntos:
        cv2.circle(img, (int(q[2]), int(q[3])), 5, (0, 255, 0), 2)
    for q in med.puntos_barra:
        cv2.circle(img, (int(q[2]), int(q[3])), 5, (0, 0, 255), 2)
    for q in med.puntos_esquina:
        cv2.circle(img, (int(q[2]), int(q[3])), 5, (255, 160, 0), 2)
    txt = [f"conf {med.confianza:.2f}  puntos {len(med.puntos)}",
           f"desp {med.desplazamiento:+.3f} m  ang {np.degrees(med.angulo):+.1f} deg",
           f"barra {'-' if med.barra_x is None else f'{med.barra_x:.2f} m'}"
           f"  esquina {'-' if med.esquina_x is None else f'{med.esquina_x:.2f} m'}"]
    for i, s in enumerate(txt):
        cv2.putText(img, s, (10, 20 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segundos", type=float, default=20.0)
    ap.add_argument("--cada", type=float, default=1.0, help="segundos entre fotos guardadas")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--zmq", default="tcp://127.0.0.1:5556")
    a = ap.parse_args()

    cfg = cargar_cfg()
    per = Percepcion(cfg)
    cam = _Camara(a.zmq)
    carpeta = os.path.join(RAIZ, "datos", f"camara_{datetime.datetime.now():%Y%m%d_%H%M%S}")
    os.makedirs(carpeta, exist_ok=True)

    print(f"Esperando fotogramas de {a.zmq} (camara.sh tiene que estar en marcha)...")
    try:
        cam.esperar_fotograma(timeout_s=5.0)
    except TimeoutError as e:
        raise SystemExit(f"ERROR: {e}. Lanza antes ./robot/camara.sh y mira ./robot/camara.sh log")

    n, confs, retrasos, t_foto, video, forma, crudo = 0, [], [], -1e9, None, None, None
    t0 = time.monotonic()
    try:
        while time.monotonic() - t0 < a.segundos:
            f = cam.esperar_fotograma(timeout_s=2.0)
            n += 1
            forma = f.color.shape
            retrasos.append(time.monotonic() - f.t)
            med = per.procesar(f.color, f.t)
            confs.append(med.confianza)
            img = dibujar(f.color, med)
            if f.t - t_foto >= a.cada:
                t_foto = f.t
                cv2.imwrite(os.path.join(carpeta, f"foto_{time.monotonic() - t0:06.1f}s.jpg"), img)
                cv2.imwrite(os.path.join(carpeta, f"crudo_{time.monotonic() - t0:06.1f}s.png"), f.color)
                print(f"  t={time.monotonic() - t0:5.1f} s  conf {med.confianza:.2f}  puntos {len(med.puntos)}"
                      f"  barra {'-' if med.barra_x is None else f'{med.barra_x:.2f} m'}")
            if a.video:
                if video is None:
                    video = cv2.VideoWriter(os.path.join(carpeta, "camara.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                            30, (img.shape[1], img.shape[0]))
                video.write(img)
                if crudo is None:
                    crudo = cv2.VideoWriter(os.path.join(carpeta, "camara_crudo.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                            30, (f.color.shape[1], f.color.shape[0]))
                crudo.write(f.color)
    except KeyboardInterrupt:
        print("Ctrl+C")
    finally:
        if video is not None:
            video.release()
        if crudo is not None:
            crudo.release()

    dur = time.monotonic() - t0
    confs = np.array(confs) if confs else np.zeros(1)
    umbral = cfg["estimacion"]["confianza_min"]
    lineas = [f"fotogramas: {n} en {dur:.1f} s -> {n / max(dur, 1e-6):.1f} fps (esperado ~30)",
              f"imagen: {forma}",
              f"retraso medio cámara->programa: {1000 * np.mean(retrasos):.0f} ms" if retrasos else "retraso: -",
              f"confianza media: {confs.mean():.2f}; sobre el umbral ({umbral}): {100 * np.mean(confs >= umbral):.0f} %",
              f"carpeta: {carpeta}"]
    open(os.path.join(carpeta, "resumen.txt"), "w").write("\n".join(lineas) + "\n")
    print("\nResumen:\n  " + "\n  ".join(lineas))


if __name__ == "__main__":
    main()
