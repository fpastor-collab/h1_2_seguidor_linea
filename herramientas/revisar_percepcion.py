"""Pasa la percepción actual por el video crudo de una tirada real y resume, cada 2 s, confianza, puntos y
barra; con --mosaico guarda 9 fotogramas dibujados.  python3 herramientas/revisar_percepcion.py <base> --nivel N"""
import argparse, os, sys
import cv2, numpy as np
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
from robot.probar_camara import cargar_cfg, dibujar  # noqa: E402
from seguidor.percepcion import Percepcion  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("base"); ap.add_argument("--nivel", type=int, default=2)
ap.add_argument("--mosaico", nargs="*", type=float); ap.add_argument("--salida", default="mosaico.png")
a = ap.parse_args()
cfg = cargar_cfg()
cfg["percepcion"]["detectar_esquina"] = a.nivel == 4
if a.nivel == 3:
    cfg["percepcion"]["cinta_saltos_hueco"] = 1
    cfg["percepcion"]["cinta_corte_t_m"] = 0.12     # parar el recorrido en la T de la barra
per = Percepcion(cfg)
cap = cv2.VideoCapture(a.base + "_crudo.mp4")
filas, ims, i = [], [], 0
want = sorted(a.mosaico or [])
while True:
    ok, f = cap.read()
    if not ok:
        break
    m = per.procesar(f, i / 30)
    filas.append((i / 30, m.confianza, len(m.puntos), m.barra_x if m.barra_x is not None else np.nan, m.ms))
    if want and i / 30 >= want[0]:
        im = dibujar(f, m)
        P = [(int(q[2]), int(q[3])) for q in m.puntos]
        for p0, p1 in zip(P[:-1], P[1:]):
            cv2.line(im, p0, p1, (255, 0, 255), 2)
        im = cv2.resize(im, (400, 300)); cv2.putText(im, f"{i/30:.1f}s", (330, 290), 0, 0.6, (0, 255, 255), 2)
        ims.append(im); want.pop(0)
    i += 1
r = np.array(filas)
for t0 in np.arange(0, r[-1, 0] + 1e-9, 2.0):
    s = r[(r[:, 0] >= t0) & (r[:, 0] < t0 + 2)]
    b = s[:, 3]; nb = np.isfinite(b).sum()
    print(f"{t0:5.0f}s conf {s[:,1].mean():.2f} pts {s[:,2].mean():4.1f} barra {nb:2d}/{len(s)} "
          + (f"{np.nanmin(b):.2f}-{np.nanmax(b):.2f} m" if nb else ""))
print(f"percepción: {r[:,4].mean():.1f} ms medio, {r[:,4].max():.1f} ms máx")
if ims:
    while len(ims) % 3:
        ims.append(np.zeros_like(ims[0]))
    cv2.imwrite(a.salida, np.vstack([np.hstack(ims[k:k + 3]) for k in range(0, len(ims), 3)]))
