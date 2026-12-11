"""Pregunta 6.3.1: respuesta a un escalón de vyaw medida con la IMU (como la deriva en cuadrado.py).

    python3 herramientas/escalon_vyaw.py --vyaw 0.3 --vx 0.2

Manda Move(vx, 0, 0) unos segundos, luego el escalón Move(vx, 0, vyaw), registra el gyro z a 100 Hz
y calcula: retardo hasta empezar a girar (10 % del valor final), tiempo de subida (10->90 %),
velocidad final real frente a la pedida. Guarda datos/escalon_vyaw.csv.
"""
import argparse
import math
import os
import sys

import numpy as np
import yaml

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
from sim import escena, robot_sim  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vyaw", type=float, default=0.3)
    ap.add_argument("--vx", type=float, default=0.2)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(os.path.join(RAIZ, "sim", "sim.yaml")))
    s = robot_sim.H1_2Sim(cfg, escena.pista_nivel1(0), semilla=3)
    s.asentar(2.0)
    reg = []

    def tramo(seg, cmd):
        n = int(seg * 100)
        for k in range(n):
            if k % 10 == 0:
                s.loco.Move(*cmd)
            s.avanzar(0.01)
            imu = s.imu.leer()
            reg.append((s.t, cmd[2], imu.gyro[2], robot_sim.quat_a_rpy(imu.quat)[2]))

    tramo(4.0, (a.vx, 0, 0))
    t_esc = s.t
    tramo(6.0, (a.vx, 0, a.vyaw))
    R = np.array(reg)
    np.savetxt(os.path.join(RAIZ, "datos", "escalon_vyaw.csv"), R, delimiter=",",
               header="t,vyaw_pedida,gyro_z,yaw", comments="")
    # el gyro oscila con el paso: se filtra con media móvil de un periodo de marcha (0.8 s)
    w = 80
    g = np.convolve(R[:, 2], np.ones(w) / w, mode="same")
    t = R[:, 0] - t_esc
    base = g[(t > -2.5) & (t < -0.5)].mean()
    final = g[(t > 3) & (t < 5)].mean()
    paso = final - base
    t10 = t[(t > 0) & ((g - base) / paso > 0.1)][0]
    t90 = t[(t > 0) & ((g - base) / paso > 0.9)][0]
    # yaw (sin filtrar) es más limpio para el arranque: primer instante en que se separa de la tendencia
    print(f"pedido {a.vyaw:.2f} rad/s, real {paso:.3f} rad/s ({100*paso/a.vyaw:.0f} %), deriva previa {math.degrees(base):+.2f}°/s")
    print(f"empieza a girar (10 %): {t10:.2f} s   subida 10-90 %: {t90 - t10:.2f} s   (el filtro de 0.8 s añade ~0.4 s)")
    s.cerrar()


if __name__ == "__main__":
    main()
