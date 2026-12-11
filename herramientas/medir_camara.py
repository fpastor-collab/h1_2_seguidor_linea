"""Hito 1 / preguntas 6.1: medir la geometría de la cámara con la profundidad (sin cinta métrica).

1. Robot de pie: ajusta un plano (RANSAC) a la nube de profundidad del suelo -> altura e inclinación.
2. Robot andando recto: repite por fotograma -> cuánto oscila la inclinación y a qué frecuencia.
3. Calcula la zona ciega, el alcance y sugiere máscaras para las partes del propio robot.

Uso:  python3 herramientas/medir_camara.py            (escribe el resultado en datos/medida_camara.json)
"""
import json
import math
import os
import sys

import numpy as np
import yaml

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
from sim import escena, robot_sim  # noqa: E402

FX = FY = 603.6
CX, CY = 319.5, 239.5


def nube(prof, paso=8):
    v, u = np.mgrid[0:prof.shape[0]:paso, 0:prof.shape[1]:paso]
    z = prof[v, u]
    ok = z > 0.1
    u, v, z = u[ok], v[ok], z[ok]
    return np.stack([(u - CX) / FX * z, (v - CY) / FY * z, z], 1), u, v


def plano_ransac(P, rng, it=40, tol=0.01):
    mejor = None
    for _ in range(it):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        dentro = np.abs((P - a) @ n) < tol
        if mejor is None or dentro.sum() > mejor.sum():
            mejor = dentro
    Q = P[mejor]
    c = Q.mean(0)
    n = np.linalg.svd(Q - c)[2][-1]
    if n @ c > 0:
        n = -n                         # normal hacia la cámara (= "arriba" en el marco de la cámara)
    h = -(n @ c)
    th = math.atan2(-n[2], -n[1])      # inclinación hacia abajo del eje óptico
    roll = math.atan2(n[0], -n[1])
    return h, th, roll, mejor


def main():
    cfg = yaml.safe_load(open(os.path.join(RAIZ, "sim", "sim.yaml")))
    rng = np.random.default_rng(1)
    s = robot_sim.H1_2Sim(cfg, escena.pista_nivel1(10), semilla=1)
    s.asentar(2.0)

    def medir(n):
        out = []
        for _ in range(n):
            f = s.camara.esperar_fotograma()
            P, u, v = nube(f.profundidad)
            h, th, roll, dentro = plano_ransac(P, rng)
            r, p, _ = robot_sim.quat_a_rpy(s.imu.leer().quat)
            out.append((f.t, h, th, roll, r, p))
            ultimo = (f, P, u, v, dentro)
        return np.array(out), ultimo

    quieto, (f, P, u, v, dentro) = medir(30)
    h, th = quieto[:, 1].mean(), quieto[:, 2].mean()
    r_imu0, p_imu0 = quieto[:, 4].mean(), quieto[:, 5].mean()

    # partes del propio robot: cerca y fuera del plano del suelo
    propio = (~dentro) & (P[:, 2] < 1.2)
    cajas = []
    for lado in (u < 320, u >= 320):
        sel = propio & lado
        if sel.sum() > 20:
            cajas.append([int(u[sel].min()) - 8, int(v[sel].min()) - 8, int(u[sel].max()) + 8, 480])

    # andando recto
    for _ in range(10):
        s.loco.Move(0.3, 0, 0)
        s.avanzar(0.1)
    andando = []
    for k in range(150):
        if k % 3 == 0:
            s.loco.Move(0.3, 0, 0)
        a, _ = medir(1)
        andando.append(a[0])
    andando = np.array(andando)
    th_w = np.degrees(andando[:, 2])
    fr = np.fft.rfftfreq(len(th_w), 1 / 30)
    esp = np.abs(np.fft.rfft(th_w - th_w.mean()))
    f_osc = fr[1:][np.argmax(esp[1:])]

    # "con cinta": distancia horizontal cámara -> centro de los pies (en sim, de la verdad)
    cam = s.d.site_xpos[s.m.site("d435i").id][:2]
    pies = s.d.xpos[s.pies].mean(0)[:2]
    yaw = s.verdad()["yaw"]
    dx, dy = cam - pies
    x_cam = dx * math.cos(yaw) + dy * math.sin(yaw)
    y_cam = -dx * math.sin(yaw) + dy * math.cos(yaw)

    vfov = 2 * math.atan(240 / FY)
    ciega = h / math.tan(th + vfov / 2) + x_cam
    alcance = h / math.tan(th - vfov / 2) + x_cam if th > vfov / 2 else float("inf")
    # alcance útil: la cinta de 5 cm ocupa >= 4 px de ancho
    util = FX * 0.05 / 4

    res = {
        "altura_m": round(h, 3), "inclinacion_deg": round(math.degrees(th), 2),
        "roll_cam_deg": round(math.degrees(quieto[:, 3].mean()), 2),
        "roll_imu_ref_deg": round(math.degrees(r_imu0), 2), "pitch_imu_ref_deg": round(math.degrees(p_imu0), 2),
        "x_respecto_pies_m": round(x_cam, 3), "y_respecto_pies_m": round(y_cam, 3),
        "fov_vertical_color_deg": round(math.degrees(vfov), 1),
        "fov_vertical_ir_deg (fy=378.8)": round(math.degrees(2 * math.atan(240 / 378.8)), 1),
        "zona_ciega_hasta_m (desde los pies)": round(ciega, 2),
        "suelo_visible_hasta_m": round(alcance, 2),
        "alcance_util_cinta_4px_m": round(util, 1),
        "andando_inclinacion_media_deg": round(float(th_w.mean()), 2),
        "andando_inclinacion_pico_pico_deg": round(float(np.ptp(th_w)), 2),
        "andando_altura_pico_pico_m": round(float(np.ptp(andando[:, 1])), 3),
        "andando_frecuencia_oscilacion_hz": round(float(f_osc), 2),
        "mascaras_sugeridas": cajas,
    }
    os.makedirs(os.path.join(RAIZ, "datos"), exist_ok=True)
    with open(os.path.join(RAIZ, "datos", "medida_camara.json"), "w") as fh:
        json.dump(res, fh, indent=2, ensure_ascii=False)
    for k, v in res.items():
        print(f"  {k:45s} {v}")
    s.cerrar()


if __name__ == "__main__":
    main()
