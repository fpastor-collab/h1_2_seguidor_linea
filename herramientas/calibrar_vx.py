"""Pregunta 6.3: velocidad real frente a la pedida (vx), para la odometría a estima.
Manda Move(vx, 0, 0) a varias velocidades y mide la velocidad media en régimen (verdad de la sim;
en el robot real se mide con cinta y cronómetro). Escribe datos/calibracion_vx.json."""
import json, os, sys
import numpy as np, yaml
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
from sim import escena, robot_sim  # noqa: E402

cfg = yaml.safe_load(open(os.path.join(RAIZ, "sim", "sim.yaml")))
cfg["marcha"]["deriva_rumbo_deg_s"] = 0.0
res = {}
for vx in (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4):
    s = robot_sim.H1_2Sim(cfg, escena.pista_nivel1(0, 2.0), semilla=0)
    s.asentar(2.0)
    for k in range(30):
        s.loco.Move(vx, 0, 0); s.avanzar(0.1)          # 3 s para llegar a régimen
    p0, t0 = np.array([s.verdad()["x"], s.verdad()["y"]]), s.t
    for k in range(40):
        s.loco.Move(vx, 0, 0); s.avanzar(0.1)
    p1 = np.array([s.verdad()["x"], s.verdad()["y"]])
    res[vx] = round(float(np.linalg.norm(p1 - p0) / (s.t - t0)), 3)
    print(f"pedida {vx:.2f} -> real {res[vx]:.3f} m/s ({100*res[vx]/vx:.0f} %)")
    s.cerrar()
json.dump({"vx_pedida": list(res), "vx_real": list(res.values())},
          open(os.path.join(RAIZ, "datos", "calibracion_vx.json"), "w"), indent=2)
