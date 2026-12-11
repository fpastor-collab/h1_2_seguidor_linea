"""Tirada del seguidor de línea del H1-2 en simulación.

    python3 correr.py --nivel 1 --ver --camara            # visor 3D + ventana de la cámara
    python3 correr.py --nivel 1 --escala 0.5               # primera tirada de cada nivel: a la mitad
    python3 correr.py --nivel 1 --simulacro                # calcula y registra pero no envía Move
    python3 correr.py --nivel 1 --sin-confirmar --video    # sin teclear ANDAR, graba vídeo de la cámara

Lazo: un ciclo por fotograma (30 Hz). Percepción -> Estimación -> Control -> Supervisor -> Move.
Registro en datos/tirada_<nivel>_<fecha>.csv/.json (métricas de la sección 9 + verdad de la sim).
"""
import argparse
import datetime
import math
import os
import sys
import traceback

import cv2
import numpy as np
import yaml

RAIZ = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, RAIZ)
from seguidor.control import Control  # noqa: E402
from seguidor.estimacion import Estimador  # noqa: E402
from seguidor.percepcion import Percepcion  # noqa: E402
from seguidor.registro import Registro  # noqa: E402
from seguidor.supervisor import EMERGENCIA, FIN, GIRO_ESQUINA, Supervisor  # noqa: E402
from seguidor.geometria import quat_a_rpy  # noqa: E402


def dibujar(img, med, est, sup, orden, cam, R):
    img = img.copy()
    for v in sorted({q[3] for q in med.puntos} | {q[3] for q in med.puntos_barra}):
        cv2.line(img, (0, int(v)), (12, int(v)), (200, 200, 0), 1)
    for q in med.puntos:
        cv2.circle(img, (int(q[2]), int(q[3])), 5, (0, 255, 0), 2)
    for q in med.puntos_barra:
        cv2.circle(img, (int(q[2]), int(q[3])), 5, (0, 0, 255), 2)
    for q in med.puntos_esquina:
        cv2.circle(img, (int(q[2]), int(q[3])), 5, (255, 160, 0), 2)
    P = est.camino_robot()
    if P is not None:
        u, v = cam.suelo_a_pixel(P[:, 0], P[:, 1], R)
        pts = [(int(a), int(b)) for a, b in zip(u, v) if np.isfinite(a) and -1e4 < a < 1e4 and -1e4 < b < 1e4]
        for a, b in zip(pts, pts[1:]):
            cv2.line(img, a, b, (255, 0, 255), 1)
    if est.mira is not None:
        mu, mv = cam.suelo_a_pixel(np.array([est.mira[0]]), np.array([est.mira[1]]), R)
        if np.isfinite(mu[0]) and 0 <= mu[0] < 640 and 0 <= mv[0] < 480:
            cv2.drawMarker(img, (int(mu[0]), int(mv[0])), (255, 0, 255), cv2.MARKER_CROSS, 14, 2)
    txt = [f"{sup.estado}  camino {est.adelante_m:.1f} m", f"conf {med.confianza:.2f}  d {est.d:+.3f} m  psi {math.degrees(est.psi):+.1f} deg",
           f"vx {orden[0]:.2f} vy {orden[1]:+.2f} vyaw {orden[2]:+.2f}",
           f"barra {'-' if est.barra_x is None else f'{est.barra_x:.2f} m'}"
           f"  esquina {'-' if est.esquina_x is None else f'{est.esquina_x:.2f} m'}"]
    for i, s in enumerate(txt):
        cv2.putText(img, s, (10, 20 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nivel", type=int, default=1)
    ap.add_argument("--ver", action="store_true", help="visor 3D de MuJoCo (tiempo real)")
    ap.add_argument("--camara", action="store_true", help="ventana con la imagen y la detección")
    ap.add_argument("--video", action="store_true", help="guarda la vista de la cámara en datos/")
    ap.add_argument("--simulacro", action="store_true")
    ap.add_argument("--escala", type=float, default=None, help="1.0 en sim; en el robot 0.5 salvo que se pida")
    ap.add_argument("--semilla", type=int, default=None)
    ap.add_argument("--sortear-signo", action="store_true", help="desalineación de ±10° al azar")
    ap.add_argument("--sin-confirmar", action="store_true")
    ap.add_argument("--max-t", type=float, default=90.0)
    ap.add_argument("--robot", action="store_true", help="H1-2 REAL (en el PC2): marcha de fábrica por LocoClient")
    ap.add_argument("--iface", default="eth0")
    a = ap.parse_args()

    if a.escala is None:
        a.escala = 0.5 if a.robot else 1.0       # reto, sec. 10: primeras tiradas a la mitad
    cfg = yaml.safe_load(open(os.path.join(RAIZ, "seguidor", "config.yaml")))
    if a.robot:
        # en el real: geometría y marcha medidas en el robot sobrescriben las de la simulación
        extra = yaml.safe_load(open(os.path.join(RAIZ, "seguidor", "config_robot.yaml")))
        for sec, vals in extra.items():
            cfg.setdefault(sec, {}).update(vals)
        from robot.robot_real import H1_2Real
        robot = H1_2Real(iface=a.iface, simulacro=a.simulacro)
        desal = float("nan")
        pista = {"nombre": f"real_nivel{a.nivel}", "rumbo_salida": float("nan")}
    else:
        from sim import escena, robot_sim      # solo en el PC: importa MuJoCo, que el PC2 no tiene
        cfg_sim = yaml.safe_load(open(os.path.join(RAIZ, "sim", "sim.yaml")))
        rng = np.random.default_rng(a.semilla)
        desal = cfg_sim["pista"]["desalineacion_deg"] * (rng.choice([-1, 1]) if a.sortear_signo else 1)
        pista = (escena.pista_nivel1(desal, cfg_sim["pista"]["largo_m"]) if a.nivel == 1
                 else escena.PISTAS[a.nivel](**cfg_sim[f"nivel{a.nivel}"]))
        robot = robot_sim.H1_2Sim(cfg_sim, pista, ver=a.ver, semilla=a.semilla)

    if a.nivel == 3:                              # el hueco de la S parte la cinta en dos manchas
        cfg["percepcion"]["cinta_saltos_hueco"] = 1
        cfg["percepcion"]["cinta_corte_t_m"] = 0.12     # parar el recorrido en la T de la barra
        cfg["estimacion"]["barra_tras_s_ida_deg"] = 120.0   # la barra solo al final de la S (ida y vuelta)
        cfg["estimacion"]["barra_tras_s_vuelta_deg"] = 60.0
        cfg["estimacion"]["deriva_vyaw_max"] = 0.08      # en las curvas el observador de deriva metía ruido
        cfg["control"]["k_pp"] = 1.25                     # la 2.ª curva real se quedó corta con 1.0
        cfg["estimacion"]["fusion_conservar_m"] = 0.03    # 2.ª tanda real: la zona ciega era una cuerda (robot por dentro)
        cfg["estimacion"]["barra_aceptar_max_m"] = 1.5     # 4 dic: una cinta a 2.6 m se tomó por la barra
        cfg["estimacion"]["rellenar_ciega"] = True        # ... y se rellena con el arco visto: el estimador ya ve el desvío
    if a.nivel == 4:                              # sim 2026-12-04: el recorrido de la cinta doblaba la esquina y el
        cfg["percepcion"]["cinta_corte_t_m"] = 0.12     # robot giraba antes de tiempo: parar el recorrido en la esquina
    if a.nivel == 4:                              # robot real (5 dic): el barrido por filas veía la esquina solo a
        cfg["percepcion"]["esquina_suelo"] = True     # 1.4-1.7 m; en el suelo se ve de 2.2 m a 0.6 m
        cfg["estimacion"]["esquina_solo_una"] = True
        cfg["estimacion"]["barra_tras_esquina"] = True
        cfg["estimacion"]["prolongar_con_m"] = 0.5       # 3.ª tirada real: giro de 44° de más al final
        cfg["estimacion"]["esquina_dir_ajuste"] = True   # ... y dirección de llegada torcida ~30° antes de la esquina
        cfg["estimacion"]["fusion_cortar_giro_deg"] = 45.0  # ... vistas que se iban de lado torcían el final del camino
        cfg["estimacion"]["barra_salto_max_m"] = 0.8     # tras la esquina no hay otras cintas: dejar corregir la barra
        cfg["supervisor"]["parar_a_m"] = 0.15            # 4.ª tirada real: se pasó un poco de la barra (sim: 17 cm)
        cfg["percepcion"]["barra_suelo"] = True          # 5.ª tirada real: la barra se perdía a 1.5 m (se veía inclinada)
        cfg["estimacion"]["barra_margen_m"] = -0.06      # ... y el trazado entraba por el brazo de la barra (giro al final)
        cfg["control"]["vy_max"] = 0.12                  # 2.ª tirada real: menos paso lateral (0.06 m/s a escala 0.5)
        cfg["control"]["k_vy"] = 0.8
        cfg["supervisor"]["aprox_max_giro_deg"] = 50.0  # tras la esquina puede tener que girar ~30° para volver a la cinta
    if a.nivel != 4:                              # la esquina es solo del nivel 4: en el robot real un mueble
        cfg["percepcion"]["detectar_esquina"] = False   # dio una esquina falsa al final del nivel 1 (2026-12-02)
    per, est, ctl = Percepcion(cfg), Estimador(cfg), Control(cfg, escala=a.escala)
    sup = Supervisor(cfg, robot.loco, simulacro=a.simulacro)
    nombre = f"{'real' if a.robot else 'tirada'}_n{a.nivel}_{datetime.datetime.now():%Y%m%d_%H%M%S}"
    reg = Registro(os.path.join(RAIZ, "datos"), nombre,
                   {"nivel": a.nivel, "escala": a.escala, "simulacro": a.simulacro, "desalineacion_deg": desal,
                    "deriva_sim_deg_s": round(math.degrees(robot.deriva), 2), "semilla": a.semilla})
    video = crudo = None

    print(f"Nivel {a.nivel}: {pista['nombre']}" + ("" if a.robot else
          f", línea a {math.degrees(pista['rumbo_salida']):+.0f}° del robot, deriva sim {math.degrees(robot.deriva):+.1f}°/s"))
    robot.asentar(2.0)
    if a.robot and a.sin_confirmar:
        raise SystemExit("En el robot real siempre hay que teclear ANDAR (reto, sección 10).")
    aviso = ("ROBOT REAL" + (" en SIMULACRO (no se manda Move)" if a.simulacro else ", VA A ANDAR")
             + ". Operador con L2+B listo, FSM 201, franja de 1.5 m libre." if a.robot else "Robot en FSM 201 (sim).")
    if not a.sin_confirmar and input(f"{aviso} Escribe ANDAR para empezar: ").strip() != "ANDAR":
        print("Cancelado.")
        return
    if a.robot:
        robot.camara.fresco()          # tras esperar al teclado, descartar los fotogramas viejos

    orden = (0.0, 0.0, 0.0)
    t_prev = None
    t_inicio = None
    try:
        while True:
            f = robot.camara.esperar_fotograma()
            imu = robot.imu.leer()
            roll, pitch, yaw = quat_a_rpy(imu.quat)
            dt = 0.0 if t_prev is None else f.t - t_prev
            t_prev = f.t

            if not sup.vigilar(imu.t, f.t, roll, pitch, robot.salud()):
                pass
            pred = est.camino_robot() if est.valida else None
            med = per.procesar(f.color, f.t, roll, pitch, prediccion=pred)
            est.actualizar(med, yaw, orden)
            propuesta = ctl.calcular(est, dt)
            orden = sup.decidir(f.t, est, med, propuesta)
            if sup.estado in (FIN, EMERGENCIA):
                ctl.parar()
                orden = (0.0, 0.0, 0.0)
            elif sup.estado == GIRO_ESQUINA:
                ctl.parar()                      # al acabar el giro, el control arranca de cero

            v = robot.verdad()
            reg.fila(t=f.t, estado=sup.estado, m_desp=med.desplazamiento, m_ang=med.angulo, m_curv=med.curvatura,
                     m_conf=med.confianza, m_n=len(med.puntos), e_kcam=est.kappa_camino, m_barra=med.barra_x if med.barra_x is not None else float("nan"),
                     m_ms=med.ms, e_d=est.d, e_psi=est.psi, e_kappa=est.kappa,
                     e_barra=est.barra_x if est.barra_x is not None else float("nan"),
                     e_v=est.v_est if est.v_est is not None else float("nan"),
                     m_esq=med.esquina_x if med.esquina_x is not None else float("nan"),
                     e_esq=est.esquina_x if est.esquina_x is not None else float("nan"),
                     vx=orden[0], vy=orden[1], vyaw=orden[2], roll=roll, pitch=pitch, yaw=yaw,
                     **{"v_" + k: val for k, val in v.items()})   # verdad: solo en la simulación

            if a.video:                          # imagen cruda, para reajustar la percepción fuera de línea
                if crudo is None:
                    crudo = cv2.VideoWriter(f"{reg.base}_crudo.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 30,
                                            (f.color.shape[1], f.color.shape[0]))
                crudo.write(f.color)
            if a.camara or a.video:
                img = dibujar(f.color, med, est, sup, orden, per.cam, per.cam.con_imu(roll, pitch))
                if a.camara:
                    cv2.imshow("D435i (sim)", img)
                    if cv2.waitKey(1) & 0xFF == 27:
                        raise KeyboardInterrupt("ESC")
                if a.video:
                    if video is None:
                        video = cv2.VideoWriter(f"{reg.base}.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 30, (640, 480))
                    video.write(img)

            if sup.estado in (FIN, EMERGENCIA):
                robot.avanzar(1.5)            # que se vea dónde se queda
                break
            if t_inicio is None:
                t_inicio = f.t
            if f.t - t_inicio > a.max_t:           # relativo: en el robot f.t es time.monotonic() del PC2
                sup.emergencia(f.t, "tiempo máximo de la tirada")
                break
    except KeyboardInterrupt as e:
        sup.emergencia(robot.t, f"Ctrl+C / {e}")
    except Exception:
        traceback.print_exc()
        sup.emergencia(robot.t, "excepción no controlada")
    finally:
        robot.loco.StopMove()
        if video is not None:
            video.release()
        if crudo is not None:
            crudo.release()
        v = robot.verdad()
        if reg.filas:
            reg.filas[-1].update({"v_" + k: val for k, val in v.items()})
        res = reg.cerrar(cfg["estimacion"]["confianza_min"])
        robot.cerrar()
        cv2.destroyAllWindows()
        print("\nResumen:", reg.base + ".json")
        for k, val in res.items():
            print(f"  {k:40s} {val}")


if __name__ == "__main__":
    main()
