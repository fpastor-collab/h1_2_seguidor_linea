"""H1-2 simulado con la misma "forma" que el robot real para el seguidor:

    robot.loco.Move(vx, vy, vyaw)   # como LocoClient: la orden dura 1 s si no se renueva
    robot.loco.StopMove()
    robot.camara.esperar_fotograma() -> Fotograma(t, color BGR uint8, profundidad float32 m)
    robot.imu.leer()                 -> Imu(t, quat wxyz, gyro rad/s)   (torso)
    robot.salud()                    -> dict

Debajo: MuJoCo a 500 Hz + la política de marcha preentrenada de unitree_rl_gym (LSTM, 50 Hz),
que hace de "control de marcha de Unitree" (el equipo no escribe las piernas).
Imperfecciones configurables (sim.yaml): retardo del RPC, deriva de rumbo, ruido de cámara.
El tiempo es simulado: esperar_fotograma() avanza la física hasta el siguiente fotograma.
"""
import collections
import math
import os
import time
from dataclasses import dataclass

import mujoco
import mujoco.viewer
import numpy as np

from . import escena

AQUI = os.path.dirname(os.path.abspath(__file__))


# ----------------------------------------------------------------------------- política de marcha
class PoliticaMarcha:
    """motion.pt de unitree_rl_gym (h1_2) reimplementado en numpy."""
    KPS = np.array([200, 200, 200, 300, 40, 40] * 2, dtype=np.float64)
    KDS = np.array([2.5, 2.5, 2.5, 4, 2, 2] * 2, dtype=np.float64)
    Q0 = np.array([0, -0.16, 0.0, 0.36, -0.2, 0.0] * 2, dtype=np.float64)
    CMD_ESCALA = np.array([2.0, 2.0, 0.25])
    PERIODO = 0.8

    def __init__(self):
        w = np.load(os.path.join(AQUI, "modelo", "politica_h1_2.npz"))
        self.w = {k: w[k].astype(np.float64) for k in w.files}
        self.h = np.zeros(64)
        self.c = np.zeros(64)
        self.accion = np.zeros(12)

    def __call__(self, obs):
        w = self.w
        g = w["w_ih"] @ obs + w["b_ih"] + w["w_hh"] @ self.h + w["b_hh"]
        i, f, gg, o = np.split(g, 4)
        sig = lambda x: 1 / (1 + np.exp(-x))
        self.c = sig(f) * self.c + sig(i) * np.tanh(gg)
        self.h = sig(o) * np.tanh(self.c)
        z = w["w1"] @ self.h + w["b1"]
        z = np.where(z > 0, z, np.exp(np.minimum(z, 0)) - 1)    # ELU
        self.accion = w["w2"] @ z + w["b2"]
        return self.accion

    def observacion(self, d, cmd, t):
        q, dq = d.qpos[7:19], d.qvel[6:18]
        qw, qx, qy, qz = d.qpos[3:7]
        grav = np.array([2 * (-qz * qx + qw * qy), -2 * (qz * qy + qw * qx), 1 - 2 * (qw * qw + qz * qz)])
        fase = (t % self.PERIODO) / self.PERIODO
        return np.concatenate([d.qvel[3:6] * 0.25, grav, cmd * self.CMD_ESCALA, q - self.Q0, dq * 0.05,
                               self.accion, [math.sin(2 * math.pi * fase), math.cos(2 * math.pi * fase)]])


# ----------------------------------------------------------------------------- tipos de datos
@dataclass
class Fotograma:
    t: float
    color: np.ndarray
    profundidad: np.ndarray


@dataclass
class Imu:
    t: float
    quat: np.ndarray     # w x y z
    gyro: np.ndarray     # rad/s, marco del torso


from seguidor.geometria import quat_a_rpy  # noqa: E402,F401  (antes vivía aquí)


# ----------------------------------------------------------------------------- robot
class _Loco:
    LIM = ((-0.8, 1.0), (-0.5, 0.5), (-0.5, 0.5))   # lo que recorta el propio robot (capacitación, mód. 1)

    def __init__(self, sim):
        self.sim = sim

    def Move(self, vx, vy, vyaw, duracion=1.0):
        v = [min(max(float(a), lo), hi) for a, (lo, hi) in zip((vx, vy, vyaw), self.LIM)]
        self.sim._encolar(np.array(v), duracion)

    def StopMove(self):
        self.sim._encolar(np.zeros(3), 1e9)


class _Camara:
    def __init__(self, sim):
        self.sim = sim

    def esperar_fotograma(self):
        return self.sim._siguiente_fotograma()


class _ImuDev:
    def __init__(self, sim):
        self.sim = sim

    def leer(self):
        return self.sim._leer_imu()


class H1_2Sim:
    def __init__(self, cfg, pista, ver=False, semilla=None):
        self.cfg = cfg
        self.pista = pista
        self.rng = np.random.default_rng(semilla)
        cam = cfg["camara"]
        ruta = escena.escribir_escena(pista, cam, cuadro_salida=cfg["pista"]["cuadro_salida"],
                                      sombras=cfg["render"]["sombras"], iluminacion=cfg.get("iluminacion"),
                                      materiales=cfg.get("materiales"))
        self.m = mujoco.MjModel.from_xml_path(ruta)
        self.d = mujoco.MjData(self.m)
        self.dt = 0.002
        self.m.opt.timestep = self.dt
        self.pol = PoliticaMarcha()
        self.q_obj = PoliticaMarcha.Q0.copy()
        self.paso = 0

        # órdenes: cola con retardo + orden vigente con caducidad
        self.cola = collections.deque()
        self.cmd = np.zeros(3)
        self.cmd_caduca = 0.0
        self.retardo = cfg["marcha"]["retardo_move_s"]
        mc = cfg["marcha"]
        deriva = math.radians(mc["deriva_rumbo_deg_s"])
        signo = {"izquierda": 1, "derecha": -1}.get(mc.get("deriva_signo", "sortear"))
        self.deriva = deriva * (signo if signo is not None else self.rng.choice([-1, 1]))
        self.diagonal = math.tan(math.radians(mc.get("avance_diagonal_deg", 0.0)))   # + = a la izquierda
        self.ganancia_vx = mc.get("ganancia_vx", 1.0)

        # cámara
        self.ancho, self.alto = cam["ancho"], cam["alto"]
        self.periodo_cam = 1.0 / cam["fps"]
        self.t_cam = 0.0
        self.render = mujoco.Renderer(self.m, self.alto, self.ancho)
        self.cam_id = self.m.camera("d435i").id
        self.ruido_color = cfg["camara"]["ruido_color"]
        self.ir = cfg["camara"].get("flujo", "color") == "ir"
        self.ruido_prof = cfg["camara"]["ruido_profundidad_rel"]

        self.torso = self.m.body("torso_link").id
        self.pies = [self.m.body("left_ankle_roll_link").id, self.m.body("right_ankle_roll_link").id]

        # visor opcional (tiempo real)
        self.visor = None
        if ver:
            self.visor = mujoco.viewer.launch_passive(self.m, self.d)
            self.visor.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            self.visor.cam.trackbodyid = self.torso
            self.visor.cam.distance = 4.0
        self._t_real0 = time.time()

        mujoco.mj_forward(self.m, self.d)
        self.loco, self.camara, self.imu = _Loco(self), _Camara(self), _ImuDev(self)

    # ------------------------------------------------------------------ física
    @property
    def t(self):
        return self.d.time

    def _encolar(self, v, duracion):
        self.cola.append((self.t + self.retardo, v, duracion))

    def _paso(self):
        d = self.d
        while self.cola and self.cola[0][0] <= self.t:
            _, v, dur = self.cola.popleft()
            self.cmd, self.cmd_caduca = v, self.t + dur
        if self.t > self.cmd_caduca:
            self.cmd = np.zeros(3)                       # la orden caduca: el robot se para solo
        if self.paso % 10 == 0:
            cmd = self.cmd.copy()
            # perfil de la marcha real: avanza más de lo pedido y en diagonal
            cmd[1] += self.diagonal * cmd[0]
            cmd[0] *= self.ganancia_vx
            if np.any(np.abs(self.cmd) > 1e-3):
                cmd[2] += self.deriva                   # deriva de rumbo, solo al andar
            self.q_obj = self.pol(self.pol.observacion(d, cmd, self.t)) * 0.25 + PoliticaMarcha.Q0
        tau = (self.q_obj - d.qpos[7:19]) * PoliticaMarcha.KPS - d.qvel[6:18] * PoliticaMarcha.KDS
        d.ctrl[:] = tau
        mujoco.mj_step(self.m, d)
        self.paso += 1
        if self.visor is not None and self.paso % 8 == 0:
            if not self.visor.is_running():
                raise KeyboardInterrupt("visor cerrado")
            self.visor.sync()
            adelanto = self.t - (time.time() - self._t_real0)
            if adelanto > 0:
                time.sleep(adelanto)

    def avanzar(self, segundos):
        fin = self.t + segundos
        while self.t < fin:
            self._paso()

    def asentar(self, segundos=2.0):
        """Deja al robot de pie, marchando en el sitio, antes de empezar (como FSM 201 recién puesta)."""
        self.avanzar(segundos)
        self.recolocar()
        self.t_cam = self.t

    def recolocar(self, x=0.0, y=0.0, yaw=0.0):
        """Como el operador con el mando: deja los pies en (x, y) y el torso con rumbo `yaw`."""
        d = self.d
        _, _, yaw_act = quat_a_rpy(d.xquat[self.torso])
        a = yaw - yaw_act
        R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        pies = d.xpos[self.pies].mean(axis=0)[:2]
        d.qpos[0:2] = R @ (d.qpos[0:2] - pies) + np.array([x, y])
        qz = np.array([math.cos(a / 2), 0, 0, math.sin(a / 2)])
        res = np.zeros(4)
        mujoco.mju_mulQuat(res, qz, d.qpos[3:7])
        d.qpos[3:7] = res
        d.qvel[0:2] = R @ d.qvel[0:2]
        mujoco.mj_forward(self.m, d)

    # ------------------------------------------------------------------ sensores
    def _siguiente_fotograma(self):
        self.t_cam += self.periodo_cam
        while self.t < self.t_cam:
            self._paso()
        r = self.render
        r.update_scene(self.d, camera=self.cam_id)
        rgb = r.render()
        r.enable_depth_rendering()
        r.update_scene(self.d, camera=self.cam_id)
        prof = r.render().astype(np.float32)
        r.disable_depth_rendering()
        if self.ir:                                     # IR: imagen monocroma (y8), se entrega en 3 canales
            rgb = np.repeat(rgb.mean(axis=2, keepdims=True), 3, axis=2).astype(np.uint8)
        if self.ruido_color > 0:
            rgb = np.clip(rgb + self.rng.normal(0, self.ruido_color, rgb.shape), 0, 255).astype(np.uint8)
        if self.ruido_prof > 0:
            prof = prof * (1 + self.rng.normal(0, self.ruido_prof, prof.shape) * prof).astype(np.float32)
        prof[prof > 10] = 0.0                           # fuera de rango = 0, como la D435i
        return Fotograma(self.t, np.ascontiguousarray(rgb[:, :, ::-1]), prof)

    def _leer_imu(self):
        q = self.d.xquat[self.torso].copy()
        v = np.zeros(6)
        mujoco.mj_objectVelocity(self.m, self.d, mujoco.mjtObj.mjOBJ_BODY, self.torso, v, 1)
        return Imu(self.t, q, v[:3].copy())

    def salud(self):
        caido = self.d.xpos[self.torso][2] < 0.6
        return {"motores_ok": not caido, "fsm": 201}

    # ------------------------------------------------------------------ verdad de terreno (solo sim)
    def verdad(self):
        """Posición real, error lateral de los pies a la línea y distancia (a lo largo) a la barra."""
        p = self.d.xpos[self.pies].mean(axis=0)[:2]
        _, _, yaw = quat_a_rpy(self.d.xquat[self.torso])
        pts = self.pista["puntos"]
        mejor = (1e9, 0.0, 0.0)
        recorrido = 0.0
        total = sum(np.linalg.norm(pts[i + 1] - pts[i]) for i in range(len(pts) - 1))
        for i in range(len(pts) - 1):
            a, b = pts[i], pts[i + 1]
            ab = b - a
            L = np.linalg.norm(ab)
            s = np.clip(np.dot(p - a, ab) / L, 0, L)
            q = a + ab / L * s
            dist = np.linalg.norm(p - q)
            if dist < abs(mejor[0]):
                signo = np.sign(ab[0] * (p - a)[1] - ab[1] * (p - a)[0]) or 1.0
                # a lo largo, sin recortar en el último tramo para medir pasada de barra
                s_libre = np.dot(p - a, ab) / L if i == len(pts) - 2 else s
                mejor = (signo * dist, recorrido + s_libre, 0.0)
            recorrido += L
        return {"x": float(p[0]), "y": float(p[1]), "yaw": yaw,
                "err_lat_pies": float(mejor[0]), "a_barra": float(total - mejor[1]),
                "z_torso": float(self.d.xpos[self.torso][2])}

    def cerrar(self):
        if self.visor is not None:
            self.visor.close()
        self.render.close()
