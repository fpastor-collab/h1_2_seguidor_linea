"""H1-2 REAL con la misma interfaz que sim/robot_sim.py, para que los 5 bloques no cambien.

Dónde corre: en el PC2 del robot (192.168.123.164, usuario `unitree`), NUNCA con sudo (como root el DDS
de Unitree no arranca). La marcha es la de fábrica de Unitree, que corre en el PC1 (cerrado): aquí solo
se le piden velocidades por RPC con LocoClient, como wasd.py y cuadrado.py.

    robot.loco.Move(vx, vy, vyaw)   LocoClient.Move(..., continous_move=False): la orden dura 1 s
    robot.loco.StopMove()           SetVelocity(0, 0, 0, 1 s): se queda de pie, quieto
    robot.camara.esperar_fotograma() -> Fotograma(t, color BGR, profundidad m)   (de camara_servidor.py por ZMQ)
    robot.imu.leer()                 -> Imu(t, quat wxyz, gyro)                   (rt/lowstate, 500 Hz)
    robot.salud()                    -> {motores_ok, lowstate_ok, fsm}

El tiempo es time.monotonic() en todo (fotogramas e IMU) para poder compararlos.
Requisitos en el PC2: ~/teleop_venv (unitree_sdk2py con h1, pyzmq, cv2, numpy, yaml) y PYTHONNOUSERSITE=1.
"""
import json
import math
import os
import re
import subprocess
import threading
import time
from dataclasses import dataclass

import numpy as np

# Topes duros del reto (sección 10): ninguna configuración los puede superar
VX_TOPE, VY_TOPE, VYAW_TOPE = 0.4, 0.2, 0.5
LEE_FSM = "/home/unitree/robotics40/lectores_h1_2/build/lee_fsm"   # solo lectura (GetFsmId); si no está, se omite


@dataclass
class Fotograma:
    t: float
    color: np.ndarray
    profundidad: np.ndarray


@dataclass
class Imu:
    t: float
    quat: np.ndarray
    gyro: np.ndarray


def _rec(v, tope):
    return max(-tope, min(tope, float(v)))


class _Loco:
    def __init__(self, robot):
        self.r = robot

    def Move(self, vx, vy, vyaw, duracion=1.0):
        if self.r.loco_cliente is None:
            raise RuntimeError("marcha no habilitada (simulacro o sin habilitar_marcha())")
        # continous_move=True dejaría la orden sin caducar: nunca. Con False dura 1 s y si este proceso
        # muere el robot se para solo.
        self.r.loco_cliente.Move(_rec(vx, VX_TOPE), _rec(vy, VY_TOPE), _rec(vyaw, VYAW_TOPE),
                                 continous_move=False)

    def StopMove(self):
        if self.r.loco_cliente is not None:
            try:
                self.r.loco_cliente.SetVelocity(0.0, 0.0, 0.0, 1.0)
            except Exception as e:                       # parar no puede lanzar: se intenta lo otro
                print(f"[robot] SetVelocity falló ({e}); StopMove()")
                self.r.loco_cliente.StopMove()


class _Camara:
    """Suscriptor ZMQ de robot/camara_servidor.py. Siempre entrega el fotograma más reciente."""

    def __init__(self, direccion, escala_prof=0.001):
        import zmq
        self.zmq = zmq
        self.sub = zmq.Context.instance().socket(zmq.SUB)
        self.sub.setsockopt(zmq.RCVHWM, 4)
        self.sub.setsockopt(zmq.LINGER, 0)
        self.sub.setsockopt(zmq.SUBSCRIBE, b"")
        self.sub.connect(direccion)
        self.escala = escala_prof

    def esperar_fotograma(self, timeout_s=1.0):
        zmq = self.zmq
        if not self.sub.poll(int(timeout_s * 1000)):
            raise TimeoutError("la cámara no da fotogramas (¿camara.sh en marcha?)")
        partes = self.sub.recv_multipart()
        while True:                                       # descartar lo atrasado: solo el último
            try:
                partes = self.sub.recv_multipart(zmq.NOBLOCK)
            except zmq.Again:
                break
        cab = json.loads(bytes(partes[0]))
        arrs = {n: np.frombuffer(d, dtype=np.dtype(tp)).reshape(forma)
                for (n, forma, tp), d in zip(cab["flujos"], partes[1:])}
        prof = arrs.get("prof")
        prof = prof.astype(np.float32) * self.escala if prof is not None else None
        img = arrs.get("color")
        if img is None:                                   # IR (y8): la percepción trabaja igual con 3 canales
            img = np.repeat(arrs["ir"][:, :, None], 3, axis=2)
        return Fotograma(t=cab["t_rx"], color=img, profundidad=prof)

    def fresco(self, edad_max_s=0.2, timeout_s=3.0):
        """Tras esperar (p. ej. a que se teclee ANDAR) las colas tienen fotogramas viejos: descartarlos."""
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_s:
            f = self.esperar_fotograma(timeout_s)
            if time.monotonic() - f.t < edad_max_s:
                return f
        raise TimeoutError("no llegan fotogramas recientes")


class _ImuDev:
    def __init__(self, robot):
        self.r = robot

    def leer(self):
        msg, t = self.r.ultimo()
        s = msg.imu_state
        return Imu(t=t, quat=np.array(s.quaternion, dtype=float), gyro=np.array(s.gyroscope, dtype=float))


class H1_2Real:
    def __init__(self, iface="eth0", zmq_camara="tcp://127.0.0.1:5556", simulacro=False):
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
        if os.geteuid() == 0:
            raise SystemExit("No lo lances con sudo: el DDS de Unitree no arranca como root.")
        self.iface = iface
        ChannelFactoryInitialize(0, iface)
        self._cerrojo = threading.Lock()
        self._msg, self._t_msg = None, 0.0
        self._sub = ChannelSubscriber("rt/lowstate", LowState_)
        self._sub.Init(self._al_recibir, 10)
        self.loco_cliente = None
        if not simulacro:
            self.habilitar_marcha()
        self.loco, self.imu = _Loco(self), _ImuDev(self)
        self.camara = _Camara(zmq_camara)
        self.deriva = float("nan")                     # solo existe en la simulación

    # ------------------------------------------------------------------ rt/lowstate
    def _al_recibir(self, msg):
        with self._cerrojo:
            self._msg, self._t_msg = msg, time.monotonic()

    def ultimo(self):
        with self._cerrojo:
            return self._msg, self._t_msg

    @property
    def t(self):
        return time.monotonic()

    # ------------------------------------------------------------------ marcha de fábrica (PC1, RPC)
    def habilitar_marcha(self):
        from unitree_sdk2py.h1.loco.h1_loco_client import LocoClient
        self.loco_cliente = LocoClient()
        self.loco_cliente.SetTimeout(10.0)             # con el defecto (1 s) el RPC da error 3104
        self.loco_cliente.Init()

    def leer_fsm(self):
        """FSM por RPC (GetFsmId) con el lector de robotics40, solo lectura. None si no se puede."""
        if not os.path.exists(LEE_FSM):
            return None
        try:
            out = subprocess.run([LEE_FSM, self.iface], capture_output=True, text=True, timeout=15).stdout
            m = re.search(r"GetFsmId\s*->\s*ret=(-?\d+)\s+valor=(-?\d+)", out)
            return int(m.group(2)) if m and int(m.group(1)) == 0 else None
        except Exception:
            return None

    def asentar(self, segundos=0.0):
        """En el real no hay que asentar nada: comprobar que llega rt/lowstate, la cámara y la FSM."""
        t0 = time.monotonic()
        while self.ultimo()[0] is None:
            if time.monotonic() - t0 > 3.0:
                raise SystemExit(f"no llega rt/lowstate por {self.iface}: ¿cable/red del PC2?")
            time.sleep(0.05)
        self.camara.fresco()
        fsm = self.leer_fsm()
        print(f"[robot] rt/lowstate OK, cámara OK, FSM = {fsm if fsm is not None else 'no leída'}")
        if fsm is not None and fsm not in (201, 204):
            raise SystemExit(f"FSM {fsm}: Move no mueve el robot. Pon FSM 201 con el mando (L2 + arriba).")

    def avanzar(self, segundos):
        time.sleep(segundos)

    # ------------------------------------------------------------------ salud
    def salud(self):
        msg, t = self.ultimo()
        if msg is None:
            return {"motores_ok": False, "lowstate_ok": False, "fsm": None}
        fallos = [i for i, m in enumerate(msg.motor_state[:27]) if m.motorstate != 0]
        return {"motores_ok": not fallos, "motores_en_fallo": fallos,
                "lowstate_ok": time.monotonic() - t < 0.2, "fsm": None}

    def verdad(self):
        return {}                                      # no hay verdad de terreno en el robot real

    def cerrar(self):
        self.loco.StopMove()
