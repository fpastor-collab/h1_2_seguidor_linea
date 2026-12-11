"""Geometría de la cámara: píxel <-> punto del suelo en el marco del robot.

Marco del robot: origen en el suelo bajo el centro de los pies, x adelante, y izquierda, z arriba.
Cámara (convención OpenCV): x derecha, y abajo, z hacia delante (eje óptico).
Parámetros (seguidor/config.yaml, sección camara): altura h, inclinación th (hacia abajo),
posición horizontal (cx_m, cy_m) respecto de los pies, intrínsecos fx, fy, cx, cy.
Compensación del balanceo: el roll y el pitch del torso (IMU) respecto de los que tenía al medir.
"""
import math

import numpy as np


def _rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


class Camara:
    def __init__(self, cfg):
        c = cfg["camara"]
        self.fx, self.fy, self.cx, self.cy = c["fx"], c["fy"], c["cx"], c["cy"]
        self.h = c["altura_m"]
        self.th = math.radians(c["inclinacion_deg"])
        self.pos = np.array([c["x_respecto_pies_m"], c["y_respecto_pies_m"], self.h])
        self.roll0 = math.radians(c.get("roll_imu_ref_deg", 0.0))
        self.pitch0 = math.radians(c.get("pitch_imu_ref_deg", 0.0))
        self.yaw = math.radians(c.get("yaw_deg", 0.0))
        self.R = self.rotacion(0.0, 0.0)

    def rotacion(self, droll, dpitch):
        s, co = math.sin(self.th), math.cos(self.th)
        R0 = np.array([[0, -s, co], [-1, 0, 0], [0, -co, -s]])   # columnas: ejes de la cámara en el robot
        cz, sz = math.cos(self.yaw), math.sin(self.yaw)
        Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
        return _rx(droll) @ _ry(dpitch) @ Rz @ R0

    def con_imu(self, roll, pitch):
        """Devuelve la rotación compensada con la IMU (radianes)."""
        return self.rotacion(roll - self.roll0, pitch - self.pitch0)

    def pixel_a_suelo(self, u, v, R=None):
        """u, v arrays -> (x, y) en el suelo, NaN si el rayo no toca el suelo."""
        R = self.R if R is None else R
        u = np.asarray(u, float)
        v = np.asarray(v, float)
        rayo = np.stack([(u - self.cx) / self.fx, (v - self.cy) / self.fy, np.ones_like(u)], -1) @ R.T
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(rayo[..., 2] < -1e-6, -self.pos[2] / rayo[..., 2], np.nan)
        return self.pos[0] + t * rayo[..., 0], self.pos[1] + t * rayo[..., 1]

    def suelo_a_pixel(self, x, y, R=None):
        R = self.R if R is None else R
        P = np.stack([np.asarray(x, float), np.asarray(y, float), np.zeros_like(np.asarray(x, float))], -1)
        Pc = (P - self.pos) @ R
        with np.errstate(divide="ignore", invalid="ignore"):
            u = self.fx * Pc[..., 0] / Pc[..., 2] + self.cx
            v = self.fy * Pc[..., 1] / Pc[..., 2] + self.cy
        return np.where(Pc[..., 2] > 0, u, np.nan), np.where(Pc[..., 2] > 0, v, np.nan)

    def fila_de_distancia(self, x):
        """Fila de la imagen donde cae el suelo a distancia x (en el eje del robot, sin balanceo)."""
        return float(self.suelo_a_pixel(np.array([x]), np.array([self.pos[1]]))[1][0])


def quat_a_rpy(q):
    """Cuaternión (w, x, y, z) -> roll, pitch, yaw. Sin MuJoCo: lo usa también el robot real."""
    w, x, y, z = q
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw
