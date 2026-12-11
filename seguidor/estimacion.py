"""Bloque ESTIMACIÓN: medidas de percepción + IMU -> estado de la línea respecto del robot.

Idea central: MAPA LOCAL DE LA LÍNEA. Con radios de 1 m la cámara no ve la línea mientras el robot
está dentro de la curva (queda en la zona ciega y fuera del campo de visión lateral): hay que seguir
lo que se vio unos pasos antes. Cada medida fiable se pasa a un marco local (odometría a estima:
yaw de la IMU + velocidad estimada) y actualiza un camino (polilínea ordenada). El control sigue ese
camino aunque ya no se vea (zona ciega, curva cerrada, hueco de 40 cm).

Salidas: d (distancia lateral del robot al camino, + = camino a la izquierda), psi (rumbo del camino
respecto del robot), kappa, mira (punto del camino a distancia_mira_m por delante, marco del robot),
adelante_m (camino conocido por delante), barra_x, sesgo_yaw (deriva de rumbo observada).
"""
import math

import numpy as np


def _ang(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class Estimador:
    def __init__(self, cfg):
        self.c = cfg["estimacion"]
        self.reiniciar()

    def reiniciar(self):
        self.pos = np.zeros(2)        # posición a estima en el marco local
        self.yaw = None
        self.camino = []              # puntos del marco local, ordenados a lo largo de la línea
        self.d = 0.0
        self.psi = 0.0
        self.kappa = 0.0
        self.kappa_camino = 0.0       # curvatura del camino del mapa entre el robot y el punto de mira
        self.mira = None
        self.adelante_m = 0.0
        self.t = None
        self.t_ultima = None
        self.barra_x = None
        self.hist_barra = []
        self.v_est = None
        self.valida = False
        self.hist_yaw = []
        self.sesgo_yaw = 0.0
        self.giro_u = None            # yaw de la IMU desenrollado desde el inicio (rad)
        self.giro_ext = 0.0           # el giro más grande alcanzado (con signo) desde el inicio
        self.v_odo = 0.0              # velocidad hacia delante a estima (calibración + retardo)
        self.esquina_local = None     # esquina confirmada (nivel 4), en el marco local
        self.esquina_lado = 0
        self.esquina_dir = None       # dirección de la línea ANTES de la esquina (marco local, unitaria)
        self.hist_esquina = []
        self.t_esquina_hecha = -1e9

    @property
    def esquina_x(self):
        """Distancia (x del robot) a la esquina confirmada, a estima aunque esté en la zona ciega."""
        if self.esquina_local is None:
            return None
        return float(self.a_robot(self.esquina_local)[0])

    @property
    def t_sin_linea(self):
        return float("inf") if self.t_ultima is None else self.t - self.t_ultima

    # ------------------------------------------------------------------ marcos
    def _R(self):
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return np.array([[c, -s], [s, c]])

    def a_local(self, p):
        return self.pos + self._R() @ np.asarray(p, float)

    def a_robot(self, P):
        return (np.asarray(P, float) - self.pos) @ self._R()

    def camino_robot(self):
        """Camino en el marco del robot (predicción para la percepción y dibujo)."""
        return self.a_robot(np.array(self.camino)) if len(self.camino) >= 2 else None

    # ------------------------------------------------------------------ actualización
    def actualizar(self, medida, yaw_imu, cmd_prev):
        c = self.c
        dt = 0.0 if self.t is None else medida.t - self.t
        self.t = medida.t
        self._observar_deriva(medida.t, yaw_imu, cmd_prev, dt)

        # odometría a estima (no hay odómetro: velocidad estimada + yaw de la IMU)
        v_obj = float(np.interp(cmd_prev[0], c["calib_vx_pedida"], c["calib_vx_real"]))
        if dt > 0:
            self.v_odo += (v_obj - self.v_odo) * (1 - math.exp(-dt / c["tau_vx_s"]))
        v = self.v_odo
        vy = c["factor_vx"] * cmd_prev[1] + v * math.tan(math.radians(c.get("avance_diagonal_deg", 0.0)))
        if self.yaw is None:
            self.yaw = yaw_imu
        self.giro_u = 0.0 if self.giro_u is None else self.giro_u + _ang(yaw_imu - self.yaw)
        if abs(self.giro_u) > abs(self.giro_ext):
            self.giro_ext = self.giro_u
        self.pos = self.pos + self._R() @ np.array([v, vy]) * dt
        self.yaw = yaw_imu
        if self.barra_x is not None:
            self.barra_x -= v * math.cos(self.psi) * dt

        # Con la barra ya situada, lo que se vea MÁS ALLÁ no es la línea (robot real, 2026-12-02: pasada la barra
        # vio otras cintas del laboratorio, el mapa se torció y el robot se fue a dar la vuelta).
        puntos = medida.puntos
        if self.barra_x is not None:
            puntos = [q for q in puntos if q[0] < self.barra_x + c.get("barra_margen_m", 0.05)]
        if medida.confianza >= c["confianza_min"] and len(puntos) >= 2:
            L = [(q[0], q[1]) for q in (puntos if getattr(medida, "ordenados", False) else sorted(puntos))]
            if c.get("rellenar_ciega", False):
                L = self._rellenar_ciega(L) + L
            g = c.get("fusion_cortar_giro_deg", 0.0)
            if g > 0 and len(L) >= 3:
                # nivel 4 (robot real, 5 dic): vistas cuyo final se iba de lado (otra marca) doblaban el final del
                # camino y el robot giró 44° antes de la barra. La vista se corta donde gira más de g grados.
                r0 = math.atan2(L[1][1] - L[0][1], L[1][0] - L[0][0])
                for k in range(2, len(L)):
                    rk = math.atan2(L[k][1] - L[k - 1][1], L[k][0] - L[k - 1][0])
                    if abs(_ang(rk - r0)) > math.radians(g):
                        L = L[:k]
                        break
            Q = [self.a_local(q) for q in L]
            if getattr(self, "mapa_tras_esquina", False) and medida.confianza >= c.get("tras_esquina_conf", 0.6):
                # Robot real, nivel 4 (5 dic): tras girar, la cámara veía el 2.º tramo 40 cm a un lado con conf 0.9,
                # pero el tramo supuesto desde la esquina estimada mandaba (d ~ 0) y el robot se alejaba. Se reemplaza.
                self.camino = []
                self.mapa_tras_esquina = False
            self._fusionar(Q)
            a = 1 - math.exp(-dt / c["tau_filtro_s"]) if (self.valida and dt > 0) else 1.0
            if np.isfinite(medida.curvatura):
                self.kappa += a * (float(np.clip(medida.curvatura, -1.5, 1.5)) - self.kappa)
            self.t_ultima = medida.t
            self.valida = True

        if self.esquina_local is not None and len(self.camino) >= 2:
            # nivel 4 (sim 5 dic): con el 2.º tramo ya en el mapa, el seguimiento cortaba la esquina girando antes,
            # y la esquina guardada quedaba luego "delante" en el 2.º tramo (giro de 90° al lado contrario). Con la
            # esquina confirmada, el camino acaba en ella y sigue recto: el robot llega, para y gira en el sitio.
            e, u = np.asarray(self.esquina_local, float), self.esquina_dir
            antes = [p for p in self.camino if np.dot(np.asarray(p) - e, u) < -0.02]
            self.camino = antes + [tuple(e + u * s) for s in np.arange(0.0, 0.81, 0.1)]
        self._geometria()
        self._barra(medida)
        self._esquina(medida)
        return self

    def _rellenar_ciega(self, L):
        """Zona ciega (pies -> primer punto visto, ~0.35 m): prolonga hacia atrás el arco (o la recta) que se
        ajusta a lo visto cerca. Robot real, nivel 3 (2026-12-03): con lo viejo del mapa + odometría el robot iba
        15-30 cm por dentro de las curvas y el mapa no lo veía. Devuelve puntos en el marco del robot."""
        c = self.c
        P = np.array(L, float)
        if len(P) < 2:
            return []
        paso_i = np.linalg.norm(np.diff(P, axis=0), axis=1)
        salto = np.nonzero(paso_i > c.get("rellenar_salto_m", 0.25))[0]
        if len(salto):
            # Robot real, 4 dic: en el hueco de la S se ajustaba UN arco al final de la curva 1 y al inicio de la 2
            # (giran al revés); el mapa decía "a la izquierda" con la curva 1 a medias y el robot se perdía ~5 s.
            P = P[:salto[0] + 1]
            paso_i = paso_i[:salto[0]]
        s = np.concatenate([[0.0], np.cumsum(paso_i)])
        P = P[s <= c.get("rellenar_largo_m", 0.6)]
        if len(P) < 4 or P[0, 0] < 0.05:
            return []
        x, y = P[:, 0], P[:, 1]
        p0 = P[0]
        A = np.column_stack([x, y, np.ones(len(x))])
        D, E, F = np.linalg.lstsq(A, -(x ** 2 + y ** 2), rcond=None)[0]
        cx, cy = -D / 2, -E / 2
        r2 = cx * cx + cy * cy - F
        paso = 0.05
        n = int(p0[0] / paso) + 1
        r = math.sqrt(r2) if r2 > 0 else 0.0
        if r > 0 and float(np.sqrt(np.mean((np.hypot(x - cx, y - cy) - r) ** 2))) > c.get("rellenar_resid_max_m", 0.02):
            r = 0.0                                            # no es un arco limpio: ver si es recta
            res_recta = np.polyfit(x, y, 1, full=True)[1] if np.ptp(x) > 0.1 else [1.0]
            if len(res_recta) and math.sqrt(float(res_recta[0]) / len(x)) > c.get("rellenar_resid_max_m", 0.02):
                return []                                      # ni arco ni recta: mejor no inventar
        if c.get("rellenar_radio_min_m", 0.5) < r < c.get("rellenar_radio_max_m", 4.0):
            a0 = math.atan2(p0[1] - cy, p0[0] - cx)
            a1 = math.atan2(P[1, 1] - cy, P[1, 0] - cx)
            sent = 1.0 if _ang(a1 - a0) > 0 else -1.0          # sentido de avance a lo largo del arco
            out = [(cx + r * math.cos(a0 - sent * k * paso / r), cy + r * math.sin(a0 - sent * k * paso / r))
                   for k in range(n, 0, -1)]
        else:
            u = P[min(len(P) - 1, 3)] - p0
            u /= max(float(np.linalg.norm(u)), 1e-6)
            out = [tuple(p0 - u * k * paso) for k in range(n, 0, -1)]
        return [q for q in out if q[0] > -0.3]

    def _fusionar(self, Q):
        """Lo recién visto sustituye al tramo del camino desde donde empieza la nueva vista."""
        if not self.camino:
            self.camino = list(Q)
            return
        C = np.array(self.camino)
        j = int(np.argmin(np.linalg.norm(C - Q[0], axis=1)))
        if np.linalg.norm(C[j] - Q[0]) < self.c["fusion_max_m"]:
            viejo = self.camino[:j]
            m = self.c.get("fusion_conservar_m", 0.0)
            if m > 0 and len(Q) > 1:
                # Robot real, nivel 3 (2026-12-03): cada vista borraba el primer punto de la anterior, así que
                # junto a los pies (zona ciega) no quedaba nada y el mapa era una CUERDA recta de ~1.5 m desde
                # lo visto mucho antes: en las curvas el robot iba centrado en la cuerda, 15-30 cm por dentro.
                # Se conserva el punto viejo si queda por detrás de la vista nueva (cada >= m metros).
                uq = np.asarray(Q[1], float) - np.asarray(Q[0], float)
                uq /= max(float(np.linalg.norm(uq)), 1e-6)
                if np.dot(C[j] - np.asarray(Q[0], float), uq) < -m:
                    viejo = viejo + [self.camino[j]]
            self.camino = viejo + list(Q)
        else:
            # vista separada del camino (tras un hueco): se añade al final si está por delante
            fin = C[-1]
            dirf = C[-1] - C[-2] if len(C) > 1 else np.array([1.0, 0.0])
            if np.dot(Q[0] - fin, dirf) > 0:
                self.camino = self.camino + list(Q)
            else:
                viejo = self.camino[:j]
                m = self.c.get("fusion_conservar_m", 0.0)
                if m > 0 and len(Q) > 1:
                    # Robot real, nivel 3 (2026-12-03): cada vista borraba el primer punto de la anterior, así que
                    # junto a los pies (zona ciega) no quedaba nada y el mapa era una CUERDA recta de ~1.5 m desde
                    # lo visto mucho antes: en las curvas el robot iba centrado en la cuerda, 15-30 cm por dentro.
                    # Se conserva el punto viejo si queda por detrás de la vista nueva (cada >= m metros).
                    uq = np.asarray(Q[1], float) - np.asarray(Q[0], float)
                    uq /= max(float(np.linalg.norm(uq)), 1e-6)
                    if np.dot(C[j] - np.asarray(Q[0], float), uq) < -m:
                        viejo = viejo + [self.camino[j]]
                self.camino = viejo + list(Q)

    def _geometria(self):
        if len(self.camino) < 2:
            return
        P = self.a_robot(np.array(self.camino))           # marco del robot
        # proyección del robot (origen) sobre la polilínea, prolongando los extremos
        mejor = None
        for i in range(len(P) - 1):
            a, b = P[i], P[i + 1]
            L = float(np.linalg.norm(b - a))
            if L < 1e-6:
                continue
            u = (b - a) / L
            s = float(np.dot(-a, u))
            if i > 0:
                s = max(s, 0.0)
            if i < len(P) - 2:
                s = min(s, L)
            q = a + u * s
            dist = float(np.linalg.norm(q))
            if mejor is None or dist < mejor[0]:
                mejor = (dist, i, s, u, q)
        if mejor is None:
            return
        _, i0, s0, u, q = mejor
        self.d = float(u[0] * q[1] - u[1] * q[0])          # distancia con signo (+ = camino a la izq.)
        self.psi = math.atan2(u[1], u[0])
        # olvidar lo que queda detrás
        if i0 > 2:
            self.camino = self.camino[i0 - 2:]
            P = P[i0 - 2:]
            i0 = 2
        seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
        self.adelante_m = float(max(0.0, seg[i0] - s0 + seg[i0 + 1:].sum()))
        # punto de mira a distancia_mira_m a lo largo del camino (prolonga el último tramo)
        falta, i, s = self.c["distancia_mira_m"], i0, s0
        c_ext = self.c.get("prolongar_con_m", 0.0)
        if c_ext > 0 and (self.adelante_m < 0.3 or (self.barra_x is not None and self.barra_x < 1.0)):
            # ya al final del camino (zona ciega, barra cerca): seguir recto por el tramo donde está el robot
            self.mira = tuple(q + u * self.c["distancia_mira_m"])
            self.kappa_camino = 0.0
            return
        while True:
            tramo = seg[i] - s
            if falta <= tramo or i == len(seg) - 1:
                a, b = P[i], P[i + 1]
                if falta > tramo and c_ext > 0:
                    # fuera del camino: prolongar con el rumbo de los últimos c_ext m, no con el último tramo corto
                    # (robot real, nivel 4, 5 dic: el último tramo se doblaba hacia el brazo de la esquina o la T
                    # de la barra y el robot giraba saturado aunque iba alineado: 44° de más al final)
                    acum, k = 0.0, len(P) - 1
                    while k > 0 and acum < c_ext:
                        acum += float(seg[k - 1])
                        k -= 1
                    d = P[-1] - P[k]
                    if np.linalg.norm(d) > 0.1:
                        self.mira = tuple(P[-1] + d / np.linalg.norm(d) * (falta - tramo))
                        rumbo_mira = math.atan2(d[1], d[0])
                        self.kappa_camino = _ang(rumbo_mira - self.psi) / max(self.c["distancia_mira_m"], 1e-6)
                        break
                self.mira = tuple(a + (b - a) / max(seg[i], 1e-6) * (s + falta))
                # curvatura media del camino hasta la mira: cambio de rumbo / longitud recorrida
                rumbo_mira = math.atan2(b[1] - a[1], b[0] - a[0])
                self.kappa_camino = _ang(rumbo_mira - self.psi) / max(self.c["distancia_mira_m"], 1e-6)
                break
            falta -= tramo
            i, s = i + 1, 0.0

    def _observar_deriva(self, t, yaw_imu, cmd_prev, dt):
        """Giro medido (IMU, promediado en un periodo de balanceo) - giro pedido -> deriva."""
        c = self.c
        yaw_u = self.hist_yaw[-1][1] + _ang(yaw_imu - self.hist_yaw[-1][1]) if self.hist_yaw else yaw_imu
        self.hist_yaw.append((t, yaw_u, cmd_prev[2], cmd_prev[0]))
        T, r = c["ventana_deriva_s"], c["retardo_giro_s"]
        self.hist_yaw = [h for h in self.hist_yaw if t - h[0] <= T + r + 0.05]
        if self.hist_yaw[-1][0] - self.hist_yaw[0][0] < T + r:
            return
        ahora = [h for h in self.hist_yaw if t - h[0] <= T]
        antes = [h for h in self.hist_yaw if r <= t - h[0] <= T + r]
        # nivel 3 (robot real, 2026-12-02): en las curvas el observador oscilaba ±3.7°/s y esa "deriva" se restaba
        # al giro: la 2.ª curva se quedó corta. Con deriva_vyaw_max > 0, solo aprende con giros pedidos pequeños.
        vmax = c.get("deriva_vyaw_max", 0.0)
        if vmax > 0 and any(abs(h[2]) > vmax for h in self.hist_yaw):
            return
        if len(ahora) > 3 and antes and all(h[3] > 0.05 for h in self.hist_yaw):
            medido = (ahora[-1][1] - ahora[0][1]) / (ahora[-1][0] - ahora[0][0])
            pedido = sum(h[2] for h in antes) / len(antes)
            a = 1 - math.exp(-dt / c["tau_deriva_s"]) if dt > 0 else 0.0
            self.sesgo_yaw += a * ((medido - pedido) - self.sesgo_yaw)

    def _esquina(self, medida):
        """Confirma la esquina con varias vistas seguidas que coinciden (lado y posición en el marco local)."""
        c = self.c
        if c.get("esquina_solo_una", False) and self.t_esquina_hecha > -1e8:
            return                                         # nivel 4: hay una sola esquina (5 dic: falsas tras el giro)
        if (medida.esquina_x is None or medida.confianza < c["confianza_min"]
                or self.t - self.t_esquina_hecha < c["esquina_ignorar_s"] or len(self.camino) < 2):
            return
        x = medida.esquina_x + 0.025                       # borde cercano de la cinta -> su centro
        y = medida.desplazamiento + math.tan(medida.angulo) * x + 0.5 * medida.curvatura * x * x
        if getattr(medida, "esquina_y", None) is not None:
            y = medida.esquina_y                           # lo visto, no la línea extrapolada (se doblaba al brazo)
        self.hist_esquina.append((medida.t, self.a_local((x, y)), medida.esquina_lado))
        self.hist_esquina = [h for h in self.hist_esquina if medida.t - h[0] < c["esquina_ventana_s"]]
        igual = [h for h in self.hist_esquina if h[2] == medida.esquina_lado]
        if len(igual) < c["esquina_confirmar"]:
            return
        P = np.array([h[1] for h in igual[-c["esquina_confirmar"]:]])
        if np.ptp(P, axis=0).max() > c["esquina_dispersion_m"]:
            return
        C = np.array(self.camino)
        # dirección de LLEGADA: los puntos del camino hasta la esquina (sim 2026-12-04: el recorrido de la cinta
        # doblaba la esquina, C[-1] ya era del 2.º tramo y el giro de 90° salía torcido 37°)
        k = int(np.argmin(np.linalg.norm(C - P.mean(axis=0), axis=1)))
        dirv = C[k] - C[max(0, k - 5)]
        if np.linalg.norm(dirv) < 0.05:
            return
        if c.get("esquina_dir_ajuste", False):
            # robot real, 5 dic: con los últimos 5 puntos la dirección salía ~30° torcida hacia el brazo (el robot
            # empezó a girar antes de la esquina y el giro de 90° acabó en 125°): recta ajustada al tramo de llegada
            e0 = P.mean(axis=0)
            Ck = C[:k + 1]
            dist = np.linalg.norm(Ck - e0, axis=1)
            Ck = Ck[(dist > 0.15) & (dist < 1.5)]
            if len(Ck) >= 3:
                _, _, vt = np.linalg.svd(Ck - Ck.mean(axis=0))
                d = vt[0] if np.dot(vt[0], e0 - Ck.mean(axis=0)) > 0 else -vt[0]
                dirv = d
            if self.esquina_dir is not None:
                dirv = self.esquina_dir                    # ya fijada con la vista de lejos (la más recta)
        if self.esquina_local is None:
            print(f"[estimación] esquina a la {'izquierda' if medida.esquina_lado > 0 else 'derecha'}"
                  f", a {x:.2f} m")
        self.esquina_local = P.mean(axis=0)
        self.esquina_lado = medida.esquina_lado
        self.esquina_dir = dirv / np.linalg.norm(dirv)

    def tras_esquina(self):
        """Tras girar en el sitio: el camino sigue desde la esquina en la dirección nueva (90°) hasta que
        la cámara vuelva a ver la línea y la sustituya."""
        e, u = self.esquina_local, self.esquina_dir
        n = np.array([-u[1], u[0]]) if self.esquina_lado > 0 else np.array([u[1], -u[0]])
        # Robot real, 5 dic: entre los puntos "de antes" se colaban puntos del 2.º tramo vistos antes de girar
        # (detrás de la esquina en u, pero a un lado): quedaban al principio del camino, 1.4 m por delante, y el
        # rumbo salía a 161° (el robot siguió girando y saltó la emergencia). Solo los que están sobre el 1.er tramo.
        antes = [p for p in self.camino if np.dot(np.asarray(p) - e, u) < -0.02
                 and abs(float(np.dot(np.asarray(p) - e, n))) < 0.15][-3:]
        self.camino = antes + [e + n * s for s in np.arange(0.0, 1.01, 0.1)]
        self.esquina_local, self.esquina_lado, self.esquina_dir = None, 0, None
        self.hist_esquina = []
        self.t_esquina_hecha = self.t
        self.mapa_tras_esquina = True                    # al volver a ver la línea, mandar la cámara (ver actualizar)
        self.t_ultima = self.t                           # el camino nuevo vale como "visto"
        self._geometria()

    def _barra(self, medida):
        c = self.c
        if medida.barra_x is None:
            return
        self.hist_barra.append((medida.t, medida.barra_x))
        self.hist_barra = [h for h in self.hist_barra if medida.t - h[0] < c["ventana_vel_barra_s"]]
        # una vista suelta no basta (en la S, el arco visto de frente dio una "barra" falsa a 0.67 m y el robot
        # paró 3.6 m antes): hay que verla en varios fotogramas recientes
        recientes = [h for h in self.hist_barra if medida.t - h[0] < c["barra_ventana_s"]]
        # nivel 3 (2026-12-02): la barra está al final de la S. Hasta haber girado a un lado (1.ª curva) y vuelto
        # al otro no se acepta (con R 1.2 m y rectas de 1 m, el arco de la 1.ª curva visto de frente es una T).
        # En el robot real la barra ya se ve a mitad de la 2.ª curva (ida 161°, vuelta 100°): con 140°/140° la
        # rechazó y el robot se pasó. Ida 120°, vuelta 60°.
        ida, vuelta = (math.radians(c.get(k, 0.0)) for k in ("barra_tras_s_ida_deg", "barra_tras_s_vuelta_deg"))
        if self.barra_x is None and ida > 0 and not (abs(self.giro_ext) >= ida
                                                     and abs(self.giro_u - self.giro_ext) >= vuelta):
            return
        if self.barra_x is None and c.get("barra_tras_esquina", False) and self.t_esquina_hecha < -1e8:
            return       # nivel 4: la barra va después de la esquina (de cerca, el brazo de la esquina parece una T)
        if self.barra_x is None and len(recientes) < c["barra_confirmar"]:
            return
        if self.barra_x is None and medida.barra_x > c.get("barra_aceptar_max_m", 99.0):
            return       # robot real, nivel 3 (4 dic): otra cinta a 2.6 m en la 2.ª curva se tomó por la barra y
                         # luego la real (a 1.15 m) se descartó por el salto: paró ~1 m tarde
        if self.barra_x is not None and abs(medida.barra_x - self.barra_x) > c.get("barra_salto_max_m", 99.0):
            return                                          # otra cinta lejos no es la barra que ya se sigue
        if len(self.hist_barra) >= 6:
            tt, xx = np.array(self.hist_barra).T
            v = -np.polyfit(tt, xx, 1)[0]
            if 0.02 < v < 1.0:
                self.v_est = float(v)
        self.barra_x = medida.barra_x
