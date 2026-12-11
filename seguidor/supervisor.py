"""Bloque SUPERVISOR: máquina de estados explícita + vigilante. ÚNICO bloque que llama a Move/StopMove.

Estados: ESPERA -> SEGUIMIENTO <-> LINEA_PERDIDA -> APROXIMACION -> FIN ; cualquiera -> EMERGENCIA
         SEGUIMIENTO -> GIRO_ESQUINA -> SEGUIMIENTO (nivel 4: esquina en ángulo recto)
Vigilante (reto, sección 10): StopMove ante línea perdida más de t_max, roll/pitch > 20°, motor en
fallo, cámara sin fotogramas, excepción o Ctrl+C.
Modo simulacro: calcula y registra las órdenes pero no las envía.
"""
import math

def cfg_conf(sup):
    return sup.c.get("confianza_min", 0.35)


ESPERA, SEGUIMIENTO, LINEA_PERDIDA, APROXIMACION, FIN, EMERGENCIA = (
    "ESPERA", "SEGUIMIENTO", "LINEA_PERDIDA", "APROXIMACION", "FIN", "EMERGENCIA")
GIRO_ESQUINA = "GIRO_ESQUINA"     # nivel 4: parado sobre la esquina, gira 90° sobre el eje (IMU)


def _ang(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class Supervisor:
    def __init__(self, cfg, loco, simulacro=False):
        self.c = cfg["supervisor"]
        self.loco = loco
        self.simulacro = simulacro
        self.ultimo_w = 0.0
        self.estado = ESPERA
        self.motivo = ""
        self.t_estado = None
        self.yaw_obj = None
        self.yaw_aprox = None

    def _ir(self, nuevo, t, motivo=""):
        if nuevo != self.estado:
            self.estado, self.t_estado, self.motivo = nuevo, t, motivo
            print(f"[supervisor] t={t:6.2f}  -> {nuevo}  {motivo}")

    def emergencia(self, t, motivo):
        self._ir(EMERGENCIA, t, motivo)
        self.loco.StopMove()           # también en simulacro: parar nunca hace daño

    def vigilar(self, t, t_fotograma, roll, pitch, salud):
        c = self.c
        if t - t_fotograma > c["max_edad_fotograma_s"]:
            self.emergencia(t, "cámara sin fotogramas")
        elif max(abs(roll), abs(pitch)) > math.radians(c["max_inclinacion_deg"]):
            self.emergencia(t, f"roll/pitch {math.degrees(roll):.0f}/{math.degrees(pitch):.0f}°")
        elif not salud.get("motores_ok", True):
            self.emergencia(t, f"motor en fallo {salud.get('motores_en_fallo', '')}")
        elif not salud.get("lowstate_ok", True):
            self.emergencia(t, "rt/lowstate no llega")
        return self.estado != EMERGENCIA

    def decidir(self, t, est, medida, orden):
        """Devuelve la orden final (vx, vy, vyaw) y la envía si corresponde."""
        c = self.c
        if self.estado in (FIN, EMERGENCIA):
            return (0.0, 0.0, 0.0)
        if self.estado == ESPERA:
            if est.valida:
                self._ir(SEGUIMIENTO, t, "línea encontrada")
            else:
                if self.t_estado is None:
                    self.t_estado = t
                if t - self.t_estado > c["max_espera_s"]:
                    self.emergencia(t, "no se ve la línea al empezar")
                return (0.0, 0.0, 0.0)

        if self.estado == GIRO_ESQUINA:
            err = _ang(self.yaw_obj - est.yaw)
            # robot real: sigue girando ~0.5 s tras dejar de pedirlo; se descuenta lo que aún va a girar
            err_fin = err - self.ultimo_w * c.get("giro_anticipo_s", 0.0)
            if abs(err_fin) < math.radians(c["giro_tolerancia_deg"]) or err_fin * err < 0:
                est.tras_esquina()
                self._ir(SEGUIMIENTO, t, "esquina girada")
                orden = (0.0, 0.0, 0.0)
            else:
                w = max(c["vyaw_giro_min"], min(c["vyaw_giro"], c["k_giro"] * abs(err)))
                w = math.copysign(w, err)
                orden = (0.0, c["k_vy_giro"] * w, w)
            self.ultimo_w = orden[2]
            if not self.simulacro:
                self.loco.Move(*orden)
            return orden
        if est.esquina_x is not None and est.esquina_x <= c["girar_esquina_a_m"]:
            # rumbo de la línea de llegada + 90° (no el yaw actual + 90°: si ya venía girando, se pasaba)
            u = getattr(est, "esquina_dir", None)
            base = math.atan2(u[1], u[0]) if u is not None else est.yaw
            self.yaw_obj = base + est.esquina_lado * math.pi / 2
            self._ir(GIRO_ESQUINA, t, f"esquina a {est.esquina_x:.2f} m: giro de 90° a la "
                     f"{'izquierda' if est.esquina_lado > 0 else 'derecha'}")
            orden = (0.0, 0.0, 0.0)
            if not self.simulacro:
                self.loco.Move(*orden)
            return orden

        if est.barra_x is not None and est.barra_x <= c["parar_a_m"]:
            self._ir(FIN, t, f"barra estimada a {est.barra_x:.2f} m")
            self.loco.StopMove()
            return (0.0, 0.0, 0.0)
        if (est.barra_x is not None and est.barra_x <= c["aproximacion_a_m"] and self.estado != APROXIMACION
                and (medida.barra_x is None or medida.confianza < cfg_conf(self))):
            self._ir(APROXIMACION, t, f"barra en zona ciega, a {est.barra_x:.2f} m")
            self.yaw_aprox = est.yaw
        if self.estado == APROXIMACION:
            # vigilante: la aproximación es casi recta y corta; si gira mucho o se alarga, algo va mal
            if self.yaw_aprox is not None and est.yaw is not None and \
                    abs(_ang(est.yaw - self.yaw_aprox)) > math.radians(c.get("aprox_max_giro_deg", 999)):
                self.emergencia(t, f"giro de {math.degrees(_ang(est.yaw - self.yaw_aprox)):+.0f}° en la aproximación")
                return (0.0, 0.0, 0.0)
            if t - self.t_estado > c.get("aprox_max_s", 1e9):
                self.emergencia(t, f"aproximación de más de {c['aprox_max_s']:.0f} s sin llegar a la barra")
                return (0.0, 0.0, 0.0)

        if self.estado != APROXIMACION and est.esquina_x is None:   # con esquina pendiente, el camino acaba en ella
            # sin verla, pero con camino conocido por delante (mapa) se sigue; se considera perdida
            # cuando no queda camino, y hay un tope absoluto de tiempo sin verla
            sin_camino = est.adelante_m < c["min_camino_m"]
            if (est.t_sin_linea > c["max_sin_linea_s"] and sin_camino) or est.t_sin_linea > c["max_sin_ver_s"]:
                self.emergencia(t, f"línea perdida {est.t_sin_linea:.1f} s (camino {est.adelante_m:.2f} m)")
                return (0.0, 0.0, 0.0)
            if est.t_sin_linea > c["perdida_tras_s"] and sin_camino:
                self._ir(LINEA_PERDIDA, t)
                orden = (orden[0] * c["vx_factor_perdida"], 0.0, orden[2])
            elif self.estado == LINEA_PERDIDA:
                self._ir(SEGUIMIENTO, t, "línea recuperada")

        if not self.simulacro:
            self.loco.Move(*orden)
        return orden
