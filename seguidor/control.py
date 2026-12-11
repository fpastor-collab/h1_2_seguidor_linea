"""Bloque CONTROL: estado -> (vx, vy, vyaw) saturados. Ganancias y límites en config.yaml.

Ley de partida: punto de mira (pure pursuit) sobre la línea a una distancia L por delante
(L dentro del alcance útil de la cámara) + corrección lateral opcional con vy.
vx baja con el error de ángulo, con la curvatura, con la confianza y al acercarse a la barra.
Término integral sobre el ángulo al punto de mira: compensa la deriva de rumbo de la marcha
(~2 °/s); sin él queda un error permanente (visto en la primera tirada: 6° y 0.5 m de desvío).
Limitador de variación (aceleración) para órdenes suaves.
"""
import math


def _sat(x, m):
    return max(-m, min(m, x))


class Control:
    def __init__(self, cfg, escala=1.0):
        self.c = cfg["control"]
        self.escala = escala               # 0.5 en las primeras tiradas de cada nivel (reto, sección 10)
        self.prev = (0.0, 0.0, 0.0)
        self.integral = 0.0
        self.alineado = False
        self.alineado = False          # el giro en el sitio solo se usa al arrancar

    def calcular(self, est, dt, aproximando=False):
        c = self.c
        vmax = c["vx_max"] * self.escala
        L = c["distancia_mira_m"]
        y_mira = est.d + math.tan(est.psi) * L + 0.5 * est.kappa * L * L
        alfa = math.atan2(y_mira, L)
        vx = vmax * max(0.0, 1 - c["frenar_por_angulo"] * abs(alfa)) / (1 + c["frenar_por_curvatura"] * abs(est.kappa))
        if est.barra_x is not None:
            vx = min(vx, max(c["vx_min_fin"], c["k_fin"] * est.barra_x))
        vx_real = c["factor_vx"] * vx
        if c["ley"] == "rumbo":
            # seguimiento del CAMINO del mapa (estimacion.py): punto de mira a lo largo del camino,
            # aunque esté en la zona ciega. Giro = persecución pura (curvatura 2·sin(beta)/cuerda,
            # coherente con la velocidad) + integral en recta + prealimentación de la deriva.
            if est.mira is None:
                return self._suavizar((0.0, 0.0, 0.0), dt)
            mx, my = est.mira
            cuerda = max(math.hypot(mx, my), 0.2)
            beta = math.atan2(my, mx)
            vx = vmax * max(c["vx_min_curva"] / max(vmax, 1e-6), 1 - c["frenar_por_angulo"] * abs(beta))
            if est.barra_x is not None:
                vx = min(vx, max(c["vx_min_fin"], c["k_fin"] * est.barra_x))
            if abs(getattr(est, "kappa_camino", est.kappa)) > c["kappa_curva"]:           # curva cerrada: más despacio (giro sin saturar)
                vx = min(vx, c["vx_curva"] * self.escala)
            esq = getattr(est, "esquina_x", None)
            if esq is not None:                                # llegar despacio a la esquina (nivel 4)
                vx = min(vx, max(c["vx_min_fin"], c["k_fin"] * esq))
            vx_real = c["factor_vx"] * vx
            if vx > 0.05 and abs(beta) < math.radians(c["integrar_bajo_deg"]):
                self.integral = _sat(self.integral + beta * dt, c["integral_max"])
            vy = c["k_vy"] * est.d
            cen = c.get("centrar_tras_esquina_m", 0.0)
            if (cen > 0 and getattr(est, "t_esquina_hecha", -1e9) > -1e8 and not getattr(est, "mapa_tras_esquina", True)
                    and est.t - est.t_esquina_hecha < c.get("centrar_ventana_s", 8.0) and abs(est.d) > cen):
                # nivel 4 (5.ª tirada real): tras el giro el 2.º tramo quedaba ~24 cm a un lado y, corrigiendo al andar
                # con un vy pequeño, el robot se desviaba en la recta. Primero centrarse de lado, quieto; luego andar.
                orden = (0.0, c["k_vy"] * est.d, c.get("k_psi_centrar", 1.0) * est.psi)   # sin perder el rumbo
                return self._suavizar(orden, dt)
            kv = c.get("vy_kappa_corte", 0.0)
            if kv > 0:
                # nivel 3 real: en las curvas el paso lateral (saturado) empujaba hacia dentro; ahí manda el giro
                k_c = abs(getattr(est, "kappa_camino", est.kappa))
                vy *= max(0.0, 1.0 - k_c / kv)
            if not self.alineado:
                # Robot real (tirada 2026-12-02): el giro sigue ~0.5 s después de dejar de pedirlo y, apuntando al
                # punto de mira (beta), con la línea a un lado giraba de más: acabó 17° pasado. Con
                # giro_sitio_rumbo se alinea con el RUMBO de la línea (el lateral lo corrige vy al andar) y se
                # descuenta lo que aún va a girar por el retardo.
                err = est.psi if c.get("giro_sitio_rumbo", False) else beta
                err -= self.prev[2] * c.get("retardo_giro_s", 0.0)
                if abs(err) > math.radians(c["girar_en_sitio_deg"]):
                    vx, vy = 0.0, 0.0                          # salida desalineada: alinear sin avanzar
                    vyaw = c["k_psi"] * err
                    return self._suavizar((vx, vy, vyaw), dt)
                self.alineado = True
            vyaw = (c["k_pp"] * max(vx_real, c["vx_min_giro"]) * 2 * math.sin(beta) / cuerda
                    + c["ki_psi"] * self.integral
                    - c["k_sesgo"] * est.sesgo_yaw)          # prealimentación de la deriva observada
        else:
            # punto de mira (pure pursuit) + integral sobre el ángulo al punto
            if vx > 0.05:
                self.integral = _sat(self.integral + alfa * dt, c["integral_max"])
            vyaw = c["k_yaw"] * 2 * max(vx_real, c["vx_min_giro"]) * math.sin(alfa) / L + c["ki_yaw"] * self.integral
            vy = c["k_vy_pp"] * est.d
        return self._suavizar((vx, vy, vyaw), dt)

    def _suavizar(self, orden, dt):
        c = self.c
        vmax = c["vx_max"] * self.escala
        vx, vy, vyaw = orden
        obj = (_sat(vx, vmax), _sat(vy, c["vy_max"] * self.escala), _sat(vyaw, c["vyaw_max"] * self.escala))
        # limitador de variación
        lim = (c["acel_vx"] * dt, c["acel_vy"] * dt, c["acel_vyaw"] * dt)
        out = tuple(p + _sat(o - p, l) for p, o, l in zip(self.prev, obj, lim))
        self.prev = out
        return out

    def parar(self):
        self.prev = (0.0, 0.0, 0.0)
        self.integral = 0.0
        self.alineado = False
