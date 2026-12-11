"""Bloque PERCEPCIÓN: fotograma (+ roll/pitch de la IMU) -> medida de la línea en el suelo.

Interfaz (sección 5 del reto):
    Percepcion(cfg).procesar(color_bgr, t, roll=0, pitch=0, prediccion=None) -> Medida
    Medida: t, desplazamiento [m] (y de la línea a la altura de los pies, + = a la izquierda),
            angulo [rad] (rumbo de la línea respecto del robot, + = hacia la izquierda),
            curvatura [1/m], confianza [0..1], barra_x [m o None] (distancia a la barra de fin),
            puntos (para dibujar).
Funciona igual con la cámara en vivo que con el conjunto de datos grabado: solo recibe arrays.

Método de partida (para mejorar): umbral adaptativo (oscuro respecto de la media local, aguanta
sombras), varias franjas horizontales a distancias fijas del suelo, en cada franja se buscan tramos
oscuros, se proyectan al suelo y se clasifican por su anchura en metros (línea ~5 cm, barra ~60 cm),
y se ajusta una recta/parábola en el suelo.
"""
import math
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .geometria import Camara


@dataclass
class Medida:
    t: float
    desplazamiento: float = float("nan")
    angulo: float = float("nan")
    curvatura: float = 0.0
    confianza: float = 0.0
    barra_x: float = None
    mira: tuple = None            # (x, y) punto de la línea a distancia_mira por delante
    puntos: list = field(default_factory=list)
    fin_linea: tuple = None       # último punto de la cinta seguida desde los pies (para buscar la barra)
    ordenados: bool = False       # puntos ya en orden A LO LARGO de la cinta (no reordenar por x)
    puntos_barra: list = field(default_factory=list)
    esquina_x: float = None       # distancia a una esquina en ángulo recto (nivel 4), o None
    esquina_lado: int = 0         # +1 gira a la izquierda, -1 a la derecha
    esquina_y: float = None       # y del final de la línea en la esquina (detector en el suelo)
    puntos_esquina: list = field(default_factory=list)
    ms: float = 0.0


class Percepcion:
    def __init__(self, cfg):
        self.cfg = cfg["percepcion"]
        self.cam = Camara(cfg)
        p = self.cfg
        xs = np.linspace(p["x_min_m"], p["x_max_m"], p["n_franjas"])
        self.x_franjas = xs
        self.filas = [int(round(self.cam.fila_de_distancia(x))) for x in xs]
        alto = cfg["camara"]["alto"]
        self.filas = [v for v in self.filas if p["media_franja"] <= v < alto - p["media_franja"]]
        self.mascara = None

    def _mascara(self, forma):
        if self.mascara is None or self.mascara.shape != forma:
            m = np.ones(forma, np.uint8)
            for x0, y0, x1, y1 in self.cfg["mascara_rect"]:
                m[y0:y1, x0:x1] = 0
            self.mascara = m
        return self.mascara

    def oscuro(self, color):
        p = self.cfg
        g = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
        g = cv2.GaussianBlur(g, (5, 5), 0).astype(np.float32)
        media = cv2.blur(g, (p["ventana_adaptativa"], p["ventana_adaptativa"]))
        osc = (g < media * (1.0 - p["contraste_min"])).astype(np.uint8)
        return osc * self._mascara(osc.shape)

    def _llegada_recta(self, m):
        """(punto final, dirección unitaria) si los últimos ~0.6 m de la cinta seguida son casi rectos y van más o
        menos hacia delante; si no (aún en la curva), None: una barra vista de lado no da distancia fiable."""
        P = np.array([q[:2] for q in m.puntos], float)
        if len(P) < 4:
            return None
        fin = P[-1]
        lejos = np.linalg.norm(P - fin, axis=1)
        tramo = P[lejos <= 0.6]
        if len(tramo) < 3:
            return None
        d1, d2 = tramo[len(tramo) // 2] - tramo[0], fin - tramo[len(tramo) // 2]
        if min(np.linalg.norm(d1), np.linalg.norm(d2)) < 1e-3:
            return None
        giro = abs(math.atan2(d1[0] * d2[1] - d1[1] * d2[0], d1 @ d2))
        u = (fin - tramo[0]) / max(np.linalg.norm(fin - tramo[0]), 1e-6)
        if giro > math.radians(15) or abs(math.atan2(u[1], u[0])) > math.radians(35):
            return None
        return fin, u

    def _seguir_cinta(self, m, osc, R):
        """Robot real, nivel 2 (2026-12-02): (1) los muebles del fondo daban puntos de "línea" sueltos y (2) donde la
        curva se pone de lado en la imagen las franjas horizontales la ven "ancha" y la descartan, así que el mapa
        unía la curva con una cuerda y cortaba por dentro. Aquí: solo cuentan los puntos de la MISMA mancha oscura
        conectada que la cinta que sale de los pies, y esa mancha se recorre en el suelo, paso a paso, siguiendo su
        rumbo (cono de ±cono_deg): así se recupera el tramo de lado de la curva y el recorrido se para en la T de
        la barra (la barra sale a 90°). Pensado para pistas sin huecos (niveles 1, 2 y 4)."""
        p = self.cfg
        n, lab = cv2.connectedComponents(osc, connectivity=8)
        alto, ancho = lab.shape

        def etiqueta(q):
            u, v = int(round(q[2])), int(round(q[3]))
            ventana = lab[max(0, v - 2):min(alto, v + 3), max(0, u - 3):min(ancho, u + 4)]
            vals = ventana[ventana > 0]
            return int(np.bincount(vals).argmax()) if vals.size else 0

        ps = sorted(m.puntos, key=lambda q: q[0])
        if ps[0][0] > p.get("cinta_inicio_max_m", 1.2):
            m.puntos = []                             # la cinta sale de los pies: si lo más cercano está lejos,
            return                                    # es un mueble (robot mirando fuera de la pista)
        et = etiqueta(ps[0])                          # la mancha de la cinta que sale de los pies
        if et:
            ps = [q for q in ps if etiqueta(q) == et]
        # cadena desde lo más cercano con saltos cortos en el suelo (vale también con la línea muy oblicua)
        cad = [ps[0]]
        for q in ps[1:]:
            if math.hypot(q[0] - cad[-1][0], q[1] - cad[-1][1]) > p.get("cinta_salto_max_m", 0.35):
                break
            cad.append(q)
        if et == 0 or (len(cad) < 2 and not p.get("cinta_saltos_hueco", 0)):
            m.puntos = cad
            return
        # píxeles de la mancha, en el suelo (submuestreados)
        vv, uu = np.nonzero(lab == et)
        paso_px = max(1, int(p.get("cinta_submuestreo_px", 2)))

        def al_suelo(vv, uu):
            sel = (vv % paso_px == 0) & (uu % paso_px == 0)
            vv, uu = vv[sel], uu[sel]
            X, Y = self.cam.pixel_a_suelo(uu, vv, R)
            ok = np.isfinite(X) & (X < p.get("cinta_x_max_m", 3.5))
            return X[ok], Y[ok], uu[ok], vv[ok]

        X, Y, uu, vv = al_suelo(vv, uu)
        # recorrido desde el final de la cadena de franjas
        pos = np.array(cad[-1][:2], float)
        # con un solo punto (los pies justo antes del hueco: solo se ve el trozo corto), rumbo = hacia delante
        rumbo = math.atan2(*(pos - np.array(cad[-2][:2], float))[::-1]) if len(cad) >= 2 else 0.0
        paso, cono = p.get("cinta_paso_m", 0.12), math.radians(p.get("cinta_cono_deg", 40))
        nuevos, saltos, tras_hueco = [], 0, None
        for _ in range(int(p.get("cinta_pasos_max", 30))):
            dx, dy = X - pos[0], Y - pos[1]
            dist = np.hypot(dx, dy)
            dif = np.abs((np.arctan2(dy, dx) - rumbo + math.pi) % (2 * math.pi) - math.pi)
            c = (dist > 0.5 * paso) & (dist < 1.5 * paso) & (dif < cono)
            t_ancho = p.get("cinta_corte_t_m", 0.0)
            if t_ancho > 0 and c.sum() >= 3:
                # la T de la barra: lo oscuro por delante se abre a los lados (robot real, nivel 3: llegando
                # oblicuo el recorrido se metía por el brazo de la barra y ésta no se validaba)
                perp = -dx[c] * math.sin(rumbo) + dy[c] * math.cos(rumbo)
                if perp.max() - perp.min() > t_ancho:
                    break
            if c.sum() < 3:
                # nivel 3 (2026-12-02): el hueco de 40 cm de la S parte la cinta en dos manchas. Se busca la otra
                # mancha justo delante, en un cono estrecho, y se sigue por ella (una sola vez por imagen)
                if saltos >= int(p.get("cinta_saltos_hueco", 0)):
                    break
                otra = self._otra_mancha(lab, et, pos, rumbo, al_suelo)
                if otra is None:
                    break
                saltos += 1
                et, (X, Y, uu, vv), q = otra
                pos = np.array(q[:2], float)
                nuevos.append(q)
                tras_hueco = 0.0
                continue
            nxt = np.array([X[c].mean(), Y[c].mean()])
            d = nxt - pos
            rumbo = math.atan2(d[1], d[0])
            if tras_hueco is not None:
                tras_hueco += float(np.hypot(*d))
                if tras_hueco > p.get("cinta_tras_hueco_m", 99.0):
                    break
            pos = nxt
            nuevos.append((float(nxt[0]), float(nxt[1]), float(uu[c].mean()), float(vv[c].mean())))
        m.puntos = cad + nuevos
        m.fin_linea = m.puntos[-1]
        m.ordenados = bool(nuevos)

    def _otra_mancha(self, lab, et, pos, rumbo, al_suelo):
        """La mancha de cinta que sigue tras un hueco: píxeles oscuros de OTRA mancha a menos de cinta_hueco_max_m
        del final del recorrido y dentro de ±cinta_hueco_cono_deg del rumbo que traía. Devuelve (etiqueta,
        píxeles en el suelo de esa mancha, primer punto) o None."""
        p = self.cfg
        vv, uu = np.nonzero((lab > 0) & (lab != et))
        if vv.size == 0:
            return None
        X, Y, uu, vv = al_suelo(vv, uu)
        dx, dy = X - pos[0], Y - pos[1]
        dist = np.hypot(dx, dy)
        dif = np.abs((np.arctan2(dy, dx) - rumbo + math.pi) % (2 * math.pi) - math.pi)
        c = (dist > 0.05) & (dist < p.get("cinta_hueco_max_m", 0.7)) & (dif < math.radians(p.get("cinta_hueco_cono_deg", 30)))
        if c.sum() < 3:
            return None
        i = np.flatnonzero(c)[np.argmin(dist[c])]
        et2 = int(lab[vv[i], uu[i]])
        Xo, Yo, uo, vo = al_suelo(*np.nonzero(lab == et2))
        if Xo.size < int(p.get("cinta_hueco_min_px", 15)):
            return None
        cerca = np.hypot(Xo - X[i], Yo - Y[i]) < 0.5 * p.get("cinta_paso_m", 0.12)
        q = (float(Xo[cerca].mean()), float(Yo[cerca].mean()), float(uo[cerca].mean()), float(vo[cerca].mean()))
        return et2, (Xo, Yo, uo, vo), q

    @staticmethod
    def _cadena(puntos, salto_max=None):
        """Los puntos de la línea encadenados desde los pies mientras los saltos sean pequeños: un mueble o una
        silla al fondo o al costado (robot real) queda fuera."""
        if not puntos:
            return []
        ps = sorted(puntos, key=lambda q: q[0])
        cad = [ps[0]]
        for q in ps[1:]:
            dx = q[0] - cad[-1][0]
            if dx > 0.5 or abs(q[1] - cad[-1][1]) > 0.10 + 0.5 * dx:
                break
            if salto_max is not None and math.hypot(dx, q[1] - cad[-1][1]) > salto_max:
                break
            cad.append(q)
        return cad

    def _ultimo_de_linea(self, puntos):
        cad = self._cadena(puntos)
        return cad[-1] if cad else None

    def procesar(self, color, t, roll=0.0, pitch=0.0, prediccion=None):
        t0 = time.perf_counter()
        p = self.cfg
        R = self.cam.con_imu(roll, pitch) if p["compensar_imu"] else self.cam.R
        osc = self.oscuro(color)
        m = Medida(t=t)
        k = p["media_franja"]
        for v in self.filas:
            fila = osc[v - k:v + k + 1].mean(axis=0) > 0.5
            if not fila.any():
                continue
            d = np.diff(np.concatenate([[0], fila.astype(np.int8), [0]]))
            ini, fin = np.where(d == 1)[0], np.where(d == -1)[0] - 1
            xs, ys = self.cam.pixel_a_suelo(np.concatenate([ini, fin]), np.full(2 * len(ini), v), R)
            n = len(ini)
            ancho = np.hypot(xs[:n] - xs[n:], ys[:n] - ys[n:])
            xc, yc = (xs[:n] + xs[n:]) / 2, (ys[:n] + ys[n:]) / 2
            cand = []
            for j in range(n):
                if not np.isfinite(ancho[j]):
                    continue
                if p["ancho_linea_m"][0] <= ancho[j] <= p["ancho_linea_m"][1]:
                    cand.append((xc[j], yc[j], (ini[j] + fin[j]) / 2, v))
                elif p["ancho_barra_m"][0] <= ancho[j] <= p["ancho_barra_m"][1]:
                    m.puntos_barra.append((xc[j], yc[j], (ini[j] + fin[j]) / 2, v))
            if cand:
                # si hay varias, la más cercana a la predicción (o al eje del robot)
                def esperado(x):
                    # prediccion: camino del mapa en el marco del robot (N x 2) o None
                    if prediccion is None:
                        return 0.0
                    P = prediccion[prediccion[:, 0] > 0.3]
                    if len(P) < 2:
                        return 0.0
                    return float(P[np.argmin(np.abs(P[:, 0] - x)), 1])
                m.puntos.append(min(cand, key=lambda c: abs(c[1] - esperado(c[0]))))

        if p.get("seguir_cinta", False) and m.puntos:
            self._seguir_cinta(m, osc, R)

        # la barra (5 cm, ~12 px) puede caer entre dos franjas: se barre fila a fila justo después del
        # último punto de la línea, que es donde tiene que estar
        # (siempre, aunque las franjas ya hayan dado tramos anchos: en el robot real eran muebles al fondo
        # y tapaban la barra de verdad). El último punto es el de la LÍNEA, no un atípico (muebles, sillas).
        ult = m.fin_linea if m.fin_linea is not None else self._ultimo_de_linea(m.puntos)
        if ult is not None:
            v_ult, u_ult = int(ult[3]), ult[2]
            v0 = v_ult + 8 if m.fin_linea is not None else v_ult - 2
            for v in range(min(v0, osc.shape[0] - 1), max(k, v_ult - p["barrido_barra_px"]), -2):
                fila = osc[v] > 0
                if not fila.any():
                    continue
                d = np.diff(np.concatenate([[0], fila.astype(np.int8), [0]]))
                ini, fin = np.where(d == 1)[0], np.where(d == -1)[0] - 1
                for a, b in zip(ini, fin):
                    if not (a - 20 <= u_ult <= b + 20):
                        continue
                    xs, ys = self.cam.pixel_a_suelo(np.array([a, b]), np.array([v, v]), R)
                    ancho = float(np.hypot(xs[0] - xs[1], ys[0] - ys[1]))
                    if p["ancho_barra_m"][0] <= ancho <= p["ancho_barra_m"][1]:
                        m.puntos_barra.append(((xs[0] + xs[1]) / 2, (ys[0] + ys[1]) / 2, (a + b) / 2, v))

        # barra de fin: tramo ancho centrado sobre la prolongación de la línea (una curva vista de
        # frente también da un tramo ancho, pero la línea entra por un extremo, no por el centro)
        if m.puntos_barra:
            x_b = min(b[0] for b in m.puntos_barra)
            antes = [q for q in m.puntos if q[0] < x_b - 0.05]
            ref = Medida(t=t, puntos=antes)
            c = self._ajustar(ref) if len(antes) >= p["min_puntos"] else None
            if c is None and prediccion is not None and len(prediccion) >= 2:
                P = prediccion[prediccion[:, 0] > 0.3]
                if len(P) >= 2:
                    k1, k0 = np.polyfit(P[:, 0], P[:, 1], 1)
                    c = (k0, k1, 0.0)
            validas = []
            ult = m.fin_linea if m.fin_linea is not None else self._ultimo_de_linea(m.puntos)
            loc = self._llegada_recta(m) if m.ordenados else None
            for b in m.puntos_barra:
                if b[0] < p.get("barra_x_min_m", 0.0):
                    continue                                # p. ej. el borde del cuadro de salida, a los pies
                if loc is not None:
                    # cinta seguida: la barra está centrada sobre el FINAL de la cinta, que llega recta
                    fin, u = loc
                    rel = np.array(b[:2]) - fin
                    a_lo_largo, lateral = float(rel @ u), abs(float(rel[0] * u[1] - rel[1] * u[0]))
                    if -0.10 <= a_lo_largo <= p.get("barra_hueco_max_m", 0.6) and lateral < p["barra_centrada_m"]:
                        validas.append(b)
                    continue
                if ult is not None and not (-0.10 <= b[0] - ult[0] <= p.get("barra_hueco_max_m", 99.0)):
                    continue                                # la barra está donde ACABA la línea (robot real: sillas)
                if c is not None and abs(b[1] - (c[0] + c[1] * b[0] + c[2] * b[0] ** 2)) < p["barra_centrada_m"] \
                        and abs(2 * c[2]) < p["barra_kappa_max"]:
                    validas.append(b)
            m.puntos_barra = validas
            if validas:
                m.barra_x = float(min(b[0] for b in validas))
                m.puntos = [q for q in m.puntos if q[0] < m.barra_x + 0.05]
        c = self._ajustar(m)
        if prediccion is not None and m.puntos and self.cfg.get("usar_acuerdo", False):
            ok, conf = self._acuerdo(m, prediccion)
            if c is None and ok.sum() >= self.cfg["min_puntos"]:
                # el ajuste falló (p. ej. puntos de otro tramo de la pista a la vista): quedarse con los que
                # caen sobre el camino conocido y volver a ajustar
                m.puntos = [q for q, b in zip(m.puntos, ok) if b]
                c = self._ajustar(m)
                ok, conf = self._acuerdo(m, prediccion)
            if c is not None:
                m.confianza = float(max(m.confianza, self.cfg["acuerdo_peso"] * conf))
            elif ok.sum() >= 2 and ok.all():
                # solo 2 puntos (la cinta se sale por el borde en una curva cerrada) pero los dos caen sobre el
                # camino conocido: valen para seguir el mapa, aunque no den ajuste (sin curvatura)
                m.curvatura = float("nan")
                m.confianza = float(self.cfg["acuerdo_peso"] * conf)
        if m.barra_x is None and c is not None and self.cfg.get("detectar_esquina", True):
            self._esquina(m, osc, R, c)
        if (m.barra_x is None and m.esquina_x is None and self.cfg.get("detectar_esquina", True)
                and self.cfg.get("esquina_suelo", False)):
            self._esquina_suelo(m, osc, R)
        m.mira = self._punto_mira(m)
        m.ms = (time.perf_counter() - t0) * 1000
        return m

    def _acuerdo(self, m, prediccion):
        """Confianza por acuerdo con el camino ya conocido (mapa del estimador). En una curva cerrada solo unas
        pocas franjas ven la cinta y el ajuste recta/parábola sale peor, así que la confianza por cobertura baja
        aunque la línea se vea bien: si esos puntos caen donde el mapa espera la línea, la medida es buena."""
        p = self.cfg
        P = np.asarray(prediccion, float)
        P = P[P[:, 0] > 0.2]
        if len(P) < 2 or not m.puntos:
            return np.zeros(len(m.puntos), bool), 0.0
        Q = np.array([(q[0], q[1]) for q in m.puntos])
        a, b = P[:-1], P[1:]
        ab = b - a
        L2 = np.maximum((ab ** 2).sum(axis=1), 1e-9)
        # distancia de cada punto a la polilínea del camino
        tt = np.clip(((Q[:, None, :] - a[None]) * ab[None]).sum(axis=2) / L2[None], 0, 1)
        dist = np.linalg.norm(Q[:, None, :] - (a[None] + tt[..., None] * ab[None]), axis=2).min(axis=1)
        ok = dist < p["acuerdo_m"]
        n_ok = int(ok.sum())
        return ok, min(1.0, n_ok / p["acuerdo_puntos"]) * n_ok / len(Q)

    def _esquina(self, m, osc, R, c):
        """Esquina en ángulo recto (nivel 4): justo donde acaba la línea aparece un tramo ancho que EMPIEZA
        en la prolongación de la línea y se va a un solo lado. La barra de fin, en cambio, está centrada;
        y una curva se separa de la línea poco a poco (su tramo ancho no empieza pegado a la línea)."""
        p = self.cfg
        if abs(2 * c[2]) > p["esquina_kappa_max"] or len(m.puntos) < p["esquina_min_puntos"]:
            return
        # la línea tiene que llegar RECTA hasta el final: en una curva los puntos más lejanos ya se doblan
        X = np.array([(q[0], q[1]) for q in m.puntos])
        X = X[np.argsort(X[:, 0])]
        lin = np.polyfit(X[:, 0], X[:, 1], 1)
        if np.abs(X[-2:, 1] - np.polyval(lin, X[-2:, 0])).max() > p["esquina_recta_m"]:
            return
        q_ult = min(m.puntos, key=lambda q: q[3])          # punto de la línea más lejano (fila más alta)
        v_ult, u_ult = int(q_ult[3]), q_ult[2]
        k = p["media_franja"]
        hits = []
        for v in range(min(osc.shape[0] - 1, v_ult + 2 * k), max(k, v_ult - p["barrido_barra_px"]), -2):
            fila = osc[v] > 0
            if not fila.any():
                continue
            d = np.diff(np.concatenate([[0], fila.astype(np.int8), [0]]))
            ini, fin = np.where(d == 1)[0], np.where(d == -1)[0] - 1
            for a, b in zip(ini, fin):
                if not (a - 20 <= u_ult <= b + 20):
                    continue
                xs, ys = self.cam.pixel_a_suelo(np.array([a, b]), np.array([v, v]), R)
                if not np.all(np.isfinite(xs)):
                    continue
                if float(np.hypot(xs[0] - xs[1], ys[0] - ys[1])) < p["esquina_brazo_min_m"]:
                    continue
                x = float(np.mean(xs))
                yl = c[0] + c[1] * x + c[2] * x * x
                oa, ob = ys[0] - yl, ys[1] - yl
                cerca, lejos = (oa, ob) if abs(oa) < abs(ob) else (ob, oa)
                if abs(cerca) <= p["esquina_borde_m"] and abs(lejos) >= p["esquina_brazo_min_m"] - p["esquina_borde_m"]:
                    hits.append((x, 1 if lejos > 0 else -1, (a + b) / 2, v))
        if len(hits) >= 2 and len({h[1] for h in hits}) == 1:
            m.esquina_x = float(min(h[0] for h in hits))
            m.esquina_lado = hits[0][1]
            m.puntos_esquina = hits

    def _esquina_suelo(self, m, osc, R):
        """Esquina en ángulo recto vista EN EL SUELO (robot real, 5 dic): con la perspectiva el brazo que sale de
        lado se ve inclinado en la imagen y el barrido por filas de _esquina solo lo cogía a 1.4-1.7 m. Aquí se
        proyecta lo oscuro al suelo y se busca, donde acaba la línea, un brazo perpendicular a UN solo lado
        (la barra de fin está a los dos lados; una curva no sale a 90° pegada al final)."""
        p = self.cfg
        if len(m.puntos) < p["esquina_min_puntos"]:
            return
        Q = [(q[0], q[1]) for q in m.puntos]
        if not getattr(m, "ordenados", False):
            Q = sorted(Q)
        Q = np.array(Q, float)
        # cortar la cadena donde gira más de 45° (el trazo a veces se mete por el brazo)
        d0 = Q[min(2, len(Q) - 1)] - Q[0]
        r0 = math.atan2(d0[1], d0[0])
        for i in range(1, len(Q)):
            d = Q[i] - Q[i - 1]
            if abs((math.atan2(d[1], d[0]) - r0 + math.pi) % (2 * math.pi) - math.pi) > math.radians(45):
                Q = Q[:i]
                break
        if len(Q) < 3:
            return
        E = Q[-1]
        tramo = Q[np.linalg.norm(Q - E, axis=1) < 0.8]
        if len(tramo) < 3:
            tramo = Q[-3:]
        u = tramo[-1] - tramo[0]
        u /= max(float(np.linalg.norm(u)), 1e-6)
        n = np.array([-u[1], u[0]])                          # normal a la izquierda
        res = np.abs((tramo - E) @ n)
        if res.max() > p.get("esquina_suelo_recta_m", 0.05):
            return                                          # no llega recta: curva
        vs, us = np.nonzero(osc[::2, ::2])
        if len(vs) == 0:
            return
        xs, ys = self.cam.pixel_a_suelo(us * 2.0, vs * 2.0, R)
        ok = np.isfinite(xs)
        G = np.column_stack([xs[ok], ys[ok]]) - E
        a, b = G @ u, G @ n
        banda = np.abs(a) < p.get("esquina_suelo_banda_m", 0.10)
        lmin, lmax = 0.08, p.get("esquina_brazo_min_m", 0.40)
        bins = np.arange(lmin, lmax, 0.05)

        def cobertura(lado):
            v = lado * b[banda]
            v = v[(v >= lmin) & (v < lmax)]
            return len(np.unique(np.floor((v - lmin) / 0.05))) / len(bins)
        sigue = (a > 0.10) & (a < 0.40) & (np.abs(b) < 0.06)
        cont = len(np.unique(np.floor(a[sigue] / 0.05))) / 6.0
        izq, der = cobertura(1), cobertura(-1)
        cmin = p.get("esquina_suelo_cobertura", 0.7)
        if p.get("barra_suelo", False) and E[0] >= p.get("barra_x_min_m", 0.0):
            # robot real, nivel 4 (5 dic): llegando torcido la barra se ve inclinada en la imagen y el barrido por
            # filas la perdió a 1.5 m. En el suelo: cinta perpendicular a LOS DOS lados del final de la línea (T).
            def cob_corta(lado):
                v = lado * b[banda]
                v = v[(v >= 0.06) & (v < 0.22)]
                return len(np.unique(np.floor((v - 0.06) / 0.04))) / 4.0
            if cob_corta(1) >= 0.75 and cob_corta(-1) >= 0.75:
                m.barra_x = float(E[0])
                return
        if cont > 0.4:
            return                                          # la línea sigue recta: es un cruce/junta, no esquina
        for lado, cl, co in ((1, izq, der), (-1, der, izq)):
            if cl >= cmin and co <= 0.3:
                m.esquina_x = float(E[0])
                m.esquina_y = float(E[1])
                m.esquina_lado = lado
                m.puntos_esquina = [(float(E[0]), lado, 0.0, 0.0)]
                return

    def _punto_mira(self, m):
        """Punto de la línea detectada a distancia_mira_m (interpolado sobre los puntos, sin extrapolar
        a los pies: vale igual en recta que en curva)."""
        if m.confianza <= 0 or not m.puntos:
            return None
        P = sorted((q[0], q[1]) for q in m.puntos)
        L = self.cfg["distancia_mira_m"]
        for (x0, y0), (x1, y1) in zip(P, P[1:]):
            if x0 <= L <= x1:
                return (L, y0 + (y1 - y0) * (L - x0) / (x1 - x0))
        return P[0] if P[0][0] > L else P[-1]

    def _ajustar(self, m):
        """Parábola y(x) y, si sale mal, circunferencia (un arco que gira casi 180°, como la S de radio 1 m vista
        desde dentro, no es una función y(x): la parábola falla aunque la cinta se vea entera). Se queda con el
        modelo que da más confianza. Devuelve (c0, c1, c2) como parábola equivalente cerca de los pies, o None."""
        p = self.cfg
        puntos0 = list(m.puntos)
        c = self._ajustar_parabola(m)
        conf_p = m.confianza if c is not None else 0.0
        if not p.get("ajuste_circulo", True) or conf_p >= p["circulo_si_conf_bajo"]:
            return c
        mc = Medida(t=m.t, puntos=puntos0)
        cc = self._ajustar_circulo(mc)
        if cc is not None and mc.confianza > conf_p:
            m.puntos, m.confianza = mc.puntos, mc.confianza
            m.desplazamiento, m.angulo, m.curvatura = mc.desplazamiento, mc.angulo, mc.curvatura
            return cc
        return c

    def _ajustar_circulo(self, m):
        p = self.cfg
        if len(m.puntos) < max(4, p["min_puntos"]):
            return None
        P = np.array([(q[0], q[1]) for q in m.puntos])
        x, y = P[:, 0], P[:, 1]
        dentro = np.ones(len(x), bool)
        for _ in range(3):
            xd, yd = x[dentro], y[dentro]
            A = np.column_stack([xd, yd, np.ones(len(xd))])
            D, E, F = np.linalg.lstsq(A, -(xd ** 2 + yd ** 2), rcond=None)[0]
            cx, cy = -D / 2, -E / 2
            r2 = cx * cx + cy * cy - F
            if r2 <= 0:
                return None
            r = math.sqrt(r2)
            res = np.abs(np.hypot(x - cx, y - cy) - r)
            nuevo = res < p["atipico_m"]
            if nuevo.sum() < max(4, p["min_puntos"]):
                return None
            if (nuevo == dentro).all():
                break
            dentro = nuevo
        if r > p["circulo_radio_max_m"]:
            return None                                    # casi recta: eso es cosa de la parábola
        m.puntos = [q for q, ok in zip(m.puntos, dentro) if ok]
        x, y = x[dentro], y[dentro]
        resid = float(np.sqrt(np.mean((np.hypot(x - cx, y - cy) - r) ** 2)))
        cobertura = len(x) / max(1, len(self.filas))
        m.confianza = float(min(1.0, cobertura / p["cobertura_plena"]) * math.exp(-resid / p["resid_escala_m"]))
        # tangente en el punto más cercano, en el sentido de avance (+x)
        i0 = int(np.argmin(x))
        vx_, vy_ = x[i0] - cx, y[i0] - cy
        tx, ty = -vy_, vx_
        if tx < 0:
            tx, ty = -tx, -ty
        ang = math.atan2(ty, tx)
        m.angulo = float(ang)
        m.desplazamiento = float(y[i0] - math.tan(ang) * x[i0])
        m.curvatura = float((1.0 if cy > 0 else -1.0) / r)   # centro a la izquierda -> gira a la izquierda (+)
        return m.desplazamiento, math.tan(ang), m.curvatura / 2

    def _ajustar_parabola(self, m):
        """Primero con todos los puntos; si falla o sale con poca confianza, otra vez sembrando con la cadena
        desde los pies (en el robot real, muebles al costado tiraban la primera recta y se perdía la línea)."""
        p = self.cfg
        puntos0 = list(m.puntos)
        c = self._ajustar_parabola_desde(m, None)
        if c is not None and m.confianza >= p["circulo_si_conf_bajo"]:
            return c
        cad = self._cadena(puntos0)
        if len(cad) < p["min_puntos"] or len(cad) == len(puntos0):
            return c
        semilla = np.array([q in cad for q in puntos0])
        ms = Medida(t=m.t, puntos=puntos0)
        cs = self._ajustar_parabola_desde(ms, semilla)
        if cs is not None and (c is None or ms.confianza > m.confianza):
            m.puntos, m.confianza = ms.puntos, ms.confianza
            m.desplazamiento, m.angulo, m.curvatura = ms.desplazamiento, ms.angulo, ms.curvatura
            return cs
        return c

    def _ajustar_parabola_desde(self, m, semilla):
        """Recta o parábola (si hay puntos y profundidad suficientes) con rechazo de atípicos.
        Devuelve los coeficientes (c0, c1, c2) de y = c0 + c1 x + c2 x^2, o None."""
        p = self.cfg
        if len(m.puntos) < p["min_puntos"]:
            return None
        P = np.array([(q[0], q[1]) for q in m.puntos])
        x, y = P[:, 0], P[:, 1]
        dentro = np.ones(len(x), bool) if semilla is None else semilla.copy()
        for _ in range(3):
            xd, yd = x[dentro], y[dentro]
            grado = 2 if (len(xd) >= 5 and np.ptp(xd) > 0.8) else 1
            c = np.polyfit(xd, yd, grado)
            res = np.abs(y - np.polyval(c, x))
            nuevo = res < p["atipico_m"]
            if nuevo.sum() < p["min_puntos"]:
                return None
            if (nuevo == dentro).all():
                break
            dentro = nuevo
        m.puntos = [q for q, ok in zip(m.puntos, dentro) if ok]
        x, y = x[dentro], y[dentro]
        c2, c1, c0 = (c if len(c) == 3 else np.concatenate([[0.0], c]))
        m.desplazamiento = float(c0)                      # en los pies (x = 0), extrapolado
        m.angulo = float(math.atan(c1))                   # tangente en los pies
        m.curvatura = float(2 * c2 / (1 + c1 ** 2) ** 1.5)
        resid = float(np.sqrt(np.mean((y - np.polyval(c, x)) ** 2)))
        cobertura = len(x) / max(1, len(self.filas))
        m.confianza = float(min(1.0, cobertura / p["cobertura_plena"]) * math.exp(-resid / p["resid_escala_m"]))
        # Ajuste LOCAL con lo cercano (como ventana_local_m del equipo): con una recta y una curva cerrada en la
        # misma vista, la parábola entera sesga el ángulo y su residuo hunde la confianza aunque la línea se vea
        # bien. Lo cercano da desplazamiento y ángulo, y también puede dar la confianza (x peso_cercana).
        W = p.get("ventana_local_m", 0.0)
        cerca = x <= x.min() + W
        if W > 0 and cerca.sum() >= p["min_puntos"] and cerca.sum() < len(x):
            xl, yl = x[cerca], y[cerca]
            gl = 2 if (len(xl) >= 5 and np.ptp(xl) > 0.6) else 1
            cl = np.polyfit(xl, yl, gl)
            cl2, cl1, cl0 = (cl if len(cl) == 3 else np.concatenate([[0.0], cl]))
            resid_l = float(np.sqrt(np.mean((yl - np.polyval(cl, xl)) ** 2)))
            filas_l = max(1, sum(1 for xf in self.x_franjas if xf <= x.min() + W))
            conf_l = min(1.0, (len(xl) / filas_l) / p["cobertura_plena"]) * math.exp(-resid_l / p["resid_escala_m"])
            m.desplazamiento, m.angulo = float(cl0), float(math.atan(cl1))
            if gl == 2:
                m.curvatura = float(2 * cl2 / (1 + cl1 ** 2) ** 1.5)
            m.confianza = float(max(m.confianza, p["peso_cercana"] * conf_l))
        return c0, c1, c2
