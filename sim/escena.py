"""Genera el MJCF de la escena: H1-2 (12 gdl de piernas) + cámara D435i en la cabeza + pista del nivel.

Convenciones del mundo: el robot sale en el origen mirando a +x; z arriba.
La pista se describe como una polilínea (lista de puntos) más la barra de fin.
"""
import math
import os

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
MODELO = os.path.join(AQUI, "modelo")

CINTA_ANCHO = 0.05      # m, enunciado: cinta de 5 cm
CINTA_ALTO = 0.0008     # m, solo visual
BARRA_LARGO = 0.60      # m, barra transversal de fin
CUADRO_LADO = 0.60      # m, cuadro de salida


# ----------------------------------------------------------------------------- pistas
def pista_nivel1(desalineacion_deg=10.0, largo=4.0):
    """Recta (4 m en el enunciado; el largo se fija en sim.yaml) que arranca bajo el robot, girada `desalineacion_deg` respecto de su rumbo."""
    a = math.radians(desalineacion_deg)
    p0 = np.array([0.0, 0.0])
    p1 = p0 + largo * np.array([math.cos(a), math.sin(a)])
    return {"nombre": "nivel1", "puntos": [p0, p1], "rumbo_salida": a}


def trazar(tramos, paso_m=0.05):
    """tramos: [("recta", L), ("arco", R, grados con signo: + izquierda, - derecha),
    ("giro", grados con signo): esquina sin radio] -> puntos y s."""
    p, rumbo = np.array([0.0, 0.0]), 0.0
    pts = [p.copy()]
    for t in tramos:
        if t[0] == "giro":
            rumbo += math.radians(t[1])
        elif t[0] == "recta":
            p = p + t[1] * np.array([math.cos(rumbo), math.sin(rumbo)])
            pts.append(p.copy())
        else:
            R, ang = t[1], math.radians(t[2])
            n = max(4, int(math.ceil(abs(ang) * R / paso_m)))
            for _ in range(n):
                da = ang / n
                cuerda = 2 * R * math.sin(abs(da) / 2)
                p = p + cuerda * np.array([math.cos(rumbo + da / 2), math.sin(rumbo + da / 2)])
                rumbo += da
                pts.append(p.copy())
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    return pts, s


def _recortar(pts, s, desde, hasta):
    """Polilínea entre las abscisas desde..hasta (interpolando los extremos)."""
    out = []
    for i in range(len(pts) - 1):
        a, b = s[i], s[i + 1]
        if b < desde or a > hasta:
            continue
        def en(x):
            return pts[i] + (pts[i + 1] - pts[i]) * (x - a) / (b - a)
        if not out:
            out.append(en(max(a, desde)))
        out.append(en(min(b, hasta)))
    return out


def _punto_en(pts, s, x):
    i = int(np.clip(np.searchsorted(s, x) - 1, 0, len(pts) - 2))
    d = pts[i + 1] - pts[i]
    return pts[i] + d * (x - s[i]) / (s[i + 1] - s[i]), math.atan2(d[1], d[0])


def pista_nivel2(recta1_m=2.0, radio_m=1.0, recta2_m=2.0, sentido="derecha", angulo_deg=90):
    sg = -1 if sentido == "derecha" else 1
    pts, _ = trazar([("recta", recta1_m), ("arco", radio_m, sg * angulo_deg), ("recta", recta2_m)])
    return {"nombre": "nivel2", "puntos": pts, "rumbo_salida": 0.0}


def pista_nivel3(recta1_m=2.0, radio_m=1.0, angulo_deg=90, recta2_m=2.0, primera="derecha",
                 hueco_m=0.40, sombra_m=1.0, sombra_brillo=0.40, sombra_en="primera_curva"):
    """S: recta, curva, contracurva, recta. Hueco en la unión de las curvas y zona en sombra."""
    sg = -1 if primera == "derecha" else 1
    tramos = [("recta", recta1_m), ("arco", radio_m, sg * angulo_deg),
              ("arco", radio_m, -sg * angulo_deg), ("recta", recta2_m)]
    pts, s = trazar(tramos)
    union = recta1_m + radio_m * math.radians(angulo_deg)
    visibles = [_recortar(pts, s, 0, union - hueco_m / 2), _recortar(pts, s, union + hueco_m / 2, s[-1])]
    c_sombra = recta1_m + radio_m * math.radians(angulo_deg) / 2 if sombra_en == "primera_curva" else union
    centro, rumbo = _punto_en(pts, s, c_sombra)
    sombra = ({"centro": centro, "rumbo": rumbo, "largo": sombra_m, "ancho": 3.0, "brillo": sombra_brillo}
              if sombra_m > 0 else None)
    return {"nombre": "nivel3", "puntos": pts, "tramos": visibles, "rumbo_salida": 0.0, "sombra": sombra}


def pista_nivel4(recta1_m=2.0, recta2_m=2.0, sentido="derecha"):
    """Esquina de 90° en ángulo recto (sin radio) seguida de recta y barra de fin."""
    sg = -1 if sentido == "derecha" else 1
    pts, _ = trazar([("recta", recta1_m), ("giro", sg * 90), ("recta", recta2_m)])
    return {"nombre": "nivel4", "puntos": pts, "rumbo_salida": 0.0}


PISTAS = {1: pista_nivel1, 2: pista_nivel2, 3: pista_nivel3, 4: pista_nivel4}


# ----------------------------------------------------------------------------- geometría
def _segmento(nombre, p, q, ancho, rgba, z=CINTA_ALTO / 2):
    c = (p + q) / 2
    d = q - p
    L = float(np.linalg.norm(d))
    yaw = math.atan2(d[1], d[0])
    return (f'<geom name="{nombre}" type="box" pos="{c[0]:.4f} {c[1]:.4f} {z:.5f}" '
            f'size="{L/2:.4f} {ancho/2:.4f} {CINTA_ALTO/2:.5f}" euler="0 0 {yaw:.5f}" '
            f'material="cinta" contype="0" conaffinity="0" group="2"/>')


def geoms_pista(pista, cuadro_salida=True):
    g = []
    pts = pista["puntos"]
    k = 0
    for tramo in pista.get("tramos", [pts]):          # los huecos son tramos que no se pintan
        for i in range(len(tramo) - 1):
            g.append(_segmento(f"linea{k}", tramo[i], tramo[i + 1], CINTA_ANCHO, None))
            k += 1
        for i in range(1, len(tramo) - 1):               # esquina viva: tapar el cuadrado exterior
            a, b = tramo[i] - tramo[i - 1], tramo[i + 1] - tramo[i]
            giro = abs(math.atan2(a[0] * b[1] - a[1] * b[0], a @ b))
            if giro > math.radians(30):
                yaw = math.atan2(a[1], a[0])
                g.append(f'<geom name="esquina{i}_{k}" type="box" pos="{tramo[i][0]:.4f} {tramo[i][1]:.4f} '
                         f'{CINTA_ALTO / 2:.5f}" size="{CINTA_ANCHO / 2:.4f} {CINTA_ANCHO / 2:.4f} {CINTA_ALTO / 2:.5f}" '
                         f'euler="0 0 {yaw:.5f}" material="cinta" contype="0" conaffinity="0" group="2"/>')
    sb = pista.get("sombra")
    if sb:
        # sombra REAL: una placa a 2.4 m (por encima de la cámara, que mira hacia abajo: no la ve)
        # tapa los focos de esa zona. Con varios focos la sombra sale con penumbra, como en el laboratorio.
        c, r = sb["centro"], sb["rumbo"]
        g.append(f'<geom name="placa_sombra" type="box" pos="{c[0]:.4f} {c[1]:.4f} 2.4" '
                 f'size="{sb["largo"]/2:.3f} {sb["ancho"]/2:.3f} 0.005" euler="0 0 {r:.4f}" '
                 f'rgba="0.3 0.3 0.3 1" contype="0" conaffinity="0" group="3"/>')
    # barra de fin: perpendicular al último tramo, centrada en el último punto
    d = pts[-1] - pts[-2]
    d = d / np.linalg.norm(d)
    n = np.array([-d[1], d[0]])
    g.append(_segmento("barra_fin", pts[-1] - n * BARRA_LARGO / 2, pts[-1] + n * BARRA_LARGO / 2,
                       CINTA_ANCHO, None))
    if cuadro_salida:
        # cuadro de 60x60 alineado con la línea, centrado en el robot (pies)
        d0 = pts[1] - pts[0]
        d0 = d0 / np.linalg.norm(d0)
        n0 = np.array([-d0[1], d0[0]])
        h = CUADRO_LADO / 2
        esq = [pts[0] + h * (sx * d0 + sy * n0) for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
        for i in range(4):
            g.append(_segmento(f"cuadro{i}", esq[i], esq[(i + 1) % 4], CINTA_ANCHO, None))
    return "\n    ".join(g)


def _xml_robot_con_camara(cam):
    """Lee el MJCF del H1-2 y mete la cámara (y un sitio para ella) dentro de torso_link."""
    with open(os.path.join(MODELO, "h1_2_12dof.xml")) as f:
        txt = f.read()
    th = math.radians(cam["inclinacion_deg"])
    ps = math.radians(cam.get("yaw_deg", 0.0))
    # MuJoCo: la cámara mira por -z local, x local = derecha de la imagen, y local = arriba.
    f = np.array([math.cos(th) * math.cos(ps), math.cos(th) * math.sin(ps), -math.sin(th)])
    xd = np.array([math.sin(ps), -math.cos(ps), 0.0])
    yu = np.cross(-f, xd)
    xyaxes = " ".join(f"{v:.6f}" for v in (*xd, *yu))
    fovy = math.degrees(2 * math.atan(cam["alto"] / 2 / cam["fy"]))
    x, y, z = cam["pos_torso"]
    linea = (f'<camera name="d435i" pos="{x} {y} {z}" xyaxes="{xyaxes}" fovy="{fovy:.4f}"/>\n'
             f'        <site name="d435i" pos="{x} {y} {z}" size="0.015" rgba="1 0 0 1"/>')
    # antebrazos: en el modelo de 12 gdl los brazos son rígidos con el antebrazo horizontal (las manos
    # tapan la cámara). En la marcha real cuelgan: se bajan girando el codo.
    a = math.radians(cam.get("bajar_antebrazos_deg", 70.0))
    q = f'quat="{math.cos(a/2):.6f} 0 {math.sin(a/2):.6f} 0"'
    for lado, y in (("left", "0.0329"), ("right", "-0.0329")):
        viejo = f'<body name="{lado}_elbow_pitch_link" pos="0.006 {y} -0.182">'
        assert viejo in txt, viejo
        txt = txt.replace(viejo, viejo[:-1] + f" {q}>")
    marca = '<body name="torso_link">'
    assert marca in txt
    txt = txt.replace(marca, marca + "\n        " + linea, 1)
    # quitar el <mujoco> envolvente para poder incrustarlo
    return txt


def _luces(pista, il):
    """Iluminación. 'laboratorio': rejilla de focos en el techo (sombras suaves múltiples, luz
    desigual y reflejos en el suelo brillante, como en las fotos del laboratorio de UTEC)."""
    if il["tipo"] != "laboratorio":
        return ('<light name="techo1" pos="1.5 0 4" dir="0 0 -1" diffuse="0.5 0.5 0.5" castshadow="true"/>\n'
                '    <light name="techo2" pos="4 1 4" dir="0 0 -1" diffuse="0.35 0.35 0.35" castshadow="false"/>')
    P = np.array(pista["puntos"])
    lo, hi = P.min(0) - 1.5, P.max(0) + 1.5
    sx, sy = il["separacion_m"]
    xs = np.arange(lo[0], hi[0] + 1e-6, sx)
    ys = np.arange(lo[1], hi[1] + 1e-6, sy)
    xs += (hi[0] - xs[-1]) / 2
    ys += (hi[1] - ys[-1]) / 2
    luz = il["intensidad"]
    out, k = [], 0
    for x in xs:
        for y in ys:
            sombra = "true" if k < il["max_con_sombra"] else "false"
            out.append(f'<light name="foco{k}" pos="{x:.2f} {y:.2f} {il["altura_m"]}" dir="0 0 -1" '
                       f'diffuse="{luz} {luz} {luz*0.97:.3f}" specular="{il["especular"]} {il["especular"]} {il["especular"]}" '
                       f'cutoff="{il["apertura_deg"]}" exponent="{il["exponente"]}" '
                       f'attenuation="1 0 {il["atenuacion"]}" bulbradius="{il["radio_foco_m"]}" castshadow="{sombra}"/>')
            k += 1
    return "\n    ".join(out)


def construir_xml(pista, cam, cuadro_salida=True, sombras=True, iluminacion=None, materiales=None):
    il = iluminacion or {"tipo": "simple", "ambiente": 0.25}
    mt = materiales or {"suelo_rgba": [0.82, 0.81, 0.78], "suelo_especular": 0.05, "suelo_brillo": 0.1,
                        "cinta_rgba": [0.07, 0.07, 0.08]}
    sr, cr = mt["suelo_rgba"], mt["cinta_rgba"]
    robot = _xml_robot_con_camara(cam)
    # separamos cabecera (compiler/default/asset) y worldbody del robot
    ini_wb = robot.index("<worldbody>") + len("<worldbody>")
    fin_wb = robot.index("</worldbody>")
    cuerpo_robot = robot[ini_wb:fin_wb]
    cabecera = robot[:ini_wb - len("<worldbody>")]
    resto = robot[fin_wb + len("</worldbody>"):]          # actuadores, sensores, </mujoco>
    cabecera = cabecera.replace('meshdir="meshes/"', f'meshdir="{os.path.join(MODELO, "meshes")}/"')

    escena = f"""
  <visual>
    <global offwidth="{cam['ancho']}" offheight="{cam['alto']}" azimuth="-130" elevation="-25"/>
    <headlight diffuse="0 0 0" ambient="{il['ambiente']} {il['ambiente']} {il['ambiente']}" specular="0 0 0"/>
    <quality shadowsize="{4096 if sombras else 0}"/>
    <map znear="0.01" shadowscale="0.9"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.75 0.8 0.85" rgb2="0.4 0.45 0.5" width="256" height="256"/>
    <material name="suelo" rgba="{sr[0]} {sr[1]} {sr[2]} 1" specular="{mt['suelo_especular']}" shininess="{mt['suelo_brillo']}" reflectance="0"/>
    <material name="cinta" rgba="{cr[0]} {cr[1]} {cr[2]} 1" specular="0.02" shininess="0" reflectance="0"/>
  </asset>
  <worldbody>
    {_luces(pista, il)}
    <geom name="suelo" type="plane" size="0 0 0.05" material="suelo"/>
    {geoms_pista(pista, cuadro_salida)}
"""
    return cabecera + escena + cuerpo_robot + "  </worldbody>" + resto


def escribir_escena(pista, cam, **kw):
    """Escribe el XML junto al modelo (para que resuelva rutas) y devuelve la ruta."""
    ruta = os.path.join(MODELO, f"escena_{pista['nombre']}.xml")
    with open(ruta, "w") as f:
        f.write(construir_xml(pista, cam, **kw))
    return ruta
