"""Gráficos del informe a partir de los registros reales (datos/robot/*.csv)."""
import csv, math, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.join(os.path.dirname(__file__), "..", "datos", "robot")
SALIDA = os.path.join(os.path.dirname(__file__), "img")
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
TXT, TXT2, GRID, BANDA = "#191919", "#666666", "#e6e6e6", "#f1f1f1"

plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.edgecolor": TXT2, "axes.labelcolor": TXT,
    "xtick.color": TXT2, "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
    "lines.linewidth": 1.4, "axes.titlesize": 10, "axes.titleweight": "bold",
})

NIVELES = {
    1: dict(titulo="Nivel 1: recta de 3 m", tiradas=["20261203_043413", "20261203_043526", "20261203_043940",
            "20261203_044050", "20261203_044231"], fuente="percepcion", conf=0.35),
    2: dict(titulo="Nivel 2: curva de 90°, R 1 m", tiradas=["20261203_071432", "20261203_071821",
            "20261203_072026", "20261203_072149"], fuente="mapa"),
    3: dict(titulo="Nivel 3: la S con hueco de 40 cm", tiradas=["20261204_231914", "20261204_232238",
            "20261204_232412"], fuente="mapa"),
    4: dict(titulo="Nivel 4: esquina de 90°", tiradas=["20261205_004030", "20261205_004722", "20261205_005521",
            "20261205_005622"], fuente="percepcion", conf=0.6),
}


def leer(nivel, tirada):
    filas = list(csv.DictReader(open(os.path.join(BASE, f"real_n{nivel}_{tirada}.csv"))))
    col = {k: np.array([float(f[k]) if f[k] not in ("", "nan") else np.nan for f in filas])
           for k in ("t", "m_desp", "m_conf", "e_d", "vx", "vy", "vyaw", "yaw")}
    col["estado"] = np.array([f["estado"] for f in filas])
    # el tiempo empieza cuando el robot recibe la primera orden de avance o giro
    mov = np.where((np.abs(col["vx"]) > 1e-3) | (np.abs(col["vyaw"]) > 1e-3))[0]
    t0 = col["t"][mov[0]] if len(mov) else col["t"][0]
    col["t"] = col["t"] - t0
    return col


def error_lateral(nivel, c, cfg):
    if cfg["fuente"] == "percepcion":
        e = np.where(c["m_conf"] >= cfg["conf"], c["m_desp"], np.nan)
        # sin el giro y sin el final: cerca de la barra la percepción ve la T, no la línea
        e = np.where(np.isin(c["estado"], ["GIRO_ESQUINA", "APROXIMACION", "FIN"]), np.nan, e)
    else:
        e = c["e_d"].copy()
    return 100 * e


def fig_error():
    fig, ejes = plt.subplots(4, 1, figsize=(6.3, 8.6))
    for ax, (n, cfg) in zip(ejes, NIVELES.items()):
        ax.axhspan(-30, 30, color=BANDA, zorder=0, lw=0)
        for lim in (-30, 30):
            ax.axhline(lim, color=TXT2, lw=0.8, ls="--", zorder=1)
        for i, tir in enumerate(cfg["tiradas"]):
            c = leer(n, tir)
            m = c["t"] >= 0
            ax.plot(c["t"][m], error_lateral(n, c, cfg)[m], color=SERIES[i], label=tir.split("_")[1], zorder=2)
        if n == 4:
            ini, fin = [], []
            for tir in cfg["tiradas"]:
                c = leer(n, tir)
                g = c["t"][(c["estado"] == "GIRO_ESQUINA") & (c["t"] >= 0)]
                ini.append(g[0]); fin.append(g[-1])
            ax.axvspan(min(ini), max(fin), color="#e2e2e2", lw=0, zorder=0)
            ax.text((min(ini) + max(fin)) / 2, 0, "giro sobre el eje\nen la esquina", ha="center", va="center",
                    fontsize=8, color=TXT2)
        ax.text(0.995, 0.5, "límite ±30 cm", transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=7.5, color=TXT2) if False else None
        ax.set_title(cfg["titulo"], loc="left")
        ax.set_ylim(-60, 45)
        ax.set_xlim(left=0)
        ax.set_ylabel("error lateral (cm)")
        if n == 4:
            ax.legend(ncol=3, fontsize=7.5, loc="upper right", handlelength=1.5, columnspacing=1.0)
        else:
            ax.legend(ncol=5, fontsize=7.5, loc="lower left", handlelength=1.5, columnspacing=1.0)
        fuente = "percepción" if cfg["fuente"] == "percepcion" else "distancia al mapa (e_d)"
        ax.text(0.0, 1.02, "", transform=ax.transAxes)
        ax.annotate(f"medido con: {fuente}", xy=(1, 1.03), xycoords="axes fraction", ha="right", fontsize=7.5,
                    color=TXT2)
    ejes[-1].set_xlabel("tiempo desde la primera orden (s)")
    fig.tight_layout(h_pad=1.2)
    fig.savefig(os.path.join(SALIDA, "error_lateral.pdf"))
    plt.close(fig)


def a_estima(c, factor=1.14):
    """Trayectoria aproximada: yaw de la IMU y velocidad pedida x factor (sin odometría)."""
    t, vx, vy, yaw = c["t"], np.nan_to_num(c["vx"]), np.nan_to_num(c["vy"]), c["yaw"]
    x = np.zeros(len(t)); y = np.zeros(len(t))
    for k in range(1, len(t)):
        dt = t[k] - t[k - 1]
        u, v, a = factor * vx[k - 1], vy[k - 1], yaw[k - 1]
        x[k] = x[k - 1] + (u * math.cos(a) - v * math.sin(a)) * dt
        y[k] = y[k - 1] + (u * math.sin(a) + v * math.cos(a)) * dt
    m = t >= 0
    a0 = yaw[m][0]
    # girar para que la salida apunte hacia +y (arriba en el dibujo)
    r = math.pi / 2 - a0
    X = x * math.cos(r) - y * math.sin(r); Y = x * math.sin(r) + y * math.cos(r)
    X -= X[m][0]; Y -= Y[m][0]
    return X[m], Y[m]


def pista(n):
    """Pista montada en el laboratorio, salida en (0,0) hacia +y."""
    if n == 1:
        return [(np.array([0, 0]), np.array([0, 3.0]))], ((-0.3, 3.0), (0.3, 3.0))
    if n == 2:
        a = np.linspace(math.pi, math.pi / 2, 40)
        xs = np.r_[0, 0, 1 + np.cos(a), 2.5]; ys = np.r_[0, 1.5, 1.5 + np.sin(a), 2.5]
        return [(xs, ys)], ((2.5, 2.2), (2.5, 2.8))
    if n == 3:
        a1 = np.linspace(math.pi, 0, 60)
        x1 = np.r_[0, 0, 1.2 + 1.2 * np.cos(a1)]; y1 = np.r_[0, 1.0, 1.0 + 1.2 * np.sin(a1)]
        a2 = np.linspace(math.pi, 2 * math.pi, 60)
        # el hueco de 40 cm: el segundo semicírculo empieza 0.4 m más abajo
        x2 = np.r_[3.6 + 1.2 * np.cos(a2), 4.8]; y2 = np.r_[0.6 + 1.2 * np.sin(a2), 1.6]
        return [(x1, y1), (x2, y2)], ((4.5, 1.6), (5.1, 1.6))
    return [(np.array([0, 0, 2.0]), np.array([0, 2.2, 2.2]))], ((2.0, 1.9), (2.0, 2.5))


def fig_trayectorias():
    fig, ejes = plt.subplots(1, 4, figsize=(6.6, 3.0), gridspec_kw=dict(width_ratios=[0.55, 1.2, 2.0, 1.1]))
    for ax, (n, cfg) in zip(ejes, NIVELES.items()):
        tramos, barra = pista(n)
        for xs, ys in tramos:
            ax.plot(xs, ys, color="#333333", lw=4.5, solid_capstyle="butt", zorder=1)
        ax.plot(*zip(*barra), color="#333333", lw=4.5, zorder=1)
        c = leer(n, cfg["tiradas"][-1 if n != 4 else 0])
        X, Y = a_estima(c)
        ax.plot(X, Y, color=SERIES[0], lw=1.4, zorder=2)
        ax.set_aspect("equal")
        ax.set_title(f"Nivel {n}", loc="left")
        ax.tick_params(labelsize=7)
        ax.grid(True)
    ejes[0].plot([], [], color="#333333", lw=4, label="cinta (pista montada)")
    ejes[0].plot([], [], color=SERIES[0], lw=1.4, label="robot, a estima")
    fig.legend(*ejes[0].get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=8)
    fig.text(0.01, 0.02, "m", fontsize=7, color=TXT2)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(os.path.join(SALIDA, "trayectorias.pdf"))
    plt.close(fig)


def fig_ordenes():
    fig, ejes = plt.subplots(2, 4, figsize=(6.6, 3.6), sharey="row")
    for j, (n, cfg) in enumerate(NIVELES.items()):
        c = leer(n, cfg["tiradas"][-1 if n != 4 else 0])
        m = c["t"] >= 0
        ejes[0, j].plot(c["t"][m], c["vx"][m], color=SERIES[0])
        ejes[1, j].plot(c["t"][m], c["vyaw"][m], color=SERIES[1])
        ejes[0, j].set_title(f"Nivel {n}", loc="left")
        for ax in ejes[:, j]:
            ax.tick_params(labelsize=7)
            ax.set_xlim(left=0)
        ejes[1, j].set_xlabel("tiempo (s)", fontsize=8)
    ejes[0, 0].set_ylabel("vx (m/s)")
    ejes[1, 0].set_ylabel("vyaw (rad/s)")
    fig.tight_layout()
    fig.savefig(os.path.join(SALIDA, "ordenes.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    fig_error(); fig_ordenes()
    print("listo")
