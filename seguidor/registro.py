"""Bloque REGISTRO: CSV por ciclo + IMU a 100 Hz + resumen JSON con las métricas de la sección 9.
En simulación añade columnas de verdad de terreno (v_*), que en el robot real no existen."""
import csv
import json
import math
import os
import time

import numpy as np


class Registro:
    CAMPOS = ["t", "estado", "m_desp", "m_ang", "m_curv", "m_conf", "m_barra", "m_ms",
              "e_d", "e_psi", "e_kappa", "e_barra", "e_v", "vx", "vy", "vyaw",
              "roll", "pitch", "yaw"]

    def __init__(self, carpeta, nombre, meta):
        os.makedirs(carpeta, exist_ok=True)
        self.base = os.path.join(carpeta, nombre)
        self.meta = meta
        self.f = open(self.base + ".csv", "w", newline="")
        self.w = None
        self.filas = []

    def fila(self, **kw):
        if self.w is None:
            self.campos = self.CAMPOS + sorted(k for k in kw if k not in self.CAMPOS)
            self.w = csv.DictWriter(self.f, self.campos)
            self.w.writeheader()
        self.w.writerow({k: (f"{v:.5f}" if isinstance(v, float) else v) for k, v in kw.items()})
        self.filas.append(kw)

    def cerrar(self, conf_umbral):
        self.f.close()
        F = self.filas
        if not F:
            return {}
        con_linea = [r for r in F if r["m_conf"] >= conf_umbral]
        desp = np.array([abs(r["m_desp"]) for r in con_linea]) if con_linea else np.array([np.nan])
        en_marcha = [r for r in F if r["estado"] not in ("ESPERA",)]
        res = {
            **self.meta,
            "estado_final": F[-1]["estado"],
            "tiempo_recorrido_s": round(en_marcha[-1]["t"] - en_marcha[0]["t"], 2) if en_marcha else None,
            "error_lateral_percepcion_medio_m": round(float(np.nanmean(desp)), 3),
            "error_lateral_percepcion_max_m": round(float(np.nanmax(desp)), 3),
            "porcentaje_confianza_sobre_umbral": round(100 * len(con_linea) / len(F), 1),
            "roll_max_deg": round(math.degrees(max(abs(r["roll"]) for r in F)), 1),
            "pitch_max_deg": round(math.degrees(max(abs(r["pitch"]) for r in F)), 1),
            "intervenciones_mando": 0,
            "percepcion_ms_medio": round(float(np.mean([r["m_ms"] for r in F])), 1),
        }
        if "v_err_lat_pies" in F[0]:                       # solo en simulación
            err = np.array([abs(r["v_err_lat_pies"]) for r in en_marcha or F])
            res["sim_error_lateral_pies_max_m"] = round(float(err.max()), 3)
            res["sim_distancia_parada_m"] = round(-F[-1]["v_a_barra"], 3)   # + = se pasó de la barra
            res["sim_exito"] = bool(res["estado_final"] == "FIN" and err.max() <= 0.30
                                    and abs(F[-1]["v_a_barra"]) <= 0.30)
        with open(self.base + ".json", "w") as f:
            json.dump(res, f, indent=2, ensure_ascii=False)
        return res
