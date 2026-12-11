"""Servidor de la D435i (corre con SUDO, lo lanza robot/camara.sh). Publica cada fotograma por ZMQ en
127.0.0.1 para el seguidor, que corre SIN sudo (el DDS de Unitree no arranca como root).
No importa nada de unitree_sdk2py.

Mensaje ZMQ multiparte: [cabecera JSON, bloque crudo por flujo]. Flujos: ir (IR izquierda, y8 640x480, sin
emisor: por defecto, es lo que usa el seguidor) o color (BGR 640x480, con --flujo color) y, con --profundidad,
prof (z16, en el punto de vista de la IR, o alineada al color). t_rx = time.monotonic() del PC2, el mismo reloj que la IMU.
Si la cámara deja de dar fotogramas la reabre y, tras tres fallos, hace hardware_reset (camara.py).
"""
import argparse
import json
import signal
import sys
import time

import numpy as np
import pyrealsense2 as rs
import zmq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zmq", default="tcp://127.0.0.1:5556")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--profundidad", action="store_true", help="añade la profundidad alineada (calibrar)")
    ap.add_argument("--emisor", action="store_true", help="emisor IR encendido (solo para calibrar)")
    ap.add_argument("--flujo", choices=["ir", "color"], default="ir",
                    help="ir: IR izquierda y8 sin emisor (lo que usa el seguidor, como el equipo); color: bgr8")
    a = ap.parse_args()

    pub = zmq.Context.instance().socket(zmq.PUB)
    pub.setsockopt(zmq.SNDHWM, 4)
    pub.setsockopt(zmq.LINGER, 0)
    pub.bind(a.zmq)
    salir = []
    signal.signal(signal.SIGTERM, lambda *_: salir.append(1))
    signal.signal(signal.SIGINT, lambda *_: salir.append(1))

    fallos = 0
    while not salir:
        pipe = None
        try:
            cfg = rs.config()
            ir = a.flujo == "ir"
            if ir:
                cfg.enable_stream(rs.stream.infrared, 1, 640, 480, rs.format.y8, a.fps)
            else:
                cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, a.fps)
            if a.profundidad:
                cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, a.fps)
            pipe = rs.pipeline()
            perfil = pipe.start(cfg)
            sensor = perfil.get_device().first_depth_sensor()
            sensor.set_option(rs.option.emitter_enabled, 1.0 if a.emisor else 0.0)
            # la profundidad ya sale en el punto de vista de la IR izquierda: solo hay que alinearla con el color
            alinear = rs.align(rs.stream.color) if (a.profundidad and not ir) else None
            sp = perfil.get_stream(rs.stream.infrared, 1) if ir else perfil.get_stream(rs.stream.color)
            i = sp.as_video_stream_profile().get_intrinsics()
            print(f"[CAMARA] en marcha: {a.flujo} fx {i.fx:.1f} fy {i.fy:.1f} cx {i.ppx:.1f} cy {i.ppy:.1f}"
                  f"  (copiar a seguidor/config_robot.yaml)", flush=True)
            fallos = 0
            while not salir:
                frames = pipe.wait_for_frames(5000)
                if alinear is not None:
                    frames = alinear.process(frames)
                c = frames.get_infrared_frame(1) if ir else frames.get_color_frame()
                if not c:
                    continue
                flujos, partes = [], []
                for nombre, fr in ((a.flujo, c), ("prof", frames.get_depth_frame() if a.profundidad else None)):
                    if fr:
                        arr = np.ascontiguousarray(np.asanyarray(fr.get_data()))
                        flujos.append([nombre, list(arr.shape), arr.dtype.str])
                        partes.append(arr.tobytes())
                cab = {"t_rx": time.monotonic(), "n": c.get_frame_number(), "flujos": flujos,
                       "escala_prof": sensor.get_depth_scale()}
                pub.send_multipart([json.dumps(cab).encode()] + partes)
        except Exception as e:
            fallos += 1
            print(f"[CAMARA] error ({fallos}): {e}", flush=True)
        finally:
            if pipe is not None:
                try:
                    pipe.stop()
                except Exception:
                    pass
        if fallos >= 3:
            for dev in rs.context().query_devices():
                print("[CAMARA] hardware_reset", flush=True)
                dev.hardware_reset()
            time.sleep(10)
            fallos = 0
        elif not salir:
            time.sleep(2)
    print("[CAMARA] cerrada", flush=True)
    sys.exit(0)


if __name__ == "__main__":
    main()
