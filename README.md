# Seguidor de línea H1-2: espacio de simulación (reto R40-RT-H1_2-0001)

**Reto R40-RT-H1_2-0001 (UTEC, Capacitación Unitree H1-2 – Robotics 4.0).** Franco Pastor Alatrista y Gianmarco Humpiri, diciembre de 2026.
El H1-2 sigue una cinta de 5 cm con solo la cámara IR de la cabeza y la IMU. Los cuatro niveles se superaron en el robot real, sin mando.

- **Informe:** [`informe/informe.pdf`](informe/informe.pdf)
- **Presentación:** [`presentacion/presentacion.pdf`](presentacion/presentacion.pdf)
- **Código del seguidor (los 5 bloques):** [`seguidor/`](seguidor/) · adaptador al robot real: [`robot/`](robot/)
- **Registros de las tiradas reales:** [`datos/robot/`](datos/robot/)

## Vídeos

| Nivel | Robot (celular) | Lo que ve el robot (cámara IR + detección) |
|---|---|---|
| 1 · recta de 3 m | [nivel1_robot.mp4](videos/nivel1_robot.mp4) | [nivel1_camara.mp4](videos/nivel1_camara.mp4) |
| 2 · curva de 90°, R 1 m | [nivel2_robot.mp4](videos/nivel2_robot.mp4) | [nivel2_camara.mp4](videos/nivel2_camara.mp4) |
| 3 · S con hueco de 40 cm | [nivel3_robot.mp4](videos/nivel3_robot.mp4) | [nivel3_camara.mp4](videos/nivel3_camara.mp4) |
| 4 · esquina de 90° | [nivel4_robot.mp4](videos/nivel4_robot.mp4) | [nivel4_camara.mp4](videos/nivel4_camara.mp4) |

Los vídeos del celular son del mismo día que los de la cámara, pero no necesariamente de la misma tirada. Los de la cámara corresponden a las tiradas 043526, 071821, 232412 y 004030 de `datos/robot/`. Todas las tiradas se hicieron a media velocidad (`--escala 0.5`).

## Simulación

MuJoCo + el modelo H1-2 de Unitree (12 gdl de piernas) + la política de marcha preentrenada
de `unitree_rl_gym` (LSTM, pesos cargados con numpy, sin torch), que hace el papel del control de
marcha de Unitree: el seguidor solo pide `Move(vx, vy, vyaw)`, como en el robot real.

## Uso

```bash
cd ~/h1_2_seguidor
python3 herramientas/medir_camara.py          # hito 1: altura, inclinación, zona ciega (-> datos/medida_camara.json)
python3 herramientas/escalon_vyaw.py          # 6.3.1: respuesta a un escalón de vyaw con la IMU
python3 correr.py --nivel 1 --ver --camara    # tirada con visor 3D y ventana de la cámara (pide teclear ANDAR)
python3 correr.py --nivel 1 --escala 0.5      # primeras tiradas de cada nivel a la mitad (reto, sección 10)
python3 correr.py --nivel 1 --simulacro       # calcula y registra sin mandar Move (hito 3)
python3 correr.py --nivel 1 --sin-confirmar --video --sortear-signo --semilla 3
```

Cada tirada deja `datos/tirada_n1_<fecha>.csv` (por ciclo), `.json` (métricas de la sección 9 y
verdad de la simulación: error lateral real de los pies, distancia de parada, éxito) y, con `--video`, `.mp4`.

## Estructura (los 5 bloques de la sección 5)

| Fichero | Bloque | Entrada -> salida |
|---|---|---|
| `seguidor/percepcion.py` | Percepción | imagen BGR (+ roll/pitch IMU) -> `Medida(t, desplazamiento m, angulo rad, curvatura 1/m, confianza 0-1, barra_x m)` |
| `seguidor/estimacion.py` | Estimación | Medida + yaw IMU + orden anterior -> estado (d, psi, kappa, barra_x, t_sin_linea) |
| `seguidor/control.py` | Control | estado -> (vx, vy, vyaw) saturados y suavizados |
| `seguidor/supervisor.py` | Supervisor | estado + orden + salud -> Move / StopMove (único que los llama) |
| `seguidor/registro.py` | Registro | todo -> CSV + JSON |
| `seguidor/config.yaml` | | ganancias, límites y geometría **medida** |
| `seguidor/geometria.py` | | píxel <-> suelo (proyección inversa sobre el plano) |
| `sim/robot_sim.py` | Robot simulado | `loco.Move/StopMove`, `camara.esperar_fotograma()`, `imu.leer()`, `salud()` |
| `sim/escena.py`, `sim/sim.yaml` | Mundo | pista, cámara, retardo, deriva, ruido (la "verdad": el seguidor no lo lee) |

Para pasar al robot real solo hay que escribir un `robot_real.py` con la misma interfaz
(`pyrealsense2` + `unitree_sdk2py.h1.LocoClient` + `rt/lowstate`). Los 5 bloques no cambian.

## Qué modela la simulación del reto (y qué no)

Modela:
- La cámara D435i en la cabeza, a 1.6 m, inclinada 37° hacia abajo, sin cuello. fy = 603.6, 640×480 a 30 fps, con color y profundidad.
- Una zona ciega de 1.02 m por delante de los pies.
- El balanceo de la cámara al andar (~2° de pico a pico).
- La deriva de rumbo de 2°/s, con signo sorteado en cada tirada, más la deriva propia de la política.
- Un retardo de 0.12 s en `Move`.
- La caducidad de la orden a 1 s: si no se manda nada, el robot se para.
- La saturación de velocidades que hace el propio robot.
- No hay odometría.
- Las manos del robot aparecen en la imagen.
- La sombra del propio robot.

No modela, o lo hace de otra forma:
- La cadencia de la política es de unos 2.4 pasos/s; la del robot real es de 1.43 Hz.
- La política gira algo sola incluso marchando en el sitio.
- La velocidad real es menor que la pedida: unos 0.3 m/s cuando se piden 0.4.
- Los intrínsecos son ideales (punto principal centrado) y la profundidad está alineada con el color. En la D435i real la profundidad tiene otros intrínsecos (fx = 378.8) y hay que alinearla.
- No hay latencia de WiFi ni de RPC variable. Tampoco hay desenfoque por movimiento ni exposición automática.
- Al llamar a `StopMove` el robot marcha en el sitio; no queda quieto en balance.

## Primera tirada del nivel 1 (semilla 7, a escala 1, antes de las correcciones)

- **Percepción:** bien. El 59 % del tiempo con confianza por encima del umbral, y 1.8 ms por fotograma.
- **Estimación de la barra:** 1.58 m estimados frente a 1.60 m reales.
- **Control:** se quedó con un error de rumbo constante de 6°. La deriva anulaba el giro que pedía el control proporcional. Los pies llegaron a separarse 0.52 m de la línea y el robot paró 13 cm antes de la barra.
- **Resultado:** no cuenta como éxito.
- **Corrección:** término integral `ki_yaw` en el control, y APROXIMACIÓN solo cuando la barra está a menos de 1.7 m. **Falta probarla.**

## Robot real (marcha de fábrica de Unitree)

El código del seguidor corre en el **PC2** (192.168.123.164, usuario `unitree`, nunca con sudo) y mueve el
robot con la **marcha de fábrica**, que corre en el PC1 (cerrado), pidiéndole velocidades por RPC con
`LocoClient.Move(vx, vy, vyaw, continous_move=False)` (dura 1 s: si el programa muere, el robot para solo).
La IMU llega por `rt/lowstate` (DDS) y la D435i por un proceso aparte con sudo que publica por ZMQ.

| Fichero | Qué hace |
|---|---|
| `robot/robot_real.py` | `H1_2Real`: la misma interfaz que `sim/robot_sim.py` (loco, camara, imu, salud) |
| `robot/camara_servidor.py` | D435i (color 640×480, 30 fps; `--profundidad --emisor` para calibrar) → ZMQ 127.0.0.1:5556 |
| `robot/camara.sh`, `robot/seguidor.sh`, `robot/instalar.sh` | lanzadores; desde el PC se reenvían solos por SSH al PC2 |
| `seguidor/config_robot.yaml` | geometría y marcha medidas en el robot real (sobrescribe `config.yaml`) |

```bash
./robot/instalar.sh                              # copia a ~/h1_2_seguidor del PC2 (no toca ~/robotics40)
./robot/camara.sh                                # D435i con sudo, en segundo plano
# robot en FSM 201 con el mando (L2 + arriba); operador con L2 + B listo
./robot/seguidor.sh --nivel 1 --simulacro        # hito 3: no manda Move, el operador lleva el robot
./robot/seguidor.sh --nivel 1                    # en el robot la escala por defecto es 0.5
```

Sin probar en el robot: solo se ha comprobado en este PC con el SDK y la cámara simulados.
