# Repetición fuera de línea: video crudo + IMU y órdenes REGISTRADAS (lazo abierto: vale mientras la
# trayectoria real se parezca a lo que habría hecho el código nuevo).
import sys,csv,math,cv2,numpy as np,types
sys.path.insert(0,'/home/utec/h1_2_seguidor')
from robot.probar_camara import cargar_cfg
from seguidor.percepcion import Percepcion
from seguidor.estimacion import Estimador
from seguidor.control import Control
from seguidor.supervisor import Supervisor
base=sys.argv[1]
cfg=cargar_cfg(); cfg["percepcion"]["detectar_esquina"]=False
r=list(csv.DictReader(open(base+'.csv')))
cap=cv2.VideoCapture(base+'_crudo.mp4')
per,est,ctl=Percepcion(cfg),Estimador(cfg),Control(cfg,escala=0.5)
loco=types.SimpleNamespace(Move=lambda *a:None,StopMove=lambda:None)
sup=Supervisor(cfg,loco,simulacro=True)
orden=(0,0,0); t0=float(r[0]['t']); tp=None
for i,x in enumerate(r):
    ok,f=cap.read()
    if not ok: break
    t=float(x['t']); roll,pitch,yaw=float(x['roll']),float(x['pitch']),float(x['yaw'])
    dt=0 if tp is None else t-tp; tp=t
    pred=est.camino_robot() if est.valida else None
    med=per.procesar(f,t,roll,pitch,prediccion=pred)
    est.actualizar(med,yaw,orden)
    prop=ctl.calcular(est,dt); sup.decidir(t,est,med,prop)
    orden=(float(x['vx']),float(x['vy']),float(x['vyaw']))   # lo que el robot hizo de verdad
    if i%30==0 or sup.estado in('FIN','EMERGENCIA'):
        print(f"{t-t0:6.2f} {sup.estado:12s} e_barra {est.barra_x if est.barra_x is not None else float('nan'):.2f} e_psi {math.degrees(est.psi):+6.1f}  propuesta vx {prop[0]:.2f} vyaw {prop[2]:+.2f}  (registro e_barra {x['e_barra'][:5]})")
    if sup.estado in('FIN','EMERGENCIA'): print("->",sup.motivo); break
