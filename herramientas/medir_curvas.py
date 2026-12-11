import os, sys, math, cv2, numpy as np
RAIZ="/home/utec/h1_2_seguidor"; sys.path.insert(0,RAIZ)
from robot.probar_camara import cargar_cfg
from seguidor.percepcion import Percepcion
base=sys.argv[1]
cfg=cargar_cfg(); cfg["percepcion"]["detectar_esquina"]=False
cfg["percepcion"]["cinta_saltos_hueco"]=1; cfg["percepcion"]["cinta_corte_t_m"]=0.12
per=Percepcion(cfg); cap=cv2.VideoCapture(base+"_crudo.mp4"); i=0; F=[]
while True:
    ok,f=cap.read()
    if not ok: break
    m=per.procesar(f,i/30); t=i/30; i+=1
    P=np.array([(q[0],q[1]) for q in m.puntos]) if len(m.puntos)>=6 else None
    if P is None or m.confianza<0.6: continue
    x,y=P[:,0],P[:,1]; sel=x<1.2       # solo lo cercano (antes del hueco / 2.º arco)
    if sel.sum()<6: continue
    x,y=x[sel],y[sel]
    A=np.column_stack([x,y,np.ones(len(x))]); D,E,Fc=np.linalg.lstsq(A,-(x**2+y**2),rcond=None)[0]
    cx,cy=-D/2,-E/2; r2=cx*cx+cy*cy-Fc
    if r2<=0: continue
    r=math.sqrt(r2)
    if not (0.8<r<1.8): continue
    dc=math.hypot(cx,cy); dentro=r-dc          # >0: pies dentro de la curva
    # rumbo: tangente en el punto del círculo más cercano a los pies vs eje x del robot
    ux,uy=-cx/dc,-cy/dc; tx,ty=-uy,ux
    if tx<0: tx,ty=-tx,-ty
    ang=math.atan2(ty,tx)   # + = la cinta se va a la izquierda del rumbo del robot
    F.append((t,dentro,math.degrees(ang),r,1 if cy>0 else -1,x.min()))
F=np.array(F)
for t0 in np.arange(0,F[-1,0],2):
    s=F[(F[:,0]>=t0)&(F[:,0]<t0+2)]
    if len(s)<5: continue
    print(f"{t0:4.0f}s n{len(s):3d} giro {'IZQ' if np.median(s[:,4])>0 else 'DER'} R{np.median(s[:,3]):5.2f} pies dentro {100*np.median(s[:,1]):6.1f} cm  rumbo vs tangente {np.median(s[:,2]):6.1f}°  xmin {np.median(s[:,5]):.2f}")
