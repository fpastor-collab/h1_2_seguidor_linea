"""Extrae los pesos de motion.pt (TorchScript de unitree_rl_gym) a .npz sin necesitar torch.
Arquitectura: LSTM(47->64) -> Linear(64->32) -> ELU -> Linear(32->12)."""
import sys, zipfile, numpy as np
src, dst = sys.argv[1], sys.argv[2]
z = zipfile.ZipFile(src)
raiz = z.namelist()[0].split('/')[0]
def t(i, shape):
    return np.frombuffer(z.read(f'{raiz}/data/{i}'), dtype='<f4').reshape(shape).copy()
np.savez(dst,
    w1=t(2, (32, 64)), b1=t(3, (32,)), w2=t(4, (12, 32)), b2=t(5, (12,)),
    w_ih=t(6, (256, 47)), w_hh=t(7, (256, 64)), b_ih=t(8, (256,)), b_hh=t(9, (256,)))
print('ok ->', dst)
