from setup_strings import singlephase_setup
from Julia_coupling import julia2pytorch
import numpy as np
import torch
def interp(data):
    edge_center_x = (data[:, :-1] + data[:, 1:]) / 2.0
    return edge_center_x
aperture = 50e-6
dx = 3.94e-6#aperture/15
delta_p_real=0.0011580397192002476
conversion=delta_p_real*1000/9810
aperture = np.load('/home/amarcato/frac_diff/dataset/DRP/314/sims/frac_15/aperture.npy')
aperture=torch.tensor(aperture)
setup_code = singlephase_setup(tuple(aperture.shape)[::-1], dx)
getfluxes = julia2pytorch("getfluxes", setup_code)
c = 1000 / 1e-3 * 9.81 / 12
k_cl = c * (aperture)**2 

k_int_cl = interp(k_cl)
p_cl = getfluxes(k_cl)
p_cl = p_cl.reshape(aperture.shape[:][::-1]).T[None, None, ]
v_cl = -torch.diff(p_cl) * k_int_cl / dx * conversion
print(v_cl.mean())
permeability_predicted_cl = (v_cl).mean() * 1e-6 /0.0011580397192002476 * 0.00100864
print(permeability_predicted_cl)
