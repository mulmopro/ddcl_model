import torch
from torch.nn import functional as F
from torch import nn
from torch.optim import Adam
from torch.autograd import grad
from pytorch_lightning.core import LightningModule
from src.setup_strings import singlephase_setup
from src.Julia_coupling import julia2pytorch
from model import MS_Net
import numpy as np
import os
import glob
from pathlib import Path

class DPmodel(LightningModule):
    def __init__(self, data_config, model_config):
        super().__init__()
        self.save_hyperparameters()

        self.hparams.domain_size = data_config['domain_size']
        self.hparams.aperture = data_config['aperture_value']
        self.hparams.dx = self.hparams.aperture/data_config['aperture_cells']
        self.hparams.conversion = data_config['conversion']
        self.hparams.rho = 1000 # density
        self.hparams.mu = 1e-3 # viscosity
        self.hparams.g = 9.81
        self.hparams.device_training = data_config['device']
        self.hparams.domain_size = data_config['domain_size']
        self.hparams.LR = model_config['lr']
        self.hparams.batch_size = data_config['num_batches']
        self.hparams.max_aperture = data_config['max_aperture']
        self.hparams.num_scales = model_config['num_scales']
        
        self.hparams.grad_clip = model_config['grad_clip']
        self.hparams.accum_grad = model_config['accum_grad']
        self.hparams.loss_mean_weight = model_config['loss_mean_weight']
        self.hparams.loss_field_weight = model_config['loss_field_weight']

        # setup DPFEHM
        setup_code = singlephase_setup((self.hparams.domain_size[::-1]), self.hparams.dx, self.hparams.aperture)
        self.getfluxes = julia2pytorch("getfluxes", setup_code)
        
        # init DPFEHM
        c = self.hparams.rho * self.hparams.g / (12.0 * self.hparams.mu)

        b0 = torch.full(
            (data_config["domain_size_x"] * data_config["domain_size_y"],),
            self.hparams.aperture,
        ).requires_grad_(True)

        T0 = c * b0**3

        p = self.getfluxes(T0)
        _ = grad(p.sum(), [b0])[0]

        self.automatic_optimization = False
        

        self.network = MS_Net( 
                        num_scales   = model_config['num_scales'],
                        num_features = model_config['num_features'], 
                        num_filters  = model_config['num_filters'],
                        f_mult       = model_config['f_mult'],
                        num_layers   = model_config['num_layers'],
                        padding_mode = model_config['padding_mode'],
                        norm_type    = model_config['norm_type'],
                        activation   = model_config['activation'],
                        )
        
    def _compute_velocity(self, features, mask, sf, dx, conversion):
        """
        Computes pressure with Julia using transmissivity T = rho*g*b^3/(12*mu),
        then computes either integrated flux q or mean fracture velocity v.
        """
        c = self.hparams.rho * self.hparams.g / (12.0 * self.hparams.mu)

        aperture = features[-1][:, :1, :, :] * self.hparams.max_aperture

        correction = self.network(features, mask)
        correction = F.softplus(correction[-1])

        # transmissivity: [m^2/s]
        T_solver = c * aperture**3 * correction

        # edge-centered transmissivity
        T_int = self.interp(T_solver)

        # edge-centered aperture
        aperture_int = self.interp(aperture).clamp_min(1e-12)

        # Julia pressure solve using transmissivity formulation
        p = self.getfluxes(T_solver.to("cpu"))

        p = p.reshape(tuple(aperture.shape[2:])[::-1]).T[None, None, :].to(
            self.hparams.device_training
        )

        # hydraulic-head gradient
        dpdx = torch.diff(p, dim=-1) / dx

        # integrated flux per unit width: [m^2/s]
        q = -T_int * dpdx * conversion

        # mean velocity: [m/s]
        v = q / aperture_int

        return {
            "v": v,
            "q": q,
            "correction": correction,
            "T_solver": T_solver,
            "aperture": aperture,
            "p": p,
        }
    
    def forward(self, features, mask, sf, dx, conversion):  
        outputs = self._compute_velocity(features, mask, sf, dx, conversion)
        return outputs['v']
    
  

    def configure_optimizers(self):
        return Adam(self.parameters(), lr=self.hparams.LR)

    def training_step(self, batch, batch_idx):
        features, y, mask, idx, folder_id, frac_id, delta_p, l_real, sf, source=batch
        conversion=delta_p*1000/9810
        dx = l_real/features[-1][:,:1,:,:] .shape[3]
        opt = self.optimizers()
        yhat = self(features, mask, sf, dx, conversion)
        mean_loss = (torch.abs(y.mean()-yhat.mean())**2)
        field_loss = (torch.abs(y-yhat)**2).mean()
        loss = self.hparams.loss_mean_weight * mean_loss + self.hparams.loss_field_weight * field_loss
        self.manual_backward(loss)

        if (batch_idx + 1) % self.hparams.accum_grad == 0:
            if self.hparams.grad_clip:
                self.clip_gradients(
                    opt,
                    gradient_clip_val=self.hparams.grad_clip,
                    gradient_clip_algorithm="norm",
                )
            opt.step()
            opt.zero_grad()

        self.log("loss", loss, on_step=True, on_epoch=True, prog_bar=True,
                 logger=True, batch_size=self.hparams.batch_size)
        self.log("loss_mean", mean_loss, on_step=True, on_epoch=True, logger=True, batch_size=self.hparams.batch_size)
        self.log("loss_field", field_loss, on_step=True, on_epoch=True, logger=True, batch_size=self.hparams.batch_size)
        
    
    def interp(self, data):
        edge_center_x = (data[:,:,:, :-1] + data[:,:,:, 1:]) / 2.0
        return edge_center_x
    
    def tonp(self,x):
        return x[0,0,:,:].cpu().detach().numpy()

            
    def process_data_point(self, aperture, top, vel_x, idx_folder, save_dir,
                        features, mask, delta_p, dx, l_real, sf):

        dx = dx.to(self.hparams.device_training)
        l_real = l_real.to(self.hparams.device_training)
        delta_p = delta_p.to(self.hparams.device_training)

        conversion = delta_p * 1000 / 9810

        outputs = self._compute_velocity(features, mask, sf, dx, conversion)

        v = outputs["v"]

        c = self.hparams.rho * self.hparams.g / (12.0 * self.hparams.mu)

        aperture_phys = aperture * self.hparams.max_aperture

        T_cl = c * aperture_phys**3
        T_int_cl = self.interp(T_cl)
        aperture_int_cl = self.interp(aperture_phys).clamp_min(1e-12)

        p_cl = self.getfluxes(T_cl.to("cpu"))
        p_cl = p_cl.reshape(aperture.shape[2:][::-1]).T[None, None, :].to(
            self.hparams.device_training
        )

        dpdx_cl = torch.diff(p_cl, dim=-1) / dx

        q_cl = -T_int_cl * dpdx_cl * conversion
        v_cl = q_cl / aperture_int_cl

        # Physical parameters for calculations
        mu_real = 1e-06
        delta_p_real = delta_p
    
        # Calculate permeabilities and errors
        permeability = vel_x.mean() * mu_real / delta_p_real * l_real
        permeability_predicted = self.tonp(v).mean() * mu_real / delta_p_real * l_real
        permeability_predicted_cl = self.tonp(v_cl).mean() * mu_real / delta_p_real * l_real
    
        error_permeability_predicted = abs(permeability - permeability_predicted) / permeability * 100
        error_permeability_predicted_cl = abs(permeability - permeability_predicted_cl) / permeability * 100
    
        effective_aperture = (permeability * 12)**0.5
        effective_aperture_predicted = (permeability_predicted * 12)**0.5
        effective_aperture_predicted_cl = (permeability_predicted_cl * 12)**0.5
    
        error_aperture_predicted = abs(effective_aperture - effective_aperture_predicted) / effective_aperture * 100
        error_aperture_predicted_cl = abs(effective_aperture - effective_aperture_predicted_cl) / effective_aperture * 100
    
        pinch_point = int(torch.any(aperture == 0))
    
        with open(os.path.join(save_dir, f'perm_{idx_folder}.txt'), 'w', encoding='utf-8') as file:
            file.write(f'Permeability and aperture  |  {idx_folder}\n')
            file.write(f"Pinch point: {'yes' if pinch_point else 'no'}\n\n")
            file.write(f"{'Quantity':<28} {'LBM reference':>15} {'DDCL':>15} {'LCL':>15}\n")
            file.write(
                f"{'Permeability (m²)':<28} "
                f"{permeability.item():>15.8e} "
                f"{permeability_predicted.item():>15.8e} "
                f"{permeability_predicted_cl.item():>15.8e}\n"
            )
            file.write(
                f"{'Effective aperture (m)':<28} "
                f"{effective_aperture.item():>15.8e} "
                f"{effective_aperture_predicted.item():>15.8e} "
                f"{effective_aperture_predicted_cl.item():>15.8e}\n"
            )
            file.write(
                f"{'Permeability error (%)':<28} {'—':>15} "
                f"{error_permeability_predicted.item():>15.8g} "
                f"{error_permeability_predicted_cl.item():>15.8g}\n"
            )
            file.write(
                f"{'Aperture error (%)':<28} {'—':>15} "
                f"{error_aperture_predicted.item():>15.8g} "
                f"{error_aperture_predicted_cl.item():>15.8g}\n"
            )

    def test_DRP(self, data_source, save_dir):
        """
        Unified test function that processes data either from a dataloader
        or directly from files in a directory.
        """

        # Check if data_source is a DataLoader
        if isinstance(data_source, torch.utils.data.DataLoader):
            for batch_idx, batch in enumerate(data_source):
                if len(batch) == 10:
                    features, vel_x, mask, idx_folder, folder_id, frac_id, delta_p, l_real, sf, _source = batch
                else:
                    features, vel_x, mask, idx_folder, folder_id, frac_id, delta_p, l_real, sf = batch
                # Move data to device
                aperture = features[-1][:, :1, :, :]
                top = features[-1][:, 1:, :, :]
                aperture = aperture.to(self.hparams.device_training).float()
                top = top.to(self.hparams.device_training).float()
                vel_x = vel_x.to(self.hparams.device_training).float()
                features = [tensor.to(self.hparams.device_training) for tensor in features]
                mask = [tensor.to(self.hparams.device_training) for tensor in mask]

                # Setup code and model components
                dx = l_real/aperture.shape[3]
                setup_code = singlephase_setup(tuple(aperture.shape[2:])[::-1], dx.item(),50e-6)
                self.getfluxes = julia2pytorch("getfluxes", setup_code)

                sample_name = f"{folder_id.item()}_frac_{frac_id.item()}"
                
                # Process data point
                self.process_data_point(aperture, top, vel_x, sample_name, save_dir, features, mask, delta_p, dx, l_real, sf)

