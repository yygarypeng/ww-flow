import math
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import pytorch_lightning as pl

import FrEIA.framework as Ff
import FrEIA.modules as Fm

from losses import mmd_loss, higgs_loss
from layers import WtoNeutrinoBlock, CondNet

class INN(nn.Module):
    def __init__(
        self, 
        x_dim, inputs_dim, y_dim, z_dim, c_dim,
        num_blocks, internal_dim,
        ww_mean, ww_scale, lvlv_mean, lvlv_scale, physics_mean, physics_scale,
    ):
        super().__init__()

        self.x_dim = x_dim
        self.inputs_dim = inputs_dim
        self.y_dim = y_dim
        self.z_dim = z_dim
        self.c_dim = c_dim
        self.internal_dim = internal_dim
        self.output_dim = y_dim + z_dim
        self.input_pad = internal_dim - x_dim

        assert self.output_dim == internal_dim, f"output_dim {self.output_dim} != internal_dim {internal_dim}"
        assert self.internal_dim == self.y_dim + self.z_dim, f"internal_dim {self.internal_dim} != y_dim {self.y_dim} + z_dim {self.z_dim}"
        assert self.internal_dim == self.x_dim + self.input_pad, f"internal_dim {self.internal_dim} != x_dim {self.x_dim} + input_pad {self.input_pad}"
        assert self.output_dim % 2 == 0, f"output_dim={self.output_dim} must be even"
        assert internal_dim >= x_dim, f"internal_dim {internal_dim} must be >= x_dim {x_dim}"
        assert self.input_pad >= 0, f"input_pad {self.input_pad} must be >= 0"

        self.phys = WtoNeutrinoBlock(
            ww_mean=ww_mean,
            ww_scale=ww_scale,
            reco_mean=lvlv_mean,
            reco_scale=lvlv_scale,
            physics_mean=physics_mean,
            physics_scale=physics_scale,
        )

        nodes = [Ff.InputNode(internal_dim, name='Input')]
        
        cond_node = Ff.ConditionNode(c_dim, name='Condition')
        
        def subnet_constructor(in_channels, out_channels, c_dim=self.c_dim, d_model=256, nhead=16, dropout=0.0):
            return CondNet(in_channels=in_channels, out_channels=out_channels, c_dim=c_dim, d_model=d_model, nhead=nhead, dropout=dropout)
        
        for i in range(num_blocks):
            nodes.append(Ff.Node(
                nodes[-1],
                Fm.AllInOneBlock,
                {
                    'subnet_constructor': subnet_constructor,
                    'affine_clamping': 3.0,
                    "global_affine_init": 1.0,
                    'global_affine_type': 'SOFTPLUS',
                    'permute_soft': True
                },
                conditions=cond_node,
                name=f'CondAllInOne {i}'
            ))
            
        nodes.append(Ff.OutputNode(nodes[-1], name='Output'))

        self.flow = Ff.GraphINN(nodes + [cond_node])

    def forward(self, input, cond, target=None, reverse=False):
        batch_size = input.shape[0]
        device = input.device
        if not reverse:
            assert target is not None
            assert cond is not None
            
            phy_out, _ = self.phys(
                input[:, :self.x_dim],
                target[:, :self.y_dim],
                reverse=False
            )
            if input.shape[1] == self.x_dim:
                padding = torch.zeros(batch_size, self.input_pad, device=device, dtype=input.dtype)
            elif input.shape[1] == self.internal_dim:
                padding = input[:, self.x_dim:]
            else:
                raise ValueError(f"Forward input width must be {self.x_dim} or {self.internal_dim}")
            x = torch.cat([phy_out, padding], dim=1)
            output, _ = self.flow(x, c=cond, rev=False)
            y = output[:, :self.y_dim]
            z = output[:, self.y_dim:]
            return (y, z)

        else:
            assert cond is not None
        
            output, _ = self.flow(input, c=cond, rev=True)

            recon, _ = self.phys(
                input[:, :self.y_dim],
                output[:, :self.x_dim],
                reverse=True
            )
            pad = output[:, self.x_dim:]

            x_out = torch.cat([recon, pad], dim=1)
            return x_out


class INNLightningModule(pl.LightningModule):
    def __init__(
        self, 
        x_dim=8, inputs_dim=10, 
        y_dim=10, z_dim=6, c_dim=13,
        num_blocks=6, internal_dim=16,
        ww_scaler=None, lvlv_scaler=None, physics_scaler=None,
        ww_mean=None, ww_scale=None, lvlv_mean=None, lvlv_scale=None,
        physics_mean=None, physics_scale=None,
        lr=1e-3, loss_weights=None, padding_noise_scale=0.05,
    ):
        super().__init__()
        if not math.isfinite(padding_noise_scale) or padding_noise_scale <= 0.0:
            raise ValueError("padding_noise_scale must be positive and finite")

        def scaler_statistics(name, scaler, mean, scale):
            if mean is None:
                if scaler is None:
                    raise ValueError(f"{name} scaler statistics are required")
                mean = scaler.mean_
            if scale is None:
                if scaler is None:
                    raise ValueError(f"{name} scaler statistics are required")
                scale = scaler.scale_
            return torch.as_tensor(mean).flatten().tolist(), torch.as_tensor(scale).flatten().tolist()

        ww_mean, ww_scale = scaler_statistics("ww", ww_scaler, ww_mean, ww_scale)
        lvlv_mean, lvlv_scale = scaler_statistics("lvlv", lvlv_scaler, lvlv_mean, lvlv_scale)
        physics_mean, physics_scale = scaler_statistics(
            "physics", physics_scaler, physics_mean, physics_scale
        )
        self.save_hyperparameters({
            "x_dim": x_dim,
            "inputs_dim": inputs_dim,
            "y_dim": y_dim,
            "z_dim": z_dim,
            "c_dim": c_dim,
            "num_blocks": num_blocks,
            "internal_dim": internal_dim,
            "ww_mean": ww_mean,
            "ww_scale": ww_scale,
            "lvlv_mean": lvlv_mean,
            "lvlv_scale": lvlv_scale,
            "physics_mean": physics_mean,
            "physics_scale": physics_scale,
            "lr": lr,
            "loss_weights": loss_weights,
            "padding_noise_scale": padding_noise_scale,
        })

        self.inn = INN(
            x_dim, inputs_dim,
            y_dim, z_dim, c_dim,
            num_blocks, internal_dim,
            ww_mean, ww_scale, lvlv_mean, lvlv_scale, physics_mean, physics_scale,
        )

        default_loss_weights = {
            "L_x": 1.0,
            "L_y": 1.0,
            "L_z": 1.0,
            "L_pad": 1.0,
            "L_pad_noise": 1.0,
            "L_higgs": 0.0,
        }
        self.loss_weights = {**default_loss_weights, **(loss_weights or {})}

    def forward(self, x, cond, target=None, reverse=False):
        return self.inn(x, cond, target=target, reverse=reverse)


    @staticmethod
    def latent_mmd(y_pred, z_pred, y_true, z_sample):
        predicted_joint = torch.cat((y_pred.detach(), z_pred), dim=1)
        independent_joint = torch.cat((y_true, z_sample), dim=1)
        return mmd_loss(predicted_joint, independent_joint)

    @staticmethod
    def input_mmd(x_generated, x_true):
        if x_generated.shape[1] != 8 or x_true.shape[1] != 8:
            raise ValueError("L_x requires all eight W coordinates")
        return mmd_loss(x_generated, x_true)

    def noisy_padding_loss(self, y_pred, z_sample, cond):
        target_yz = torch.cat((y_pred.detach(), z_sample.detach()), dim=1)
        reversed_state = self(target_yz, cond, reverse=True)
        padding = reversed_state[:, self.hparams.x_dim:]
        current_rms = padding.detach().square().mean().sqrt()
        noise_floor = current_rms.new_tensor(self.hparams.padding_noise_scale)
        noise_scale = torch.maximum(current_rms, noise_floor)
        noisy_padding = torch.randn_like(padding) * noise_scale
        noisy_state = torch.cat((reversed_state[:, :self.hparams.x_dim], noisy_padding), dim=1)
        noisy_y, noisy_z = self(
            noisy_state,
            cond,
            target=y_pred.detach(),
            reverse=False,
        )
        return F.huber_loss(torch.cat((noisy_y, noisy_z), dim=1), target_yz)

    def _shared_step(self, batch):
        x, reco = batch
        y_true = reco[:, :self.hparams.y_dim]
        cond = reco[:, self.hparams.y_dim:]
        y_pred, z_pred = self(x, cond, target=y_true, reverse=False)
        z_sample = torch.randn_like(z_pred)
        generated = self(torch.cat((y_true, z_sample), dim=1), cond, reverse=True)

        losses = {
            "L_x": self.input_mmd(generated[:, :self.hparams.x_dim], x),
            "L_y": F.huber_loss(y_pred, y_true),
            "L_z": self.latent_mmd(y_pred, z_pred, y_true, z_sample),
            "L_pad": generated[:, self.hparams.x_dim:].square().mean(),
            "L_pad_noise": self.noisy_padding_loss(y_pred, z_sample, cond),
        }
        if self.loss_weights["L_higgs"] != 0.0:
            losses["L_higgs"] = higgs_loss(
                generated[:, :self.hparams.x_dim],
                self.inn.phys.ww_mean,
                self.inn.phys.ww_scale,
            )
        return losses

    def _weighted_loss(self, losses):
        return sum(self.loss_weights[name] * value for name, value in losses.items())

    def training_step(self, batch, batch_idx):
        losses = self._shared_step(batch)
        loss = self._weighted_loss(losses)
        metrics = {name: value.detach() for name, value in losses.items()}
        metrics["train_loss"] = loss.detach()
        self.log_dict(metrics, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        losses = self._shared_step(batch)
        val_loss = self._weighted_loss(losses)
        metrics = {f"val_{name}": value.detach() for name, value in losses.items()}
        metrics["val_loss"] = val_loss.detach()
        self.log_dict(metrics, on_step=False, on_epoch=True, prog_bar=True)
        return val_loss

    def configure_optimizers(self):
        optimizer = optim.AdamW(self.parameters(), lr=self.hparams.lr, weight_decay=1e-5)
        return optimizer
