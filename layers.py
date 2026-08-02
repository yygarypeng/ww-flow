import torch
import torch.nn as nn

class WtoNeutrinoBlock(nn.Module):
    """Exact W-coordinate bijection conditioned on the ten reco coordinates."""

    def __init__(
        self,
        ww_mean,
        ww_scale,
        reco_mean,
        reco_scale,
        physics_mean,
        physics_scale,
    ):
        super().__init__()
        self._register_scaler("ww", ww_mean, ww_scale, 8)
        self._register_scaler("reco", reco_mean, reco_scale, 10)
        self._register_scaler("physics", physics_mean, physics_scale, 8)

    def _register_scaler(self, name, mean, scale, width):
        mean = torch.as_tensor(mean, dtype=torch.float32).flatten()[:width]
        scale = torch.as_tensor(scale, dtype=torch.float32).flatten()[:width]
        if mean.numel() != width or scale.numel() != width:
            raise ValueError(f"{name} scaler must contain at least {width} coordinates")
        if not torch.isfinite(mean).all() or not torch.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError(f"{name} scaler statistics must be finite with positive scales")
        self.register_buffer(f"{name}_mean", mean)
        self.register_buffer(f"{name}_scale", scale)

    @staticmethod
    def raw_physics_coordinates(ww, reco):
        """Map raw [W momenta, W masses] and raw reco y to eight physics coordinates."""
        if ww.shape[-1] != 8 or reco.shape[-1] < 10:
            raise ValueError("Expected ww width 8 and reco width at least 10")
        masses = ww[..., 6:8]
        if not torch.isfinite(ww).all() or not torch.isfinite(reco[..., :10]).all():
            raise ValueError("W and reco coordinates must be finite")
        if (masses <= 0).any():
            raise ValueError("W masses must be strictly positive and finite")

        nu0 = ww[..., :3] - reco[..., :3]
        nu1 = ww[..., 3:6] - reco[..., 4:7]
        delta_nu_t = nu0[..., :2] - nu1[..., :2]
        dmet = reco[..., 8:10] - nu0[..., :2] - nu1[..., :2]
        momenta = torch.stack((ww[..., :3], ww[..., 3:6]), dim=-2)
        momentum_norm = torch.linalg.vector_norm(momenta, dim=-1)
        energy = torch.sqrt(momentum_norm.square() + masses.square())
        slack = 2.0 * torch.log(masses) - torch.log(energy + momentum_norm)
        return torch.cat((delta_nu_t, nu0[..., 2:3], nu1[..., 2:3], dmet, slack), dim=-1)

    @staticmethod
    def raw_neutrino_four_vectors(physics, reco):
        """Reconstruct massless [nu0 px,py,pz,E, nu1 px,py,pz,E]."""
        delta_nu_t = physics[..., :2]
        total_nu_t = reco[..., 8:10] - physics[..., 4:6]
        nu0_p = torch.cat((0.5 * (total_nu_t + delta_nu_t), physics[..., 2:3]), dim=-1)
        nu1_p = torch.cat((0.5 * (total_nu_t - delta_nu_t), physics[..., 3:4]), dim=-1)
        nu0_e = torch.linalg.vector_norm(nu0_p, dim=-1, keepdim=True)
        nu1_e = torch.linalg.vector_norm(nu1_p, dim=-1, keepdim=True)
        return torch.cat((nu0_p, nu0_e, nu1_p, nu1_e), dim=-1)

    @classmethod
    def raw_ww_coordinates(cls, physics, reco):
        if physics.shape[-1] != 8 or reco.shape[-1] < 10:
            raise ValueError("Expected physics width 8 and reco width at least 10")
        if not torch.isfinite(physics).all() or not torch.isfinite(reco[..., :10]).all():
            raise ValueError("Physics and reco coordinates must be finite")

        neutrinos = cls.raw_neutrino_four_vectors(physics, reco)
        w0_p = reco[..., :3] + neutrinos[..., :3]
        w1_p = reco[..., 4:7] + neutrinos[..., 4:7]
        momenta = torch.stack((w0_p, w1_p), dim=-2)
        momentum_norm = torch.linalg.vector_norm(momenta, dim=-1)
        gap = torch.exp(physics[..., 6:8])
        masses = torch.sqrt(gap * (2.0 * momentum_norm + gap))
        ww = torch.cat((w0_p, w1_p, masses), dim=-1)
        if not torch.isfinite(ww).all() or (masses <= 0).any():
            raise ValueError("Reconstructed W masses must be strictly positive and finite")
        return ww

    def _forward_logdet(self, ww):
        momenta = torch.stack((ww[..., :3], ww[..., 3:6]), dim=-2)
        momentum_norm = torch.linalg.vector_norm(momenta, dim=-1)
        masses = ww[..., 6:8]
        energy = torch.sqrt(momentum_norm.square() + masses.square())
        mass_to_slack = (energy + momentum_norm) / (masses * energy)
        physical_logdet = ww.new_tensor(4.0).log() + torch.log(mass_to_slack).sum(dim=-1)
        normalization_logdet = torch.log(self.ww_scale).sum() - torch.log(self.physics_scale).sum()
        return physical_logdet + normalization_logdet

    def forward(self, input, output, reverse=False):
        if not reverse:
            ww = input * self.ww_scale + self.ww_mean
            reco = output * self.reco_scale + self.reco_mean
            physics = self.raw_physics_coordinates(ww, reco)
            return (physics - self.physics_mean) / self.physics_scale, self._forward_logdet(ww)

        reco = input * self.reco_scale + self.reco_mean
        physics = output * self.physics_scale + self.physics_mean
        ww = self.raw_ww_coordinates(physics, reco)
        return (ww - self.ww_mean) / self.ww_scale, -self._forward_logdet(ww)

class SelfAttentionBlock(nn.Module):
    def __init__(self, d_model, nhead, dropout=0.3):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.mha = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        
        self.ffn = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, x, key_padding_mask=None):
        res = x
        x = self.norm(x)
        x, _ = self.mha(x, x, x, key_padding_mask=key_padding_mask)
        x = res + x
        
        x = x + self.ffn(x)
        return x
    
class CrossAttentionBlock(nn.Module):
    def __init__(self, d_model, nhead, dropout=0.3):
        super().__init__()
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)

        self.mha = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        
        self.ffn = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, queries, context, key_padding_mask=None):
        res = queries
        q = self.norm_q(queries)
        kv = self.norm_kv(context)
        
        attn_out, _ = self.mha(query=q, key=kv, value=kv, key_padding_mask=key_padding_mask)
        x = res + attn_out
        
        x = x + self.ffn(x)
        return x

class CondNet(nn.Module):
    def __init__(self, in_channels, out_channels, c_dim, d_model=128, nhead=8, dropout=0.2):
        super().__init__()
        if in_channels <= c_dim:
            raise ValueError(f"in_channels ({in_channels}) must be > c_dim ({c_dim})")
        if out_channels % 2 != 0:
            raise ValueError(f"out_channels must be even, got {out_channels}")

        self.c_dim = c_dim
        # 1. Embedders
        self.inn_embed = nn.Linear(in_channels - c_dim, d_model)
        self.jet0_embed = nn.Linear(4, d_model)
        self.jet1_embed = nn.Linear(4, d_model)
        self.ang_embed = nn.Linear(5, d_model)
        
        # 2. Lightweight MHA: inn token queries condition tokens.
        self.input_refiner_lst = nn.ModuleList([SelfAttentionBlock(d_model, nhead, dropout=dropout) for _ in range(2)])
        self.context_refiner_lst = nn.ModuleList([CrossAttentionBlock(d_model, nhead, dropout=dropout) for _ in range(2)])
        
        # 3. Output Head
        self.output_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, out_channels)
        )
        nn.init.zeros_(self.output_head[-1].weight)
        nn.init.zeros_(self.output_head[-1].bias)

    def forward(self, x):
        # Expected x: [inn_half, jet0(4), jet1(4), angles(5)].
        x_inn = x[:, :-self.c_dim]
        x_cond = x[:, -self.c_dim:]
        batch_size = x.shape[0]

        # --- Step 1: Embedding MLP ---
        j0 = self.jet0_embed(x_cond[:, 0:4])
        j1 = self.jet1_embed(x_cond[:, 4:8])
        ang = self.ang_embed(x_cond[:, 8:])

        inn_tok = self.inn_embed(x_inn)
        
        # Context tokens are from condition only.
        context = torch.stack([j0, j1, ang], dim=1)
        inn_query = inn_tok.unsqueeze(1)  # [B, 1, d_model]
        key_mask = torch.zeros((batch_size, context.shape[1]), dtype=torch.bool, device=x_cond.device)
        # Mask jet tokens that are exactly zero 4-vectors.
        key_mask[:, 0] = (torch.abs(x_cond[:, 0:4]).sum(dim=1) == 0)  # Jet 0 token
        key_mask[:, 1] = (torch.abs(x_cond[:, 4:8]).sum(dim=1) == 0)  # Jet 1 token

        # --- Step 2: SA and CA ---
        for input_refiner, context_refiner in zip(self.input_refiner_lst, self.context_refiner_lst):
            context = input_refiner(context, key_padding_mask=key_mask)
            # Keep padded jet slots from leaking signal through residual paths.
            context = context.masked_fill(key_mask.unsqueeze(-1), 0.0)
            inn_query = context_refiner(inn_query, context, key_padding_mask=key_mask)
            
        # --- Step 3: Output Head ---
        # only take out refined inn token
        outputs = self.output_head(inn_query[:, 0, :])
        
        return outputs
