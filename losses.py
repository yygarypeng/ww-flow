import torch
import torch.nn.functional as F

tor = 1e-16

# MMD Loss
# https://www.kaggle.com/code/onurtunali/maximum-mean-discrepancy

def mmd_loss(x, y):
    if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1]:
        raise ValueError("MMD samples must be rank-2 tensors with matching feature widths")
    if not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise ValueError("MMD samples must be finite")

    with torch.no_grad():
        within = torch.cat((torch.pdist(x), torch.pdist(y)))
        positive = within[within > tor]
        bandwidth = positive.median() if positive.numel() else x.new_tensor(1.0)
        bandwidths = bandwidth * x.new_tensor([0.05, 0.5, 1.0, 5.0, 50.0])

    dxx = torch.cdist(x, x).square()
    dyy = torch.cdist(y, y).square()
    dxy = torch.cdist(x, y).square()
    xx_kernel = torch.zeros_like(dxx)
    yy_kernel = torch.zeros_like(dyy)
    xy_kernel = torch.zeros_like(dxy)
    for scale in bandwidths:
        scale_squared = scale.square()
        xx_kernel += scale_squared / (scale_squared + dxx + tor)
        yy_kernel += scale_squared / (scale_squared + dyy + tor)
        xy_kernel += scale_squared / (scale_squared + dxy + tor)

    result = xx_kernel.mean() + yy_kernel.mean() - 2.0 * xy_kernel.mean()
    if not torch.isfinite(result):
        raise ValueError("MMD loss is not finite")
    return result

def higgs_loss(x_recon, mean, scale):

    scale = torch.as_tensor(scale, device=x_recon.device, dtype=x_recon.dtype)[:8]
    mean = torch.as_tensor(mean, device=x_recon.device, dtype=x_recon.dtype)[:8]
    x_original = x_recon * scale + mean
    px0_r, py0_r, pz0_r, px1_r, py1_r, pz1_r, m0_r, m1_r = x_original[:, :8].unbind(1)

    def higgs_mass(px0, py0, pz0, px1, py1, pz1, m0, m1):
        # Compute energies robustly. Use clamp instead of abs to avoid hiding
        # non-physical issues while still preventing negative values from
        # numerical round-off.
        # Also clamp the argument to avoid overflow -> inf and inf-inf -> NaN later.
        max_arg = torch.tensor(1e12, device=px0.device, dtype=px0.dtype)
        e0_arg = torch.clamp(m0**2 + px0**2 + py0**2 + pz0**2, min=tor, max=max_arg)
        e1_arg = torch.clamp(m1**2 + px1**2 + py1**2 + pz1**2, min=tor, max=max_arg)
        e0 = torch.sqrt(e0_arg)
        e1 = torch.sqrt(e1_arg)
        e_h = e0 + e1
        px_h, py_h, pz_h = px0 + px1, py0 + py1, pz0 + pz1
        p_h2 = px_h**2 + py_h**2 + pz_h**2
        # Avoid negative m^2 from round-off; avoid inf-inf from overflow.
        m2 = torch.clamp(e_h**2 - p_h2, min=0.0, max=max_arg)
        return torch.sqrt(m2 + tor)

    m_h_r = higgs_mass(px0_r, py0_r, pz0_r, px1_r, py1_r, pz1_r, m0_r, m1_r)
    m_h_t = torch.full_like(m_h_r, 125.0)
    loss = F.huber_loss(m_h_r, m_h_t)
    if not torch.isfinite(loss):
        raise ValueError("Higgs loss is not finite; check reconstructed W coordinates")
    return loss
