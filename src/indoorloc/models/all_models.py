"""models/all_models.py — All 6 localisation models (bugs fixed)."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import math, os, sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import *


# ── Adaptive task loss ───────────────────────────────────────────────
class AdaptiveTaskLoss(nn.Module):
    def __init__(self, n_tasks):
        super().__init__()
        self.log_vars = nn.Parameter(torch.zeros(n_tasks))
    def forward(self, losses):
        return sum(torch.exp(-self.log_vars[i])*l + self.log_vars[i]
                   for i,l in enumerate(losses))


# ── 1. MLP Baseline ─────────────────────────────────────────────────
class MLPBaseline(nn.Module):
    def __init__(self, n_aps, n_out, hidden=MLP_HIDDEN, dropout=0.3):
        super().__init__()
        layers, d = [], n_aps
        for h in hidden:
            layers += [nn.Linear(d,h), nn.BatchNorm1d(h), nn.GELU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, n_out))
        self.net = nn.Sequential(*layers)
        self.task_loss = AdaptiveTaskLoss(n_out)
    def forward(self, rssi, **kw): return self.net(rssi)


# ── 4. TDA-MLP ───────────────────────────────────────────────────────
class TDAMLP(nn.Module):
    def __init__(self, n_tda, n_out, hidden=TDA_MLP_HIDDEN, dropout=0.3):
        super().__init__()
        layers, d = [], n_tda
        for h in hidden:
            layers += [nn.Linear(d,h), nn.BatchNorm1d(h), nn.GELU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, n_out))
        self.net = nn.Sequential(*layers)
        self.task_loss = AdaptiveTaskLoss(n_out)
    def forward(self, tda_scalars, **kw): return self.net(tda_scalars)


# ── GAT branch ───────────────────────────────────────────────────────
class EdgeGATLayer(nn.Module):
    def __init__(self, in_dim, out_dim, n_heads=GAT_HEADS, edge_dim=3):
        super().__init__()
        self.n_heads  = n_heads
        self.head_dim = out_dim // n_heads
        self.W_q = nn.Linear(in_dim, out_dim, bias=False)
        self.W_k = nn.Linear(in_dim, out_dim, bias=False)
        self.W_v = nn.Linear(in_dim, out_dim, bias=False)
        self.W_e = nn.Linear(edge_dim, n_heads, bias=False)
        self.W_o = nn.Linear(out_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)
        # FIX: residual projection when in_dim != out_dim
        self.residual = nn.Linear(in_dim, out_dim, bias=False) \
                        if in_dim != out_dim else nn.Identity()

    def forward(self, x, edge_index, edge_attr, mask=None):
        B, N, _ = x.shape
        nh, hd  = self.n_heads, self.head_dim
        Q = self.W_q(x); K = self.W_k(x); V = self.W_v(x)
        src, dst = edge_index[0], edge_index[1]
        e_bias   = self.W_e(edge_attr)
        Q_s = Q[:,src,:].view(B,len(src),nh,hd)
        K_d = K[:,dst,:].view(B,len(src),nh,hd)
        scores = (Q_s*K_d).sum(-1)/math.sqrt(hd) + e_bias.unsqueeze(0)
        A = torch.full((B,N,N,nh), float('-inf'), device=x.device)
        A[:,dst,src,:] = scores
        A = torch.nan_to_num(F.softmax(A, dim=2), nan=0.0)
        V_h = V.view(B,N,nh,hd)
        out = torch.einsum('bijn,bjnh->binh',A,V_h).contiguous().reshape(B,N,nh*hd)
        return self.norm(self.residual(x) + F.gelu(self.W_o(out)))


class GATBranch(nn.Module):
    def __init__(self, n_aps, out_dim=GAT_OUT_DIM):
        super().__init__()
        self.embed  = nn.Linear(1, 64)
        self.layers = nn.ModuleList([
            EdgeGATLayer(64, 128),
            EdgeGATLayer(128, 128),
            EdgeGATLayer(128, out_dim),
        ])
        self.pool = nn.Linear(out_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, rssi, edge_index, edge_attr, mask=None):
        x = self.embed(rssi.unsqueeze(-1))
        for l in self.layers: x = l(x, edge_index, edge_attr, mask)
        if mask is not None:
            m = mask.float().unsqueeze(-1)
            x = (x*m).sum(1)/(m.sum(1)+1e-6)
        else:
            x = x.mean(1)
        return self.norm(self.pool(x))


# ── Transformer branch ───────────────────────────────────────────────
class TransformerBranch(nn.Module):
    def __init__(self, n_aps, out_dim=TF_OUT_DIM):
        super().__init__()
        self.token_embed = nn.Linear(3, TF_DIM)
        enc = nn.TransformerEncoderLayer(
            d_model=TF_DIM, nhead=TF_HEADS, dim_feedforward=TF_FF_DIM,
            dropout=TF_DROPOUT, activation='gelu', batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, num_layers=TF_LAYERS)
        self.pool    = nn.Linear(TF_DIM, out_dim)
        self.norm    = nn.LayerNorm(out_dim)

    def forward(self, rssi, ap_pos_norm, mask_pad=None):
        B, N = rssi.shape
        pos    = ap_pos_norm.unsqueeze(0).expand(B,-1,-1)
        tokens = self.token_embed(torch.cat([rssi.unsqueeze(-1), pos], dim=-1))
        out    = self.encoder(tokens, src_key_padding_mask=mask_pad)
        if mask_pad is not None:
            active = (~mask_pad).float().unsqueeze(-1)
            out = (out*active).sum(1)/(active.sum(1)+1e-6)
        else:
            out = out.mean(1)
        return self.norm(self.pool(out))


# ── CNN branch ───────────────────────────────────────────────────────
class CNNBranch(nn.Module):
    def __init__(self, in_ch=6, out_dim=CNN_OUT_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch,32,(5,3),padding=(2,1)), nn.BatchNorm2d(32), nn.GELU(),
            nn.Conv2d(32,64,(3,5),padding=(1,2)),    nn.BatchNorm2d(64), nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64,128,(5,3),padding=(2,1)),   nn.BatchNorm2d(128), nn.GELU(),
            nn.Conv2d(128,128,(3,5),padding=(1,2)),  nn.BatchNorm2d(128), nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128,256,3,padding=1),          nn.BatchNorm2d(256), nn.GELU(),
            nn.AdaptiveAvgPool2d((4,4)),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(256*16,out_dim),
                                   nn.LayerNorm(out_dim), nn.GELU())
    def forward(self, x): return self.head(self.net(x))


# ── Cross-attention ──────────────────────────────────────────────────
class CrossAttn(nn.Module):
    def __init__(self, da, db, n_heads=4):
        super().__init__()
        d = min(da,db)
        self.pa=nn.Linear(da,d); self.pb=nn.Linear(db,d)
        self.a2b=nn.MultiheadAttention(d,n_heads,batch_first=True)
        self.b2a=nn.MultiheadAttention(d,n_heads,batch_first=True)
        self.ga=nn.Parameter(torch.zeros(1)); self.gb=nn.Parameter(torch.zeros(1))
        self.na=nn.LayerNorm(da); self.nb=nn.LayerNorm(db)
        self.oa=nn.Linear(d,da); self.ob=nn.Linear(d,db)

    def forward(self, fa, fb):
        a=self.pa(fa).unsqueeze(1); b=self.pb(fb).unsqueeze(1)
        a2b,_=self.a2b(a,b,b); b2a,_=self.b2a(b,a,a)
        return (self.na(fa+torch.sigmoid(self.ga)*self.oa(a2b.squeeze(1))),
                self.nb(fb+torch.sigmoid(self.gb)*self.ob(b2a.squeeze(1))))


# ── PINN ─────────────────────────────────────────────────────────────
class PINNCorrection(nn.Module):
    def __init__(self, n_aps, n_out, hidden=64):
        super().__init__()
        self.n_raw = nn.Parameter(torch.zeros(n_aps))
        self.ref   = nn.Parameter(torch.full((n_aps,),-40.))
        self.mlp   = nn.Sequential(nn.Linear(n_aps,hidden),nn.GELU(),nn.Linear(hidden,n_out))
    def forward(self, rssi, pos_inter):
        n_i  = torch.sigmoid(self.n_raw)*4.5+1.5
        theo = self.ref - 10*n_i*torch.log10(torch.clamp(1.-rssi+1e-6,min=1e-6))
        return self.mlp(rssi - torch.tanh(theo/100.))

    def get_path_loss_exponents(self):
        """Return learned path-loss exponents n_i per AP (for appendix plots)."""
        return (torch.sigmoid(self.n_raw)*4.5+1.5).detach().cpu().numpy()


# ── 5. TripleStream-2B ───────────────────────────────────────────────
class TripleStream2B(nn.Module):
    def __init__(self, n_aps, n_out):
        super().__init__()
        self.gat   = GATBranch(n_aps)
        self.tf    = TransformerBranch(n_aps)
        self.cross = CrossAttn(GAT_OUT_DIM, TF_OUT_DIM)
        self.fusion = nn.Sequential(
            nn.Linear(GAT_OUT_DIM+TF_OUT_DIM, FUSION_HIDDEN), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(FUSION_HIDDEN, n_out))
        self.pinn      = PINNCorrection(n_aps, n_out)
        self.task_loss = AdaptiveTaskLoss(n_out)
        self._sd       = STOCHASTIC_DEPTH_PROB

    def forward(self, rssi, edge_index, edge_attr, ap_pos, mask=None, **kw):
        ug = not self.training or torch.rand(1).item() > self._sd
        ut = not self.training or torch.rand(1).item() > self._sd
        fg = self.gat(rssi,edge_index,edge_attr,mask) if ug \
             else torch.zeros(rssi.size(0),GAT_OUT_DIM,device=rssi.device)
        ft = self.tf(rssi,ap_pos,mask_pad=(~(rssi>1e-6)) if mask is not None else None) if ut \
             else torch.zeros(rssi.size(0),TF_OUT_DIM,device=rssi.device)
        fg,ft = self.cross(fg,ft)
        pi = self.fusion(torch.cat([fg,ft],-1))
        return pi + self.pinn(rssi, pi)


# ── 6. TripleStream-3B ───────────────────────────────────────────────
class TripleStream3B(nn.Module):
    def __init__(self, n_aps, n_out, img_channels=6):
        super().__init__()
        self.gat  = GATBranch(n_aps)
        self.tf   = TransformerBranch(n_aps)
        self.cnn  = CNNBranch(img_channels)
        self.c_gt = CrossAttn(GAT_OUT_DIM, TF_OUT_DIM)
        self.c_cg = CrossAttn(CNN_OUT_DIM, GAT_OUT_DIM)
        self.c_ct = CrossAttn(CNN_OUT_DIM, TF_OUT_DIM)
        self.fusion = nn.Sequential(
            nn.Linear(GAT_OUT_DIM+TF_OUT_DIM+CNN_OUT_DIM, FUSION_HIDDEN),
            nn.GELU(), nn.Dropout(0.3), nn.Linear(FUSION_HIDDEN, n_out))
        self.pinn      = PINNCorrection(n_aps, n_out)
        self.task_loss = AdaptiveTaskLoss(n_out)
        self._sd       = STOCHASTIC_DEPTH_PROB

    def forward(self, rssi, edge_index, edge_attr, ap_pos, tda_images, mask=None, **kw):
        ug = not self.training or torch.rand(1).item() > self._sd
        ut = not self.training or torch.rand(1).item() > self._sd
        fg = self.gat(rssi,edge_index,edge_attr,mask) if ug \
             else torch.zeros(rssi.size(0),GAT_OUT_DIM,device=rssi.device)
        ft = self.tf(rssi,ap_pos,mask_pad=(~(rssi>1e-6)) if mask is not None else None) if ut \
             else torch.zeros(rssi.size(0),TF_OUT_DIM,device=rssi.device)
        fc = self.cnn(tda_images)
        fg,ft = self.c_gt(fg,ft)
        fc,fg = self.c_cg(fc,fg)
        fc,ft = self.c_ct(fc,ft)
        pi = self.fusion(torch.cat([fg,ft,fc],-1))
        return pi + self.pinn(rssi, pi)
