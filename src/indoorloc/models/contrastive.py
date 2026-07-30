"""models/contrastive.py — InfoNCE contrastive pre-training."""
import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np
from tqdm import tqdm
import os, sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import CONTRASTIVE_EPOCHS, CONTRASTIVE_MARGIN, CONTRASTIVE_TEMP, DEVICE, CHECKPOINT_DIR, LR


def _infonce(zi, zj, tau=CONTRASTIVE_TEMP):
    B = zi.size(0)
    z = torch.cat([zi,zj],0)
    sim = torch.mm(z,z.T)/tau
    sim.masked_fill_(torch.eye(2*B,device=z.device).bool(), float('-inf'))
    labels = torch.cat([torch.arange(B,device=z.device)+B, torch.arange(B,device=z.device)])
    return F.cross_entropy(sim, labels)


def pretrain_transformer(tf_branch, rssi_norm, coords_raw, ap_pos_norm, dataset_name):
    ckpt = os.path.join(CHECKPOINT_DIR, f"pretrained_tf_{dataset_name}.pth")
    if os.path.exists(ckpt):
        print(f"    [{dataset_name}] Transformer pre-training loaded from cache.")
        tf_branch.load_state_dict(torch.load(ckpt, map_location=DEVICE))
        return tf_branch

    print(f"    [{dataset_name}] Contrastive pre-training ({CONTRASTIVE_EPOCHS} epochs)...")
    tf_branch = tf_branch.to(DEVICE)
    proj = nn.Sequential(nn.Linear(tf_branch.pool.out_features,64),nn.GELU(),nn.Linear(64,64)).to(DEVICE)
    opt  = torch.optim.AdamW(list(tf_branch.parameters())+list(proj.parameters()), lr=LR)
    rssi_t = torch.FloatTensor(rssi_norm)
    ct     = torch.FloatTensor(coords_raw[:,:2])
    N      = len(rssi_t)
    pos    = ap_pos_norm.to(DEVICE)

    for ep in range(CONTRASTIVE_EPOCHS):
        tf_branch.train(); proj.train()
        tot, nb = 0., 0
        for _ in tqdm(range(N//64), desc=f"      Pretrain {ep+1}/{CONTRASTIVE_EPOCHS}", leave=False):
            ia = torch.randint(0,N,(64,))
            ea,na = ct[ia,0], ct[ia,1]
            d = torch.sqrt((ct[:,0].unsqueeze(0)-ea.unsqueeze(1))**2+(ct[:,1].unsqueeze(0)-na.unsqueeze(1))**2)
            ip = []
            for b in range(64):
                pos_i = torch.where((d[b]<CONTRASTIVE_MARGIN)&(torch.arange(N)!=ia[b]))[0]
                ip.append(pos_i[torch.randint(len(pos_i),(1,))].item() if len(pos_i)>0 else ia[b].item())
            ip = torch.tensor(ip)
            ra,rp = rssi_t[ia].to(DEVICE), rssi_t[ip].to(DEVICE)
            za = F.normalize(proj(tf_branch(ra,pos)),dim=-1)
            zp = F.normalize(proj(tf_branch(rp,pos)),dim=-1)
            loss = _infonce(za,zp)
            opt.zero_grad(); loss.backward(); opt.step()
            tot+=loss.item(); nb+=1
        print(f"      Ep {ep+1}/{CONTRASTIVE_EPOCHS} — InfoNCE={tot/max(nb,1):.4f}")

    torch.save(tf_branch.state_dict(), ckpt)
    return tf_branch.cpu()
