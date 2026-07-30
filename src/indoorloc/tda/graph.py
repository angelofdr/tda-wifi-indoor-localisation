"""tda/graph.py — k-NN AP graph for GAT branch."""
import numpy as np, sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import GAT_K_NEIGHBORS
from tda.cache import save_graph, load_graph


def build_graph(rssi_norm, ecoords, ncoords, dataset_name="CETC331", k=GAT_K_NEIGHBORS):
    cached = load_graph(dataset_name)
    if cached is not None:
        print(f"    Graph from cache ({cached['edge_index'].shape[1]} edges).")
        return cached

    print(f"    Building AP graph (k={k})...")
    n_aps = rssi_norm.shape[1]
    ap_pos = np.zeros((n_aps,2), dtype=np.float32)
    for ap in range(n_aps):
        mask = rssi_norm[:,ap] > 0.5
        if mask.sum() == 0: continue
        w = rssi_norm[mask,ap]
        ap_pos[ap,0] = np.average(ecoords[mask], weights=w)
        ap_pos[ap,1] = np.average(ncoords[mask], weights=w)

    corr = np.nan_to_num(np.corrcoef(rssi_norm.T), nan=0.0)
    src_l,dst_l,ea_l = [],[],[]
    for i in range(n_aps):
        c = corr[i].copy(); c[i]=-np.inf
        for j in np.argsort(c)[-k:]:
            dx=ap_pos[i,0]-ap_pos[j,0]; dy=ap_pos[i,1]-ap_pos[j,1]
            src_l.append(i); dst_l.append(j)
            ea_l.append([dx,dy,np.sqrt(dx**2+dy**2)])

    edge_index = np.array([src_l,dst_l],dtype=np.int64)
    edge_attr  = np.array(ea_l,dtype=np.float32)
    for col in range(3):
        mx = np.abs(edge_attr[:,col]).max()
        if mx>0: edge_attr[:,col]/=mx

    graph = {"edge_index":edge_index,"edge_attr":edge_attr,
             "ap_positions":ap_pos,"ap_corr":corr.astype(np.float32),"n_aps":n_aps}
    save_graph(graph, dataset_name)
    print(f"    Graph saved ({edge_index.shape[1]} edges, {n_aps} nodes).")
    return graph
