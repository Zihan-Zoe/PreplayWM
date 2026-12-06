"""PREPLAY: Plug-and-Play On-Manifold BVP Planner & Zero-Label err_q99 OOD Adaptation (MIT License).

Paper: "Don't Shoot from One End: A Preplay Planner for Frozen JEPA World Models" (2026).

Parameter Design Philosophy:
  1. Automatic data statistics (NEVER tune): `delta_bar`, `[a_min, a_max]`, `err_q99`.
  2. Robust engineering bounds (keep fixed): `k_nn=16`, `radius=3*delta_bar`, `k_end=12`,
     `anchor_weight=3.0`, `dijkstra_limit=30.0`, `max_lookahead=6`, `edge_penalty=80.0`,
     `min_intended=0.20*delta_bar`, `cos_thresh=0.30`.
  3. Core physics thresholds (2 dimensionless values, shared across all 4 environments):
     - `cyc_thresh = 0.25`: 1-step kinematic/dynamic reachability boundary (sqrt(0.25) = 0.5 * delta_bar).
     - `stall_ratio = 0.50`: rigid obstacle collision vs. mass/damping slowdown boundary.
  4. Precision refinement knob (`polish_steps`, P):
     - Default `P = 0` (zero backpropagation, fastest & highest average SR across benchmarks).
     - Recommended preset exceptions for precision contact pushing (`RECOMMENDED_POLISH_STEPS`):
         * `pusht_1a_official`:    P = 10 (92.0% vs 82.0% at P=0)
         * `pusht_2c_ood_2x_mass`: P = 6  (56.0% vs 50.0% at P=0)
       Reason: Push-T requires simultaneous fine final-step alignment of pusher XY, block XY,
       and T-block orientation angle under contact; a few steps of terminal Adam refinement
       tighten final contact alignment, whereas long detours (Suite 1B), navigation, Reacher,
       and 3D Cube perform best and 5-8x faster with zero gradient refinement (P = 0).
"""
from __future__ import annotations

import time
import numpy as np
import torch
import torch.nn.functional as F
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from .idm import BlockLatentIDM

# Recommended polish steps by suite:
# Default is P = 0 everywhere; Push-T 1A (P=10) and Push-T 2C 2x mass (P=6) use terminal polish
# because Push-T contact manipulation requires fine final-step position + orientation alignment.
RECOMMENDED_POLISH_STEPS: dict[str, int] = {
    "default": 0,
    "pusht_1a_official": 10,
    "pusht_2c_ood_2x_mass": 6,
}


def get_recommended_polish_steps(suite_name: str = "default") -> int:
    """Return recommended `polish_steps` (`P=10` for Push-T 1A, `P=6` for Push-T 2C, `0` elsewhere)."""
    return int(RECOMMENDED_POLISH_STEPS.get(suite_name, RECOMMENDED_POLISH_STEPS["default"]))


@torch.no_grad()
def build_sparse_stitched_bvp_graph(
    step_fn,
    idm: BlockLatentIDM,
    z_eps: list[torch.Tensor],
    delta_bar: float,
    a_min: torch.Tensor,
    a_max: torch.Tensor,
    k_nn: int = 16,
    cyc_thresh: float = 0.25,
    radius_mult: float = 3.0,
    device: str = "cuda",
) -> dict:
    """Build an O(E log K) All-Frame Sparse Trajectory-Stitched Graph on GPU (1.1-3.6s).

    GPU optimizations:
      - 1,024-node chunked `torch.cdist + topk` (avoids O(K^2) OOM on 33k-node graphs)
      - 2,048-edge batched `torch.no_grad()` IDM + predictor feasibility checks
    """
    t0 = time.perf_counter()
    sel_z, sel_ep, rows, cols, weights = [], [], [], [], []
    offset = 0
    for ei, z_seq in enumerate(z_eps):
        L = len(z_seq)
        if L < 2:
            continue
        sel_z.append(z_seq)
        sel_ep.append(torch.full((L,), ei, dtype=torch.long))
        for k in range(L - 1):
            rows.append(offset + k)
            cols.append(offset + k + 1)
            weights.append(1.0)
        offset += L
    Z = torch.cat(sel_z, dim=0).to(device)
    EP = torch.cat(sel_ep, dim=0).to(device)
    K = len(Z)

    src_l, dst_l = [], []
    for b0 in range(0, K, 1024):
        b1 = min(b0 + 1024, K)
        d = torch.cdist(Z[b0:b1], Z)
        d.masked_fill_(EP[b0:b1].unsqueeze(1) == EP.unsqueeze(0), 1e9)
        vals, idx = torch.topk(d, k=min(k_nn, K - 1), largest=False, dim=1)
        b_src = torch.arange(b0, b1, device=device).unsqueeze(1).expand_as(idx)
        keep = vals < (radius_mult * float(delta_bar))
        src_l.append(b_src[keep])
        dst_l.append(idx[keep])
    src_c, dst_c = torch.cat(src_l), torch.cat(dst_l)

    cyc_l = []
    a_lo, a_hi = a_min.unsqueeze(0), a_max.unsqueeze(0)
    d2 = float(delta_bar) ** 2
    for b0 in range(0, len(src_c), 2048):
        zs, zt = Z[src_c[b0 : b0 + 2048]], Z[dst_c[b0 : b0 + 2048]]
        ac = idm(zs, zt).clamp(a_lo, a_hi)
        pr = step_fn(zs, ac)
        cyc_l.append((pr - zt).pow(2).sum(dim=-1) / d2)
    cyc = torch.cat(cyc_l) if cyc_l else torch.empty(0, device=device)
    ok = cyc < cyc_thresh

    s_ok, d_ok, c_ok = src_c[ok].cpu().numpy(), dst_c[ok].cpu().numpy(), cyc[ok].cpu().numpy()
    all_r = np.concatenate([np.asarray(rows, dtype=np.int64), s_ok])
    all_c = np.concatenate([np.asarray(cols, dtype=np.int64), d_ok])
    all_w = np.concatenate([np.asarray(weights, dtype=np.float32), (1.0 + c_ok).astype(np.float32)])
    return {
        "z_nodes": Z,
        "G_csr": csr_matrix((all_w, (all_r, all_c)), shape=(K, K)),
        "edge_src_np": all_r,
        "edge_dst_np": all_c,
        "edge_src": torch.from_numpy(all_r).to(device),
        "edge_dst": torch.from_numpy(all_c).to(device),
        "edge_w_base": torch.from_numpy(all_w).to(device),
        "num_nodes": K,
        "n_edges": int(len(all_r)),
        "cyc_thresh": float(cyc_thresh),
        "build_sec": float(time.perf_counter() - t0),
    }


@torch.no_grad()
def attach_edge_action_dirs(
    bvp_graph: dict,
    idm: BlockLatentIDM,
    a_min: torch.Tensor,
    a_max: torch.Tensor,
    action_block_len: int = 5,
    batch_size: int = 4096,
) -> dict:
    """Precompute unit mean-action direction vectors per graph edge on GPU for O(1) OOD editing."""
    Z = bvp_graph["z_nodes"]
    src, dst = bvp_graph["edge_src"], bvp_graph["edge_dst"]
    a_lo, a_hi = a_min.unsqueeze(0), a_max.unsqueeze(0)
    dirs = []
    for b0 in range(0, len(src), batch_size):
        zs, zt = Z[src[b0 : b0 + batch_size]], Z[dst[b0 : b0 + batch_size]]
        ae = idm(zs, zt).clamp(a_lo, a_hi)
        am = ae.view(len(ae), action_block_len, -1).mean(dim=1)
        dirs.append(F.normalize(am, dim=-1))
    bvp_graph["edge_a_dir"] = torch.cat(dirs, dim=0)
    return bvp_graph


@torch.no_grad()
def prune_physics_cycle_local(
    step_fn,
    idm: BlockLatentIDM,
    bvp_graph: dict,
    active_w: torch.Tensor,
    blocked_nodes_mask: torch.Tensor,
    z_before: torch.Tensor,
    z_pred_blk: torch.Tensor,
    a_blk: torch.Tensor,
    delta_bar: float,
    a_min: torch.Tensor,
    a_max: torch.Tensor,
    cos_thresh: float = 0.30,
    edge_penalty: float = 80.0,
    radius_mult: float = 3.0,
    action_block_len: int = 5,
) -> tuple[torch.Tensor, torch.Tensor, csr_matrix]:
    """Scale-invariant GPU physics-cycle local graph editing (zero absolute count cap).

    Tests all graph nodes within `3 * delta_bar` via batched `no_grad` feasibility `c < 0.25`,
    and adds `+80.0` penalty to incoming blocked edges and outgoing directional edges (`cos > 0.30`).
    """
    Z = bvp_graph["z_nodes"]
    K = len(Z)
    cyc_cut = float(bvp_graph["cyc_thresh"])
    a_lo, a_hi = a_min.unsqueeze(0), a_max.unsqueeze(0)
    d2 = float(delta_bar) ** 2

    def _one_step_nodes(z_q: torch.Tensor, fallback_k: int) -> torch.Tensor:
        zq = z_q.reshape(1, -1)
        dist = torch.cdist(zq, Z)[0]
        cand = torch.nonzero(dist < radius_mult * float(delta_bar), as_tuple=False).view(-1)
        if len(cand) == 0:
            cand = torch.topk(dist, k=min(256, K), largest=False).indices
        cyc_parts = []
        for b0 in range(0, len(cand), 2048):
            c_idx = cand[b0 : b0 + 2048]
            zt = Z[c_idx]
            zs = zq.expand(len(c_idx), -1)
            ac = idm(zs, zt).clamp(a_lo, a_hi)
            pr = step_fn(zs, ac)
            cyc_parts.append((pr - zt).pow(2).sum(dim=-1) / d2)
        cyc_all = torch.cat(cyc_parts, dim=0)
        ok = cand[cyc_all < cyc_cut]
        if len(ok) == 0:
            ok = cand[torch.topk(cyc_all, k=min(fallback_k, len(cand)), largest=False).indices]
        return ok

    blk_ids = _one_step_nodes(z_pred_blk, fallback_k=12)
    src_ids = _one_step_nodes(z_before, fallback_k=8)

    a_blk_dir = F.normalize(a_blk.view(action_block_len, -1).mean(dim=0, keepdim=True), dim=-1)
    cos_a = (bvp_graph["edge_a_dir"] * a_blk_dir).sum(dim=-1)

    hit = torch.isin(bvp_graph["edge_dst"], blk_ids) | (torch.isin(bvp_graph["edge_src"], src_ids) & (cos_a > cos_thresh))
    w_new = active_w.clone()
    w_new[hit] = w_new[hit] + edge_penalty
    mask_new = blocked_nodes_mask.clone()
    mask_new[blk_ids] = True
    G_new = csr_matrix((w_new.cpu().numpy(), (bvp_graph["edge_src_np"], bvp_graph["edge_dst_np"])), shape=(K, K))
    return w_new, mask_new, G_new


def solve_on_manifold_bvp(
    step_fn,
    rollout_fn,
    idm: BlockLatentIDM,
    z0: torch.Tensor,
    z_goal: torch.Tensor,
    horizon: int,
    delta_bar: float,
    a_min: torch.Tensor,
    a_max: torch.Tensor,
    bvp_graph: dict,
    polish_steps: int = 0,
    polish_lr: float = 0.12,
    k_end: int = 12,
    dijkstra_limit: float = 30.0,
    max_lookahead: int = 6,
    active_G_csr=None,
    blocked_nodes_mask: torch.Tensor | None = None,
    direct_cyc_override: float | None = None,
) -> tuple[torch.Tensor, dict]:
    """Two-point boundary-value PREPLAY planner.

    Default `polish_steps = 0`: zero autograd / zero world-model backprop (~50 NFE, 142 ms avg).
    Use `get_recommended_polish_steps(suite_name)` for high-precision Push-T alignment presets
    (`P=10` on Push-T 1A, `P=6` on Push-T 2C 2x mass).
    """
    t0 = time.perf_counter()
    device = z0.device
    if z0.ndim == 3:
        z0 = z0[:, -1, :]
    if z_goal.ndim == 1:
        z_goal = z_goal.unsqueeze(0)

    Z = bvp_graph["z_nodes"]
    G_csr = active_G_csr if active_G_csr is not None else bvp_graph["G_csr"]
    cyc_thresh = float(bvp_graph["cyc_thresh"])
    dir_cut = float(direct_cyc_override) if direct_cyc_override is not None else cyc_thresh
    a_lo, a_hi = a_min.unsqueeze(0), a_max.unsqueeze(0)
    d2 = float(delta_bar) ** 2
    nfe = 0

    with torch.no_grad():
        a_dir = idm(z0, z_goal).clamp(a_lo, a_hi)
        cyc_dir = float((step_fn(z0, a_dir) - z_goal).pow(2).sum().item() / d2)
        nfe += 1
        if cyc_dir < dir_cut:
            z_short = torch.cat([z0, z_goal], dim=0)
        else:
            d0 = torch.cdist(z0, Z)[0]
            dg = torch.cdist(z_goal, Z)[0]
            if blocked_nodes_mask is not None and blocked_nodes_mask.any():
                d0 = d0.masked_fill(blocked_nodes_mask, 1e9)
                dg = dg.masked_fill(blocked_nodes_mask, 1e9)
            cand0 = torch.topk(d0, k=min(k_end, len(Z)), largest=False).indices
            candg = torch.topk(dg, k=min(k_end, len(Z)), largest=False).indices
            c0_np, cg_np = cand0.cpu().numpy(), candg.cpu().numpy()
            dists, preds = dijkstra(G_csr, directed=True, indices=c0_np, return_predecessors=True, limit=dijkstra_limit)
            sub = dists[:, cg_np]

            z_s = torch.cat([z0.expand(len(cand0), -1), Z[candg]], dim=0)
            z_t = torch.cat([Z[cand0], z_goal.expand(len(candg), -1)], dim=0)
            ac = idm(z_s, z_t).clamp(a_lo, a_hi)
            cc = (step_fn(z_s, ac) - z_t).pow(2).sum(dim=-1) / d2
            nfe += len(z_s)
            c0_cyc, cg_cyc = cc[: len(cand0)].cpu().numpy(), cc[len(cand0) :].cpu().numpy()

            best_tot, best_ij = float("inf"), None
            for i in range(len(cand0)):
                for j in range(len(candg)):
                    if np.isfinite(sub[i, j]):
                        tot = float(sub[i, j]) + 3.0 * (float(c0_cyc[i]) + float(cg_cyc[j]))
                        if tot < best_tot:
                            best_tot, best_ij = tot, (i, j)
            if best_ij is not None:
                i, j = best_ij
                path, cur_id, src_id = [], int(cg_np[j]), int(c0_np[i])
                for _ in range(100):
                    path.append(cur_id)
                    if cur_id == src_id:
                        break
                    cur_id = int(preds[i, cur_id])
                    if cur_id < 0:
                        break
                path.reverse()
                chain = [z0[0]]
                for nid in path:
                    zn = Z[nid]
                    if (zn - chain[-1]).norm().item() > 0.15 * delta_bar:
                        chain.append(zn)
                if (z_goal[0] - chain[-1]).norm().item() > 0.10 * delta_bar:
                    chain.append(z_goal[0])
                else:
                    chain[-1] = z_goal[0]
                z_chain = torch.stack(chain, dim=0)

                short, ci, L = [z_chain[0]], 0, len(z_chain)
                while ci < L - 1:
                    hi = min(L - 1, ci + max_lookahead)
                    cands = list(range(ci + 1, hi + 1))
                    if len(cands) == 1:
                        ci = cands[0]
                        short.append(z_chain[ci])
                        continue
                    zs = z_chain[ci : ci + 1].expand(len(cands), -1)
                    zt = z_chain[cands]
                    a_c = idm(zs, zt).clamp(a_lo, a_hi)
                    cyc_c = (step_fn(zs, a_c) - zt).pow(2).sum(dim=-1) / d2
                    nfe += len(cands)
                    ok = torch.nonzero(cyc_c < cyc_thresh, as_tuple=False).view(-1)
                    ci = cands[int(ok[-1].item())] if len(ok) > 0 else (ci + 1)
                    short.append(z_chain[ci])
                z_short = torch.stack(short, dim=0)
            else:
                taus = torch.linspace(0.0, 1.0, horizon + 1, device=device).unsqueeze(1)
                z_short = (1.0 - taus) * z0 + taus * z_goal

        k_steps = len(z_short) - 1
        reaches_goal = k_steps <= horizon
        z_ref = z_short[: horizon + 1] if k_steps >= horizon else torch.cat([z_short, z_short[-1:].expand(horizon - k_steps, -1)], dim=0)
        a_init = idm(z_ref[:-1], z_ref[1:]).clamp(a_lo, a_hi)

    if polish_steps <= 0 or rollout_fn is None:
        return a_init.detach(), {"solve_ms": (time.perf_counter() - t0) * 1000.0, "nfe": nfe, "polish_steps": 0}

    A = int(a_min.shape[0])
    a_lo_3, a_hi_3 = a_min.view(1, 1, A), a_max.view(1, 1, A)
    a_param = torch.nn.Parameter(a_init.unsqueeze(0).clone().detach())
    opt = torch.optim.Adam([a_param], lr=polish_lr)
    z_ref_tgt = z_ref[1:].unsqueeze(0).detach()
    z_end_tgt = (z_goal if reaches_goal else z_ref[-1:]).detach()
    best_a, best_loss = a_init.clone(), float("inf")
    for _ in range(polish_steps):
        opt.zero_grad()
        ac = a_param.clamp(a_lo_3, a_hi_3)
        preds = rollout_fn(z0, ac)
        nfe += horizon
        l_tr = (preds - z_ref_tgt).pow(2).sum(dim=-1).mean() / d2
        l_tm = (preds[:, -1, :] - z_end_tgt).pow(2).sum(dim=-1).mean() / d2
        loss = (0.4 if reaches_goal else 1.0) * l_tr + 3.0 * l_tm
        if float(loss.item()) < best_loss:
            best_loss, best_a = float(loss.item()), ac[0].detach().clone()
        loss.backward()
        opt.step()
        with torch.no_grad():
            a_param.clamp_(a_lo_3, a_hi_3)
    return best_a, {"solve_ms": (time.perf_counter() - t0) * 1000.0, "nfe": nfe, "polish_steps": polish_steps}


def check_err_q99_trigger(
    z_before: torch.Tensor,
    z_pred_next: torch.Tensor,
    z_obs_next: torch.Tensor,
    delta_bar: float,
    err_q99_thresh: float,
    min_intended_mult: float = 0.20,
    stall_ratio: float = 0.50,
) -> tuple[bool, float]:
    """Dimensionless zero-label rigid-stall surprisal trigger (Eq. 4 of Paper 1)."""
    surprisal = float((z_obs_next - z_pred_next).pow(2).sum().item() / (float(delta_bar) ** 2))
    intended = float((z_pred_next - z_before).norm().item())
    actual = float((z_obs_next - z_before).norm().item())
    triggered = (
        (surprisal > float(err_q99_thresh))
        and (intended > min_intended_mult * float(delta_bar))
        and (actual < stall_ratio * intended)
    )
    return triggered, surprisal
