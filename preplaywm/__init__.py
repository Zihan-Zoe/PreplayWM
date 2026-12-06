"""PREPLAY v1 — Plug-and-Play On-Manifold BVP+IDM & Zero-Label err_q99 for Frozen JEPA World Models."""
from .idm import BlockLatentIDM
from .bvp_planner import (
    RECOMMENDED_POLISH_STEPS,
    attach_edge_action_dirs,
    build_sparse_stitched_bvp_graph,
    check_err_q99_trigger,
    get_recommended_polish_steps,
    prune_physics_cycle_local,
    solve_on_manifold_bvp,
)
from .ood_wrappers import (
    OODCubeWrapper,
    OODPushTWrapper,
    OODReacherWrapper,
    OODTwoRoomWrapper,
    audit_ood_suite_dir,
)

__all__ = [
    "BlockLatentIDM",
    "RECOMMENDED_POLISH_STEPS",
    "get_recommended_polish_steps",
    "build_sparse_stitched_bvp_graph",
    "attach_edge_action_dirs",
    "prune_physics_cycle_local",
    "solve_on_manifold_bvp",
    "check_err_q99_trigger",
    "OODTwoRoomWrapper",
    "OODReacherWrapper",
    "OODPushTWrapper",
    "OODCubeWrapper",
    "audit_ood_suite_dir",
]
