"""PreplayWM-OOD Zero-XML-Hack Gym Wrappers & 5-Guardrail Suite Auditor (MIT License)."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import gymnasium as gym


class OODTwoRoomWrapper(gym.Wrapper):
    """Injects a 70%-width blocking wall (visible red OR 100% invisible glass) into `swm/TwoRoom-v1`."""
    def __init__(self, env):
        super().__init__(env)
        self.bar_box = None   # (x0, y0, x1, y1)
        self.visible = False
        self.ood_hits = 0

    def configure_ood(self, bar_box=None, visible: bool = False):
        self.bar_box = None if bar_box is None else tuple(float(v) for v in bar_box)
        self.visible = bool(visible)
        self.ood_hits = 0

    def step(self, action):
        u = self.env.unwrapped
        prev_pos = np.array([u.agent_pos[0], u.agent_pos[1]], dtype=np.float64)
        obs, rew, term, trunc, info = self.env.step(action)
        if self.bar_box is not None:
            x0, y0, x1, y1 = self.bar_box
            cur = np.array([u.agent_pos[0], u.agent_pos[1]], dtype=np.float64)
            if (x0 - 6 <= cur[0] <= x1 + 6) and (y0 - 6 <= cur[1] <= y1 + 6):
                u.agent_pos[0], u.agent_pos[1] = prev_pos[0], prev_pos[1]
                self.ood_hits += 1
        return obs, rew, term, trunc, info


class OODReacherWrapper(gym.Wrapper):
    """Injects an invisible outer-arc glass barrier or OOD joint damping into `swm/ReacherDMControl-v0`."""
    def __init__(self, env):
        super().__init__(env)
        self.arc_theta = None
        self.arc_half_ang = 0.38
        self.arc_r_min = 0.115
        self.ood_hits = 0

    def configure_ood(self, arc_theta=None, arc_half_ang: float = 0.38, arc_r_min: float = 0.115, damping_mult: float = 1.0):
        self.arc_theta = None if arc_theta is None else float(arc_theta)
        self.arc_half_ang = float(arc_half_ang)
        self.arc_r_min = float(arc_r_min)
        self.ood_hits = 0
        phy = self.env.unwrapped.env.physics
        if not hasattr(self, "_base_damp"):
            self._base_damp = phy.model.dof_damping.copy()
        phy.model.dof_damping[:] = self._base_damp * float(damping_mult)

    def step(self, action):
        phy = self.env.unwrapped.env.physics
        prev_qpos = phy.data.qpos.copy()
        obs, rew, term, trunc, info = self.env.step(action)
        if self.arc_theta is not None:
            tip = phy.named.data.geom_xpos["finger", :2]
            r = float(np.linalg.norm(tip))
            ang = float(np.arctan2(tip[1], tip[0]))
            da = abs((ang - self.arc_theta + np.pi) % (2 * np.pi) - np.pi)
            if r > self.arc_r_min and da < self.arc_half_ang:
                phy.data.qpos[:2] = prev_qpos[:2]
                phy.data.qvel[:2] = 0.0
                phy.forward()
                self.ood_hits += 1
        return obs, rew, term, trunc, info


class OODPushTWrapper(gym.Wrapper):
    """Injects a 100% invisible tabletop glass bar or OOD T-block mass shift into `swm/PushT-v1`."""
    def __init__(self, env):
        super().__init__(env)
        self.bar_center = None
        self.bar_normal = None
        self.half_len = 42.0
        self.half_thick = 10.0
        self.ood_hits = 0

    def configure_ood(self, bar_center=None, bar_normal=None, half_len: float = 42.0, half_thick: float = 10.0, mass_mult: float = 1.0):
        self.bar_center = None if bar_center is None else np.asarray(bar_center, dtype=np.float64)
        self.bar_normal = None if bar_normal is None else (np.asarray(bar_normal, dtype=np.float64) / (np.linalg.norm(bar_normal) + 1e-8))
        self.half_len, self.half_thick, self.ood_hits = float(half_len), float(half_thick), 0
        u = self.env.unwrapped
        if not hasattr(self, "_base_mass"):
            self._base_mass, self._base_moment = float(u.block.mass), float(u.block.moment)
        u.block.mass = self._base_mass * float(mass_mult)
        u.block.moment = self._base_moment * float(mass_mult)

    def step(self, action):
        u = self.env.unwrapped
        prev_p = np.array([u.agent.position.x, u.agent.position.y], dtype=np.float64)
        obs, rew, term, trunc, info = self.env.step(action)
        if self.bar_center is not None and self.bar_normal is not None:
            cur_p = np.array([u.agent.position.x, u.agent.position.y], dtype=np.float64)
            n = self.bar_normal
            t_u = np.array([-n[1], n[0]])
            rel = cur_p - self.bar_center
            if abs(float(rel @ t_u)) < self.half_len + 15.0 and abs(float(rel @ n)) < self.half_thick + 15.0:
                u.agent.position = (float(prev_p[0]), float(prev_p[1]))
                u.agent.velocity = (0.0, 0.0)
                self.ood_hits += 1
        return obs, rew, term, trunc, info


class OODCubeWrapper(gym.Wrapper):
    """Injects a 100% invisible 3D glass partition wall or OOD cube mass shift into `swm/OGBCube-v0`."""
    def __init__(self, env):
        super().__init__(env)
        import mujoco
        u = self.env.unwrapped
        self._mujoco = mujoco
        self._cube_body_id = mujoco.mj_name2id(u._model, mujoco.mjtObj.mjOBJ_BODY, "object_0")
        self._base_mass = float(u._model.body_mass[self._cube_body_id])
        self._base_inertia = u._model.body_inertia[self._cube_body_id].copy()
        self._cube_qpos_adr = int(u._model.joint("object_joint_0").qposadr[0])
        self._cube_qvel_adr = int(u._model.joint("object_joint_0").dofadr[0])
        self.bar_center = self.bar_normal = None
        self.half_len, self.half_thick, self.z_max, self.ood_hits = 0.085, 0.012, 0.40, 0

    def configure_ood(self, bar_center=None, bar_normal=None, half_len: float = 0.085, half_thick: float = 0.012, z_max: float = 0.40, mass_mult: float = 1.0):
        self.bar_center = None if bar_center is None else np.asarray(bar_center, dtype=np.float64)
        self.bar_normal = None if bar_normal is None else (np.asarray(bar_normal, dtype=np.float64) / (np.linalg.norm(bar_normal) + 1e-8))
        self.half_len, self.half_thick, self.z_max, self.ood_hits = float(half_len), float(half_thick), float(z_max), 0
        u = self.env.unwrapped
        u._model.body_mass[self._cube_body_id] = self._base_mass * float(mass_mult)
        u._model.body_inertia[self._cube_body_id] = self._base_inertia * float(mass_mult)
        self._mujoco.mj_forward(u._model, u._data)

    def step(self, action):
        u = self.env.unwrapped
        prev_qpos = u._data.qpos.copy()
        prev_info = u.compute_ob_info()
        prev_cube, prev_eff = prev_info["privileged/block_0_pos"].copy(), prev_info["proprio/effector_pos"].copy()
        obs, rew, term, trunc, info = self.env.step(action)
        if self.bar_center is not None and self.bar_normal is not None:
            n = self.bar_normal; t_u = np.array([-n[1], n[0]])
            def _hit(p, pp, rad):
                if p[2] >= self.z_max and pp[2] >= self.z_max: return False, 0.0
                rc, rp = p[:2] - self.bar_center, pp[:2] - self.bar_center
                uc, vc, up, vp = float(rc @ t_u), float(rc @ n), float(rp @ t_u), float(rp @ n)
                if (abs(uc) < self.half_len + rad and abs(vc) < self.half_thick + rad and p[2] < self.z_max) or \
                   (vp * vc < 0 and abs(0.5 * (up + uc)) < self.half_len + rad and min(p[2], pp[2]) < self.z_max):
                    return True, (1.0 if vp >= 0 else -1.0)
                return False, 0.0
            hc, sc = _hit(info["privileged/block_0_pos"], prev_cube, 0.020)
            he, _ = _hit(info["proprio/effector_pos"], prev_eff, 0.025)
            if hc or he:
                self.ood_hits += 1
                if he:
                    for jid in u._arm_joint_ids:
                        u._data.qpos[int(u._model.jnt_qposadr[jid])] = prev_qpos[int(u._model.jnt_qposadr[jid])]
                        u._data.qvel[int(u._model.jnt_dofadr[jid])] = 0.0
                if hc:
                    rel = info["privileged/block_0_pos"][:2] - self.bar_center
                    u._data.qpos[self._cube_qpos_adr : self._cube_qpos_adr + 2] = self.bar_center + float(rel @ t_u) * t_u + sc * (self.half_thick + 0.022) * n
                self._mujoco.mj_forward(u._model, u._data); u.post_step()
                obs, info = u.compute_observation(), u.get_step_info()
                term = bool(info.get("success", False))
        return obs, rew, term, trunc, info


def audit_ood_suite_dir(suites_dir: Path | str) -> dict:
    """Verify all 13 PreplayWM-OOD JSON suites for schema integrity, task counts, and audit certificates."""
    suites_dir = Path(suites_dir)
    report = {"total_suites": 0, "total_tasks": 0, "passed": True, "details": []}
    for p in sorted(suites_dir.glob("*.json")):
        d = json.load(open(p))
        n = len(d.get("tasks", []))
        cert = d.get("audit_certificate", {})
        ok = (n == 50) and (cert.get("multi_body_overlaps") == 0) and (cert.get("degenerate_tasks") == 0)
        report["total_suites"] += 1
        report["total_tasks"] += n
        report["passed"] = report["passed"] and ok
        report["details"].append({"file": p.name, "env": d.get("env_id"), "n": n, "ok": ok})
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit_dir", type=str, required=True)
    args = ap.parse_args()
    rep = audit_ood_suite_dir(args.audit_dir)
    print(json.dumps(rep, indent=2))
    assert rep["passed"] and rep["total_tasks"] == 650
    print("=== ALL 13 PREPLAYWM-OOD SUITES (650 TASKS) PASSED AUDIT! ===")
