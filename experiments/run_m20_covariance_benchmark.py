"""M20 benchmark: 1-observation vs 4-observation fused error/sigma under injected noise (run manually)."""

from __future__ import annotations

from pathlib import Path
import json
import sys

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
for _p in (_ROOT / "src", _ROOT):
    sys.path.insert(0, str(_p))

from application import FixtureTaskCell  # noqa: E402
from task_execution.cell_ops import CellOps  # noqa: E402


def main(noise_mm: float = 0.7, seeds: int = 20) -> None:
    cell = FixtureTaskCell(arm_type="6dof")
    e1, e4, s1, s4 = [], [], [], []
    for seed in range(seeds):
        ops = CellOps(cell, noise_mm=noise_mm, seed=seed)
        ops.observe()
        gt = ops._tree0.T_world_component.translation_m[:2]  # noqa: SLF001
        for k in range(4):
            o = ops.localise()
            err = float(np.linalg.norm(ops._bracket.position_world_m[:2] - gt)) * 1000  # noqa: SLF001
            if k == 0:
                e1.append(err)
                s1.append(o.sigma_mm)
        e4.append(err)
        s4.append(o.sigma_mm)
    rms = lambda v: float(np.sqrt(np.mean(np.square(v))))  # noqa: E731
    out = {
        "noise_mm": noise_mm, "seeds": seeds,
        "obs1": {"rms_err_mm": rms(e1), "mean_sigma_mm": float(np.mean(s1))},
        "obs4": {"rms_err_mm": rms(e4), "mean_sigma_mm": float(np.mean(s4))},
    }
    path = _ROOT / "benchmarks" / "m20_covariance_results.json"
    path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
