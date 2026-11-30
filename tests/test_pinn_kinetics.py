import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pinn_kinetics import MonodParams, hybrid_pinn_loss  # noqa: E402


class TestPINNKinetics(unittest.TestCase):
    def test_hybrid_loss_penalizes_negative_substrate(self) -> None:
        params = MonodParams(mu_max_d_inv=0.4, k_s_kg_m3=2.0, yield_x_s=0.1)
        times = [0.0, 0.5, 1.0, 1.5]
        x_traj = [1.0, 1.0, 1.0, 1.0]
        s_pos = [10.0, 8.0, 6.0, 4.0]
        s_neg = [10.0, 8.0, -1.0, 4.0]

        l_pos = hybrid_pinn_loss(s_pos, s_pos, times, x_traj, params)
        l_neg = hybrid_pinn_loss(s_pos, s_neg, times, x_traj, params)
        self.assertEqual(l_pos["loss_nonneg"], 0.0)
        self.assertGreater(l_neg["loss_nonneg"], 0.0)
        self.assertGreater(l_neg["loss_total"], l_pos["loss_total"])


if __name__ == "__main__":
    unittest.main()
