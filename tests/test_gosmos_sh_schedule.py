from __future__ import annotations

import unittest
from types import SimpleNamespace

from gosmos_trainer.training import _advance_sh_degree


class ShScheduleTests(unittest.TestCase):
    def test_degree_follows_graphdeco_thousand_update_ramp(self):
        model = SimpleNamespace(active_sh_degree=0, max_sh_degree=3)
        calls = []

        def oneup():
            calls.append(True)
            model.active_sh_degree = min(
                model.active_sh_degree + 1, model.max_sh_degree
            )

        model.oneupSHdegree = oneup

        for completed_update in (1, 999, 1000, 1999, 2000, 3000, 4000):
            changed = _advance_sh_degree(model, completed_update)
            self.assertEqual(completed_update in (1000, 2000, 3000), changed)

        self.assertEqual(3, model.active_sh_degree)
        self.assertEqual(3, len(calls))


if __name__ == "__main__":
    unittest.main()
