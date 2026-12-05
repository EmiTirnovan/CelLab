"""Teste pentru API-ul interfeței grafice (fără a porni serverul HTTP)."""

import unittest

from cellab.gui import server


class TestGuiApi(unittest.TestCase):

    def _preset(self, name):
        return server.api_preset({"file": [name]}, {})

    def test_presets_listed(self):
        files = {p["file"] for p in server.api_presets({}, {})["presets"]}
        self.assertIn("forest_fire.json", files)
        self.assertIn("ecosystem.json", files)

    def test_simulate_preset_and_analysis(self):
        d = self._preset("forest_fire.json")
        res = server.api_simulate({}, {"automaton": d["automaton"], "params": d["params"], "init_cells": d["init_cells"]})
        self.assertEqual(res["analysis"]["stable_at"], 3)
        self.assertEqual(res["analysis"]["cycle"], {"start": 3, "period": 1})
        self.assertEqual(res["analysis"]["counts"]["series"], ["Empty", "Tree", "Fire"])

    def test_cycle_detected_for_blinker(self):
        d = self._preset("game_of_life.json")
        cells = [[0] * 5 for _ in range(5)]
        cells[2][1] = cells[2][2] = cells[2][3] = 1
        params = dict(d["params"], width=5, height=5, num_generations=6)
        res = server.api_simulate({}, {"automaton": d["automaton"], "params": params, "init_cells": cells})
        self.assertEqual(res["analysis"]["cycle"], {"start": 0, "period": 2})
        self.assertIsNone(res["analysis"]["stable_at"])

    def test_store_intermediate_false_returns_first_and_last(self):
        d = self._preset("rule30.json")
        params = dict(d["params"], store_intermediate=False)
        res = server.api_simulate({}, {"automaton": d["automaton"], "params": params, "init_cells": d["init_cells"]})
        self.assertEqual([s["gen"] for s in res["states"]], [0, 6])
        self.assertEqual(len(res["analysis"]["generations"]), 7)

    def test_invalid_rule_gives_readable_error(self):
        d = self._preset("forest_fire.json")
        d["automaton"]["rule"]["rules"][1]["if"] = "count(LAVA) > 0"
        with self.assertRaises(server.ApiError) as cm:
            server.api_validate({}, {"automaton": d["automaton"]})
        self.assertIn("LAVA", str(cm.exception))

    def test_invalid_initial_state(self):
        d = self._preset("forest_fire.json")
        bad = [row[:] for row in d["init_cells"]]
        bad[0][0] = 7
        with self.assertRaises(server.ApiError):
            server.api_simulate({}, {"automaton": d["automaton"], "params": d["params"], "init_cells": bad})

    def test_too_large_simulation_is_rejected(self):
        d = self._preset("forest_fire.json")
        params = dict(d["params"], width=300, height=300, num_generations=5000)
        with self.assertRaises(server.ApiError):
            server.build_params(params, "x")

    def test_fit_matrix_centers_pattern(self):
        self.assertEqual(server.fit_matrix([[1]], 3, 3), [[0, 0, 0], [0, 1, 0], [0, 0, 0]])

    def test_preset_path_traversal_blocked(self):
        with self.assertRaises(server.ApiError):
            server.api_preset({"file": ["../README.md"]}, {})


if __name__ == "__main__":
    unittest.main()
