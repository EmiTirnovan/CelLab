"""Teste pentru integrarea rețelelor neuronale în API-ul interfeței grafice."""

import unittest

from cellab.gui import nn_bridge, server


class TestGuiNnCatalog(unittest.TestCase):

    def test_nn_models_catalog_lists_trained_games(self):
        data = server.api_nn_models({}, {})
        self.assertIn("torch_available", data)
        self.assertIn("games", data)
        for key in ("forest_fire", "brians_brain", "langtons_ant"):
            self.assertIn(key, data["games"])
            self.assertIn("cnn", data["games"][key]["models"])
            self.assertIn("mlp", data["games"][key]["models"])

    def test_match_game_resolves_supported_and_ignores_others(self):
        self.assertEqual(nn_bridge.match_game({"name": "Forest Fire"}), "forest_fire")
        self.assertEqual(nn_bridge.match_game({"name": "Brian's Brain"}), "brians_brain")
        self.assertEqual(nn_bridge.match_game({"name": "Langton's Ant"}), "langtons_ant")
        self.assertIsNone(nn_bridge.match_game({"name": "Game of Life"}))
        self.assertIsNone(nn_bridge.match_game({"name": "Forest Fire (stocastic)"}))

    def test_unsupported_automaton_rejected(self):
        d = server.api_preset({"file": ["game_of_life.json"]}, {})
        with self.assertRaises(server.ApiError):
            server.api_nn_simulate({}, {
                "automaton": d["automaton"],
                "params": d["params"],
                "init_cells": d["init_cells"],
                "model": "cnn",
            })


@unittest.skipUnless(nn_bridge.torch_status()["available"], "PyTorch nu este instalat")
class TestGuiNnInference(unittest.TestCase):

    def _preset(self, name):
        return server.api_preset({"file": [name]}, {})

    def test_cnn_matches_algorithm_on_native_preset_sizes(self):
        for fname in ("forest_fire.json", "brians_brain.json", "langtons_ant.json"):
            d = self._preset(fname)
            res = server.api_nn_simulate({}, {
                "automaton": d["automaton"],
                "params": d["params"],
                "init_cells": d["init_cells"],
                "model": "cnn",
                "compare": True,
                "preset_file": fname,
            })
            self.assertEqual(res["mode"], "nn")
            self.assertIsNone(res["nn"]["first_diff_gen"], f"CNN a diferit la {fname}")
            self.assertEqual(res["nn"]["identical_steps"], res["nn"]["total_steps"])
            self.assertEqual(len(res["states"]), len(res["alg_states"]))

    def test_mlp_runs_on_8x8_and_rejects_wrong_size(self):
        d = self._preset("forest_fire.json")
        # 5x4 trebuie respins de MLP cu mesaj clar
        with self.assertRaises(server.ApiError) as cm:
            server.api_nn_simulate({}, {
                "automaton": d["automaton"],
                "params": d["params"],
                "init_cells": d["init_cells"],
                "model": "mlp",
                "compare": True,
            })
        self.assertIn("8×8", str(cm.exception))

        # 8x8 trebuie să meargă și să fie identic cu algoritmul
        init8 = server.api_init({}, {
            "automaton": d["automaton"], "width": 8, "height": 8, "mode": "fit", "base": d["init_cells"],
        })["init_cells"]
        params8 = dict(d["params"], width=8, height=8, num_generations=8)
        res = server.api_nn_simulate({}, {
            "automaton": d["automaton"],
            "params": params8,
            "init_cells": init8,
            "model": "mlp",
            "compare": True,
        })
        self.assertIsNone(res["nn"]["first_diff_gen"])
        self.assertEqual(res["nn"]["identical_steps"], res["nn"]["total_steps"])

    def test_standalone_nn_and_store_intermediate_false(self):
        d = self._preset("brians_brain.json")
        params = dict(d["params"], store_intermediate=False)
        res = server.api_nn_simulate({}, {
            "automaton": d["automaton"],
            "params": params,
            "init_cells": d["init_cells"],
            "model": "cnn",
            "compare": False,
        })
        self.assertIsNone(res["alg_states"])
        self.assertEqual([s["gen"] for s in res["states"]], [0, 5])
        self.assertEqual(len(res["analysis"]["generations"]), 6)
        self.assertEqual(len(res["nn"]["per_step"]), 2)

    def test_boundary_mismatch_emits_warning(self):
        d = self._preset("forest_fire.json")
        params = dict(d["params"], boundary_type="WRAP")
        res = server.api_nn_simulate({}, {
            "automaton": d["automaton"],
            "params": params,
            "init_cells": d["init_cells"],
            "model": "cnn",
            "compare": True,
        })
        self.assertTrue(any("FIXED" in w for w in res["nn"]["warnings"]))


if __name__ == "__main__":
    unittest.main()
