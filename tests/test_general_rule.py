"""
Teste pentru REGULA GENERALĂ (GeneralRule) și pentru toate automatele din configs/.

Verifică:
 1. Siguranța și validarea expresiilor / specificațiilor.
 2. Că fiecare automat din configs/ se încarcă, se validează și rulează.
 3. Comportamentul corect (o generație calculată de mână) pentru fiecare automat.
"""

import os
import tempfile
import unittest

from cellab.core.id_generator import IDGenerator
from cellab.core.models import AutomatonDefinition, ExperimentParams
from cellab.engine.simulation_engine import SimulationEngine
from cellab.presets.config_loader import list_config_files, load_preset_from_file
from cellab.rules.expression import Expression, ExpressionError
from cellab.rules.general_rule import GeneralRule
from cellab.storage.state_storage import StateStorage

CONFIGS = os.path.join(os.path.dirname(__file__), "..", "configs")


def cfg(name: str) -> str:
    return os.path.join(CONFIGS, name)


def run(config: str, generations: int | None = None, storage=None):
    """Încarcă un automat, îl rulează și întoarce (definiție, engine)."""
    IDGenerator.reset_all()
    defn, params, rule, init = load_preset_from_file(cfg(config))
    if generations is not None:
        params.num_generations = generations
    engine = SimulationEngine(defn, params, rule, storage=storage)
    engine.initialize_world(custom_cells=init)
    engine.run_simulation()
    return defn, engine


def ascii_states(defn, engine) -> list[list[str]]:
    return [s.render_ascii(defn.cell_types).split("\n") for s in engine.all_states]


# ===========================================================================
# 1. Expresii și validare
# ===========================================================================

class TestExpressions(unittest.TestCase):

    def test_valid_expression_and_free_names(self):
        e = Expression("count(FIRE) >= threshold and cell != EMPTY")
        self.assertEqual(e.names, {"count", "FIRE", "threshold", "cell", "EMPTY"})

    def test_comprehension_variable_is_not_a_free_name(self):
        e = Expression("sum(1 for x in neighbors if x >= 4)")
        self.assertEqual(e.names, {"sum", "neighbors"})
        self.assertEqual(e.evaluate({"__builtins__": {}, "sum": sum, "neighbors": (5, 1, 4)}), 2)

    def test_rejects_attribute_access(self):
        with self.assertRaises(ExpressionError):
            Expression("().__class__")

    def test_rejects_dunder_names(self):
        with self.assertRaises(ExpressionError):
            Expression("__import__('os')")

    def test_rejects_lambda_and_subscript(self):
        for src in ("(lambda: 1)()", "neighbors[0]"):
            with self.assertRaises(ExpressionError):
                Expression(src)

    def test_syntax_error_message(self):
        with self.assertRaises(ExpressionError):
            Expression("count(FIRE >= ")


class TestSpecValidation(unittest.TestCase):

    def setUp(self):
        IDGenerator.reset_all()
        self.defn = AutomatonDefinition("T", 2, "MOORE")
        self.defn.add_cell_type("Empty", ".")
        self.defn.add_cell_type("Tree", "T")

    def test_unknown_state_name_is_reported(self):
        rule = GeneralRule({"rules": [{"state": "TREE", "if": "count(FIRE) > 0", "become": "EMPTY"}]})
        with self.assertRaises(ValueError) as cm:
            rule.validate(self.defn)
        self.assertIn("FIRE", str(cm.exception))

    def test_unknown_state_in_state_field(self):
        rule = GeneralRule({"rules": [{"state": "LAVA", "become": "EMPTY"}]})
        with self.assertRaises(ValueError):
            rule.validate(self.defn)

    def test_unknown_rule_field(self):
        with self.assertRaises(ValueError):
            GeneralRule({"rules": [{"state": "TREE", "becom": "EMPTY"}]})

    def test_rule_without_action(self):
        with self.assertRaises(ValueError):
            GeneralRule({"rules": [{"state": "TREE", "if": "True"}]})

    def test_move_requires_sequential(self):
        with self.assertRaises(ValueError):
            GeneralRule({"rules": [{"state": "TREE", "move_to": "EMPTY"}]})

    def test_empty_spec(self):
        with self.assertRaises(ValueError):
            GeneralRule({})

    def test_first_matching_rule_wins_and_default_is_stay(self):
        rule = GeneralRule({"rules": [
            {"state": "TREE", "become": "EMPTY"},
            {"state": "TREE", "become": "TREE"},
        ]})
        from cellab.world.grid import GridState
        g = GridState(3, 3)
        g.set_cell(1, 1, 1)
        self.assertEqual(rule.apply(g, 1, 1, self.defn), 0)
        self.assertEqual(rule.apply(g, 0, 0, self.defn), 0)  # nicio regulă -> rămâne


# ===========================================================================
# 2. Toate automatele din configs/
# ===========================================================================

class TestAllConfigs(unittest.TestCase):

    def test_there_are_configs_for_all_document_automata(self):
        names = {os.path.basename(p) for p in list_config_files(CONFIGS)}
        expected = {
            "rule30.json", "brians_brain.json", "cyclic.json", "langtons_ant.json",
            "forest_fire.json", "sandpile.json", "traffic.json", "predator_prey.json",
            "epidemic.json", "schelling.json", "voter.json", "crystal.json",
            "heat_diffusion.json", "falling_sand.json", "ecosystem.json",
        }
        self.assertTrue(expected <= names, f"Lipsesc: {expected - names}")

    def test_every_config_uses_the_general_rule_and_runs(self):
        for path in list_config_files(CONFIGS):
            with self.subTest(config=os.path.basename(path)):
                IDGenerator.reset_all()
                defn, params, rule, init = load_preset_from_file(path)
                self.assertIsInstance(rule, GeneralRule)
                engine = SimulationEngine(defn, params, rule)
                engine.initialize_world(custom_cells=init)
                states = engine.run_simulation()
                self.assertGreaterEqual(len(states), 2)

    def test_every_config_survives_save_and_load(self):
        for path in list_config_files(CONFIGS):
            with self.subTest(config=os.path.basename(path)):
                storage = StateStorage(store_intermediate=True)
                defn, engine = run(os.path.basename(path), generations=3, storage=storage)
                with tempfile.TemporaryDirectory() as tmp:
                    fp = os.path.join(tmp, "exp.json")
                    storage.save_experiment_to_file(fp, defn, engine.params)
                    ldefn, _, lstorage = StateStorage.load_experiment_from_file(fp)
                self.assertEqual(ldefn.value_mode, defn.value_mode)
                for a, b in zip(storage.get_all_states(), lstorage.get_all_states()):
                    self.assertTrue(a.equals(b))
                    self.assertEqual(a.layers, b.layers)

    def test_stochastic_automata_are_reproducible_with_same_seed(self):
        for name in ("forest_fire_stochastic.json", "epidemic_probabilistic.json",
                     "predator_prey.json", "schelling.json", "ecosystem.json"):
            with self.subTest(config=name):
                _, e1 = run(name, generations=8)
                _, e2 = run(name, generations=8)
                self.assertEqual([s.cells for s in e1.all_states], [s.cells for s in e2.all_states])


# ===========================================================================
# 3. Comportamentul fiecărui automat
# ===========================================================================

class TestAutomataBehaviour(unittest.TestCase):

    def test_rule30(self):
        defn, engine = run("rule30.json", generations=3)
        rows = [s.cells[0] for s in engine.all_states]
        self.assertEqual(rows[1], [0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0])
        self.assertEqual(rows[2], [0, 0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0])
        self.assertEqual(rows[3], [0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 0, 0, 0])

    def test_brians_brain(self):
        defn, engine = run("brians_brain.json", generations=1)
        self.assertEqual(ascii_states(defn, engine)[1], [".FDF.", ".D.D.", ".F.F."])

    def test_cyclic(self):
        defn, engine = run("cyclic.json", generations=1)
        self.assertEqual(ascii_states(defn, engine)[1], ["1022", "1322", "0022"])

    def test_langtons_ant_first_steps(self):
        defn, engine = run("langtons_ant.json", generations=4)
        s = engine.all_states
        sym = {ct.symbol: ct.state_id for ct in defn.cell_types}
        # gen 1: pe alb -> dreapta (E), celula devine neagră
        self.assertEqual(s[1].get_cell(5, 5), sym["#"])
        self.assertEqual(s[1].get_cell(5, 6), sym[">"])
        # gen 2: tot pe alb -> dreapta (S)
        self.assertEqual(s[2].get_cell(6, 6), sym["v"])
        # gen 4: ajunge pe celula neagră din centru, orientată N
        self.assertEqual(s[4].get_cell(5, 5), sym["n"])
        # mereu exact o furnică
        for st in s:
            ants = sum(1 for row in st.cells for v in row if v >= 2)
            self.assertEqual(ants, 1)

    def test_forest_fire(self):
        defn, engine = run("forest_fire.json")
        self.assertEqual(ascii_states(defn, engine)[1], ["TTTT.", "TF.FT", ".F.FT", "TFFFT"])
        self.assertTrue(engine.is_stable)

    def test_sandpile_topples_and_stabilises(self):
        defn, engine = run("sandpile.json")
        self.assertEqual(engine.all_states[1].cells, [[0, 2, 2], [3, 4, 2], [1, 3, 0]])
        self.assertTrue(engine.is_stable)
        self.assertTrue(all(v < 4 for row in engine.current_grid.cells for v in row))

    def test_traffic_cars_move_and_are_conserved(self):
        defn, engine = run("traffic.json", generations=2)
        rows = ascii_states(defn, engine)
        self.assertEqual(rows[1], ["...CC.C..C"])
        for s in engine.all_states:
            self.assertEqual(s.count_cells_of_type(1), 4)

    def test_predator_prey_fox_energy_and_death(self):
        defn, engine = run("predator_prey.json", generations=30)
        fox = 2
        for s in engine.all_states[1:]:
            for r in range(s.height):
                for c in range(s.width):
                    if s.cells[r][c] == fox:
                        self.assertGreater(s.layers["energy"][r][c], 0)

    def test_predator_prey_fox_eats_adjacent_rabbit(self):
        IDGenerator.reset_all()
        defn, params, rule, _ = load_preset_from_file(cfg("predator_prey.json"))
        params.width, params.height = 3, 1
        engine = SimulationEngine(defn, params, rule)
        engine.initialize_world(custom_cells=[[2, 1, 0]])  # F R .
        g1 = engine.step()
        self.assertEqual(g1.count_cells_of_type(1), 0)  # iepurele a fost mâncat
        self.assertEqual(g1.count_cells_of_type(2), 1)
        r, c = next((r, c) for r in range(1) for c in range(3) if g1.cells[r][c] == 2)
        self.assertEqual(g1.layers["energy"][r][c], 6 - 1 + 4)

    def test_epidemic_deterministic(self):
        defn, engine = run("epidemic.json", generations=4)
        rows = ascii_states(defn, engine)
        self.assertEqual(rows[1][1], "SSIISSS")  # S cu >= 2 vecini I se infectează
        # cei infectați la gen 0 se vindecă după recovery_time = 3 ture
        self.assertEqual(rows[2][2][2], "I")
        self.assertEqual(rows[3][2][2], "R")

    def test_schelling_everyone_happy_at_the_end(self):
        defn, engine = run("schelling.json")
        self.assertTrue(engine.is_stable)
        g = engine.current_grid
        counts = [g.count_cells_of_type(i) for i in range(3)]
        self.assertEqual(counts, [engine.all_states[0].count_cells_of_type(i) for i in range(3)])

    def test_voter(self):
        defn, engine = run("voter.json", generations=1)
        g0 = engine.all_states[0]
        g1 = engine.all_states[1]
        # verificare manuală a regulii de majoritate pe fiecare celulă
        for r in range(g0.height):
            for c in range(g0.width):
                nbs = g0.get_moore_neighbors(r, c)
                a, b = nbs.count(0), nbs.count(1)
                expected = 0 if a > b else 1 if b > a else g0.cells[r][c]
                self.assertEqual(g1.cells[r][c], expected)

    def test_crystal(self):
        defn, engine = run("crystal.json", generations=2)
        self.assertEqual(engine.all_states[1].count_cells_of_type(1), 5)
        self.assertEqual(engine.all_states[2].count_cells_of_type(1), 9)

    def test_heat_diffusion_converges(self):
        defn, engine = run("heat_diffusion.json")
        self.assertEqual(engine.all_states[1].cells, [[0, 25, 0], [25, 20, 25], [0, 25, 0]])
        vals = [v for row in engine.current_grid.cells for v in row]
        self.assertLess(max(vals) - min(vals), 1)

    def test_falling_sand(self):
        defn, engine = run("falling_sand.json", generations=12)
        rows = ascii_states(defn, engine)
        self.assertEqual(rows[1][1], "..SSS...")  # nisipul a căzut un rând
        for s in engine.all_states:  # materia se conservă
            self.assertEqual(s.count_cells_of_type(1), 4)
            self.assertEqual(s.count_cells_of_type(2), 6)
            self.assertEqual(s.count_cells_of_type(3), 4)

    def test_ecosystem_runs_and_animals_have_energy(self):
        defn, engine = run("ecosystem.json")
        for s in engine.all_states[1:]:
            for r in range(s.height):
                for c in range(s.width):
                    if s.cells[r][c] in (2, 3):
                        self.assertGreaterEqual(s.layers["energy"][r][c], 0)

    def test_game_of_life_glider_moves(self):
        defn, engine = run("game_of_life.json", generations=4)
        g0, g4 = engine.all_states[0], engine.all_states[4]
        shifted = [[g0.get_cell(r - 1, c - 1) for c in range(8)] for r in range(8)]
        self.assertEqual(g4.cells, shifted)


if __name__ == "__main__":
    unittest.main(verbosity=2)
