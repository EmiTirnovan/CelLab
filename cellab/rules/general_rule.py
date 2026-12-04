"""
cellab/rules/general_rule.py
----------------------------
REGULA GENERALĂ — un singur mecanism de reguli care descrie TOATE automatele.

În loc să scriem câte o clasă Python pentru fiecare automat, un automat este
descris declarativ (dict / JSON) printr-o listă ordonată de reguli de forma:

    "în starea S, DACĂ <condiție> [cu probabilitatea p], ATUNCI <acțiune>"

Specificația completă
=====================
{
  "update":       "synchronous" | "sequential",   (implicit "synchronous")
  "order":        "row_major" | "bottom_up" | "random",  (doar pt. sequential)
  "neighborhood": "MOORE" | "VON_NEUMANN" | "ELEMENTARY_1D" | ["N","E",...],
                  (implicit: neighborhood_type din AutomatonDefinition)
  "constants":    {"threshold": 2, ...},          (nume folosibile în expresii)
  "attributes":   {"energy": {"default": 0, "FOX": 8}},   (date per celulă)
  "wolfram":      30,       (scurtătură pentru automatele elementare 1D)
  "rules": [
     {
       "state":       "TREE" | 1 | ["A","B"] | "*",  (cui se aplică; implicit oricui)
       "if":          "count(FIRE) >= 1",            (condiție opțională)
       "probability": 0.05 | "1 - (1-p) ** count(I)",(opțional)
       "become":      "FIRE" | "next_state" | "...", (noua stare — expresie)
       "set":         {"energy": "energy - 1"},      (actualizare atribute)

       # --- doar în modul "sequential" (agenți care se mișcă) ---
       "move_to":     "EMPTY" | ["EMPTY","WATER"],   (stările țintă acceptate)
       "directions":  ["S","SW","SE"],               (ordinea / direcțiile permise)
       "range":       "neighbors" | "any",           (vecini sau oriunde pe hartă)
       "choose":      "random" | "first",
       "leave":       "EMPTY" | "RABBIT" | "target", (ce rămâne în urmă)
       "spawn":       {"state": "RABBIT", "on": "GRASS"}  (apare un nou agent)
     },
     ...
  ]
}

Prima regulă care se potrivește câștigă; dacă nicio regulă nu se potrivește,
celula rămâne neschimbată.

Variabile disponibile în expresii
---------------------------------
  cell / state     valoarea celulei curente
  next_state       (cell + 1) mod num_states
  num_states       numărul de tipuri de celule
  neighbors, n     valorile vecinilor (tuplu) și numărul lor
  age              câte generații a stat celula în starea curentă
  gen, row, col, width, height
  <NUME_STARE>     id-ul stării (ex. FIRE, TREE, EMPTY)
  <constantă>, <atribut>  (din "constants" / "attributes")
  target           (doar în "leave") starea celulei țintă a mișcării

Funcții: count(S1, S2, ...), count_not(S...), nb(dir) / neighbor(dir),
         wolfram(cod), rand(), sum, min, max, abs, round, int, float, len, any, all
"""

from __future__ import annotations

import random

from cellab.rules.expression import Expression, ExpressionError
from cellab.rules.transition_rule import TransitionRule

# Direcțiile (rând, coloană) relative la celula curentă
DIRECTIONS: dict[str, tuple[int, int]] = {
    "N": (-1, 0), "S": (1, 0), "E": (0, 1), "W": (0, -1),
    "NE": (-1, 1), "NW": (-1, -1), "SE": (1, 1), "SW": (1, -1),
}

NEIGHBORHOODS: dict[str, list[str]] = {
    "MOORE": ["NW", "N", "NE", "W", "E", "SW", "S", "SE"],
    "VON_NEUMANN": ["N", "S", "E", "W"],
    "ELEMENTARY_1D": ["W", "E"],
}

_SAFE_FUNCS = {
    "sum": sum, "min": min, "max": max, "abs": abs, "round": round,
    "int": int, "float": float, "len": len, "any": any, "all": all,
}

# Variabile/funcții care se calculează per celulă
_DYNAMIC_NAMES = {
    "cell", "state", "next_state", "neighbors", "n", "age", "gen", "row", "col",
    "count", "count_not", "nb", "neighbor", "wolfram", "target",
}

_RULE_KEYS = {
    "state", "if", "probability", "become", "set",
    "move_to", "directions", "range", "choose", "leave", "spawn", "comment",
}
_SPEC_KEYS = {
    "type", "update", "order", "neighborhood", "constants", "attributes",
    "wolfram", "rules", "comment", "description",
}


# ==========================================================================
# Structuri interne
# ==========================================================================

class _Rule:
    """O regulă individuală, compilată (expresiile sunt validate sintactic)."""

    def __init__(self, index: int, raw: dict, sequential: bool):
        if not isinstance(raw, dict):
            raise ValueError(f"Regula #{index} trebuie să fie un obiect (dict).")
        unknown = set(raw) - _RULE_KEYS
        if unknown:
            raise ValueError(f"Regula #{index}: câmpuri necunoscute {sorted(unknown)}. Permise: {sorted(_RULE_KEYS)}")

        self.index = index
        self.raw_states = raw.get("state", "*")
        self.cond = _expr(raw.get("if"), index, "if")
        self.prob = _expr(raw.get("probability"), index, "probability")
        self.become = _expr(raw.get("become"), index, "become")
        self.sets = {k: _expr(v, index, f"set.{k}") for k, v in (raw.get("set") or {}).items()}

        self.raw_move_to = raw.get("move_to")
        self.directions = raw.get("directions")
        self.range = raw.get("range", "neighbors")
        self.choose = raw.get("choose", "random")
        self.leave = _expr(raw.get("leave"), index, "leave")
        spawn = raw.get("spawn")
        self.raw_spawn = spawn

        if not sequential and (self.raw_move_to is not None or spawn is not None):
            raise ValueError(
                f"Regula #{index}: 'move_to'/'spawn' necesită \"update\": \"sequential\"."
            )
        if self.raw_move_to is None and (self.leave or self.directions):
            raise ValueError(f"Regula #{index}: 'leave'/'directions' au sens doar împreună cu 'move_to'.")
        if self.range not in ("neighbors", "any"):
            raise ValueError(f"Regula #{index}: range invalid '{self.range}' (neighbors | any).")
        if self.choose not in ("random", "first"):
            raise ValueError(f"Regula #{index}: choose invalid '{self.choose}' (random | first).")
        if self.directions is not None:
            for d in self.directions:
                if d not in DIRECTIONS:
                    raise ValueError(f"Regula #{index}: direcție necunoscută '{d}'. Valide: {list(DIRECTIONS)}")
        if spawn is not None and (not isinstance(spawn, dict) or "state" not in spawn or "on" not in spawn):
            raise ValueError(f"Regula #{index}: 'spawn' trebuie să fie {{\"state\": ..., \"on\": ...}}.")
        if (self.become is None and not self.sets and self.raw_move_to is None and spawn is None):
            raise ValueError(f"Regula #{index}: lipsește acțiunea (become / set / move_to / spawn).")

        # Completate la bind()
        self.states: frozenset[int] | None = None
        self.move_to: frozenset[int] | None = None
        self.spawn_state: int | None = None
        self.spawn_on: frozenset[int] | None = None

    def expressions(self) -> list[Expression]:
        exprs = [e for e in (self.cond, self.prob, self.become, self.leave) if e is not None]
        return exprs + list(self.sets.values())


def _expr(value, index: int, field: str) -> Expression | None:
    if value is None:
        return None
    try:
        return Expression(value)
    except ExpressionError as exc:
        raise ValueError(f"Regula #{index}, câmpul '{field}': {exc}") from None


class _Bound:
    """Regulile legate de o AutomatonDefinition concretă (nume de stări -> id)."""

    def __init__(self, rule: "GeneralRule", definition):
        self.definition = definition
        self.num_states = len(definition.cell_types)

        names: dict[str, int] = {}
        for ct in definition.cell_types:
            for key in (ct.name, ct.name.upper()):
                if key.isidentifier() and not key.startswith("_"):
                    names[key] = ct.state_id
        self.state_names = names

        nh = rule.neighborhood or getattr(definition, "neighborhood_type", "MOORE")
        if isinstance(nh, str):
            if nh not in NEIGHBORHOODS:
                raise ValueError(f"Vecinătate necunoscută '{nh}'. Valide: {list(NEIGHBORHOODS)} sau listă de direcții.")
            nh = NEIGHBORHOODS[nh]
        self.offsets = [DIRECTIONS[d] for d in nh]

        # Valorile implicite ale atributelor pentru fiecare stare
        self.attr_defaults: dict[str, dict[int, object]] = {}
        for attr, spec in rule.attributes.items():
            if not isinstance(spec, dict):
                spec = {"default": spec}
            per_state = {}
            default = spec.get("default", 0)
            for key, val in spec.items():
                if key == "default":
                    continue
                per_state[self.resolve_state(key, f"attributes.{attr}")] = val
            self.attr_defaults[attr] = {"__default__": default, **per_state}

        # Contextul static, comun tuturor celulelor
        self.base: dict = {"__builtins__": {}}
        self.base.update(_SAFE_FUNCS)
        self.base.update(self.state_names)
        self.base.update(rule.constants)
        self.base["num_states"] = self.num_states
        self.base["rand"] = rule._rng_random
        self.base["width"] = None
        self.base["height"] = None

        allowed = set(self.base) | _DYNAMIC_NAMES | set(rule.attributes)
        for r in rule.rules:
            for e in r.expressions():
                missing = e.names - allowed
                if missing:
                    raise ValueError(
                        f"Regula #{r.index}: nume necunoscut(e) {sorted(missing)} în '{e.source}'. "
                        f"Stări disponibile: {sorted(k for k in self.state_names if k.isupper())}"
                    )
            r.states = self.resolve_states(r.raw_states, r.index, "state")
            for key in r.sets:
                if key != "age" and key not in rule.attributes:
                    raise ValueError(f"Regula #{r.index}: 'set' pe atributul nedeclarat '{key}'.")
            if r.raw_move_to is not None:
                r.move_to = self.resolve_states(r.raw_move_to, r.index, "move_to")
            if r.raw_spawn is not None:
                r.spawn_state = self.resolve_state(r.raw_spawn["state"], f"regula #{r.index} spawn.state")
                r.spawn_on = self.resolve_states(r.raw_spawn["on"], r.index, "spawn.on")

    def resolve_state(self, ref, where: str) -> int:
        if isinstance(ref, bool):
            raise ValueError(f"{where}: referință de stare invalidă {ref!r}.")
        if isinstance(ref, int):
            if self.definition.value_mode == "discrete" and self.num_states and not (0 <= ref < self.num_states):
                raise ValueError(f"{where}: starea {ref} nu există (0..{self.num_states - 1}).")
            return ref
        if isinstance(ref, str):
            if ref in self.state_names:
                return self.state_names[ref]
            try:
                return self.definition.get_state_id_by_name(ref)
            except ValueError as exc:
                raise ValueError(f"{where}: {exc}") from None
        raise ValueError(f"{where}: referință de stare invalidă {ref!r}.")

    def resolve_states(self, ref, index: int, field: str) -> frozenset[int] | None:
        if ref == "*" or ref is None:
            return None
        refs = ref if isinstance(ref, (list, tuple)) else [ref]
        return frozenset(self.resolve_state(x, f"Regula #{index}, '{field}'") for x in refs)

    def default_attrs(self, state) -> dict:
        return {
            attr: d.get(state, d["__default__"]) for attr, d in self.attr_defaults.items()
        }


# ==========================================================================
# Regula generală
# ==========================================================================

class GeneralRule(TransitionRule):
    """
    O singură regulă, configurabilă, care poate exprima orice automat din proiect:
    Rule 30, Brian's Brain, Cyclic, Langton's Ant, Forest Fire, Sandpile, Traffic,
    Predator-Prey, Epidemic, Schelling, Voter, Crystal, Difuzie, Falling Sand, Ecosistem.
    """

    def __init__(self, spec: dict, name: str = "General Rule", rule_id: int | None = None):
        super().__init__(name=name, rule_id=rule_id)
        if not isinstance(spec, dict):
            raise ValueError("Specificația regulii generale trebuie să fie un dict.")
        unknown = set(spec) - _SPEC_KEYS
        if unknown:
            raise ValueError(f"Câmpuri necunoscute în specificația regulii: {sorted(unknown)}")

        self.spec = spec
        self.update = spec.get("update", "synchronous")
        if self.update not in ("synchronous", "sequential"):
            raise ValueError(f"update invalid '{self.update}' (synchronous | sequential).")
        self.order = spec.get("order", "row_major")
        if self.order not in ("row_major", "bottom_up", "random"):
            raise ValueError(f"order invalid '{self.order}' (row_major | bottom_up | random).")
        self.neighborhood = spec.get("neighborhood")
        self.constants: dict = dict(spec.get("constants") or {})
        for k in self.constants:
            if not str(k).isidentifier() or str(k).startswith("_"):
                raise ValueError(f"Numele de constantă '{k}' nu este valid.")
        self.attributes: dict = dict(spec.get("attributes") or {})
        if "age" in self.attributes:
            raise ValueError("'age' este un atribut implicit și nu trebuie declarat.")

        raw_rules = list(spec.get("rules") or [])
        if "wolfram" in spec:
            code = spec["wolfram"]
            if not isinstance(code, int) or not (0 <= code <= 255):
                raise ValueError("'wolfram' trebuie să fie un întreg între 0 și 255.")
            raw_rules.append({"become": f"wolfram({code})"})
        if not raw_rules:
            raise ValueError("Specificația trebuie să conțină cel puțin o regulă ('rules' sau 'wolfram').")

        sequential = self.update == "sequential"
        self.rules = [_Rule(i + 1, r, sequential) for i, r in enumerate(raw_rules)]

        all_names = set()
        for r in self.rules:
            for e in r.expressions():
                all_names |= e.names
        self.uses_age = "age" in all_names or any("age" in r.sets for r in self.rules)

        self._rng = random.Random(0)
        self._bound_cache: dict[int, _Bound] = {}

    # ------------------------------------------------------------------
    # Validare / legare la definiție
    # ------------------------------------------------------------------

    def _rng_random(self) -> float:
        return self._rng.random()

    def bind(self, definition) -> _Bound:
        key = id(definition)
        bound = self._bound_cache.get(key)
        if bound is None or bound.definition is not definition:
            bound = _Bound(self, definition)
            self._bound_cache[key] = bound
        return bound

    def validate(self, definition) -> bool:
        """Verifică regulile contra definiției (stări, nume). Ridică ValueError la erori."""
        self.bind(definition)
        return True

    # ------------------------------------------------------------------
    # Hook-uri pentru SimulationEngine
    # ------------------------------------------------------------------

    def reset(self, seed: int) -> None:
        self._rng.seed(seed)

    def initialize_grid(self, grid, definition) -> None:
        self._ensure_layers(grid, self.bind(definition))

    def _ensure_layers(self, grid, bound: _Bound) -> None:
        if self.uses_age and "age" not in grid.layers:
            grid.layers["age"] = [[0] * grid.width for _ in range(grid.height)]
        for attr in self.attributes:
            if attr not in grid.layers:
                grid.layers[attr] = [
                    [bound.default_attrs(grid.cells[r][c])[attr] for c in range(grid.width)]
                    for r in range(grid.height)
                ]

    # ------------------------------------------------------------------
    # Context de evaluare pentru o celulă
    # ------------------------------------------------------------------

    def _wrap(self, grid, r: int, c: int) -> tuple[int, int] | None:
        """Poziția efectivă (cu WRAP) sau None dacă e în afara hărții (FIXED)."""
        if 0 <= r < grid.height and 0 <= c < grid.width:
            return r, c
        if grid.boundary_type == "WRAP":
            return r % grid.height, c % grid.width
        return None

    def _context(self, grid, r: int, c: int, bound: _Bound) -> dict:
        value = grid.cells[r][c]
        nbs = []
        for dr, dc in bound.offsets:
            pos = self._wrap(grid, r + dr, c + dc)
            if pos is not None:  # în modul FIXED, celulele din afara hărții nu sunt vecini
                nbs.append(grid.cells[pos[0]][pos[1]])
        nbs = tuple(nbs)

        def nb(direction: str):
            if direction not in DIRECTIONS:
                raise ExpressionError(f"Direcție necunoscută '{direction}'. Valide: {list(DIRECTIONS)}")
            dr, dc = DIRECTIONS[direction]
            return grid.get_cell(r + dr, c + dc)

        def wolfram(code: int) -> int:
            return (int(code) >> (4 * nb("W") + 2 * value + nb("E"))) & 1

        ctx = bound.base.copy()
        ctx.update(
            cell=value, state=value, neighbors=nbs, n=len(nbs),
            next_state=(value + 1) % bound.num_states if bound.num_states else value + 1,
            gen=grid.generation_index, row=r, col=c, width=grid.width, height=grid.height,
            count=lambda *s: sum(1 for x in nbs if x in s),
            count_not=lambda *s: sum(1 for x in nbs if x not in s),
            nb=nb, neighbor=nb, wolfram=wolfram, target=None,
        )
        for name, layer in grid.layers.items():
            ctx[name] = layer[r][c]
        if self.uses_age and "age" not in grid.layers:
            ctx["age"] = 0
        return ctx

    def _match(self, rule: _Rule, value, ctx_factory) -> dict | None:
        """Returnează contextul dacă regula se aplică, altfel None."""
        if rule.states is not None and value not in rule.states:
            return None
        ctx = ctx_factory()
        if rule.cond is not None and not rule.cond.evaluate(ctx):
            return None
        if rule.prob is not None:
            p = float(rule.prob.evaluate(ctx))
            if self._rng.random() >= p:
                return None
        return ctx

    # ------------------------------------------------------------------
    # Aplicare pe o singură celulă (actualizare sincronă)
    # ------------------------------------------------------------------

    def apply(self, grid, row: int, col: int, definition) -> int:
        if self.update != "synchronous":
            raise RuntimeError("Regulile secvențiale (cu mișcare) se aplică pe toată grila: compute_next().")
        bound = self.bind(definition)
        new_value, _ = self._sync_cell(grid, row, col, bound)
        return new_value

    def _sync_cell(self, grid, r: int, c: int, bound: _Bound):
        value = grid.cells[r][c]
        cache: dict = {}

        def factory():
            if "ctx" not in cache:
                cache["ctx"] = self._context(grid, r, c, bound)
            return cache["ctx"]

        for rule in self.rules:
            ctx = self._match(rule, value, factory)
            if ctx is None:
                continue
            new_value = rule.become.evaluate(ctx) if rule.become is not None else value
            updates = {k: e.evaluate(ctx) for k, e in rule.sets.items()}
            return new_value, updates
        return value, None

    # ------------------------------------------------------------------
    # Calculul generației următoare
    # ------------------------------------------------------------------

    def compute_next(self, grid, definition):
        bound = self.bind(definition)
        self._ensure_layers(grid, bound)
        if self.update == "synchronous":
            return self._step_synchronous(grid, bound)
        return self._step_sequential(grid, bound)

    def _step_synchronous(self, grid, bound: _Bound):
        new = grid.clone_for_next_generation()
        for r in range(grid.height):
            for c in range(grid.width):
                old_value = grid.cells[r][c]
                new_value, updates = self._sync_cell(grid, r, c, bound)
                new.cells[r][c] = new_value
                if not new.layers:
                    continue
                if new_value != old_value:
                    self._write_attrs(new, r, c, bound.default_attrs(new_value), age=0)
                elif "age" in new.layers:
                    new.layers["age"][r][c] = grid.layers["age"][r][c] + 1
                if updates:
                    self._write_attrs(new, r, c, updates)
        return new

    def _write_attrs(self, grid, r: int, c: int, values: dict, age=None) -> None:
        for k, v in values.items():
            if k in grid.layers:
                grid.layers[k][r][c] = v
        if age is not None and "age" in grid.layers:
            grid.layers["age"][r][c] = age

    def _read_attrs(self, grid, r: int, c: int) -> dict:
        return {k: layer[r][c] for k, layer in grid.layers.items()}

    def _positions(self, grid) -> list[tuple[int, int]]:
        pos = [(r, c) for r in range(grid.height) for c in range(grid.width)]
        if self.order == "bottom_up":
            pos = [(r, c) for r in range(grid.height - 1, -1, -1) for c in range(grid.width)]
        elif self.order == "random":
            self._rng.shuffle(pos)
        return pos

    def _targets(self, grid, r: int, c: int, rule: _Rule, bound: _Bound) -> list[tuple[int, int]]:
        if rule.range == "any":
            cands = [(rr, cc) for rr in range(grid.height) for cc in range(grid.width)]
        else:
            offsets = [DIRECTIONS[d] for d in rule.directions] if rule.directions else bound.offsets
            cands = []
            for dr, dc in offsets:
                pos = self._wrap(grid, r + dr, c + dc)
                if pos is not None:
                    cands.append(pos)
        return [p for p in cands if p != (r, c) and grid.cells[p[0]][p[1]] in rule.move_to]

    def _step_sequential(self, grid, bound: _Bound):
        """
        Actualizare secvențială: agenții acționează pe rând pe o copie a lumii,
        deci nu există conflicte (doi agenți nu pot ocupa aceeași celulă).
        Fiecare celulă acționează cel mult o dată pe generație.
        """
        new = grid.clone_for_next_generation()
        if "age" in new.layers:
            new.layers["age"] = [[a + 1 for a in row] for row in new.layers["age"]]
        done = [[False] * grid.width for _ in range(grid.height)]

        for r, c in self._positions(new):
            if done[r][c]:
                continue
            value = new.cells[r][c]
            for rule in self.rules:
                ctx = self._match(rule, value, lambda: self._context(new, r, c, bound))
                if ctx is None:
                    continue
                if self._perform(new, r, c, value, rule, ctx, bound, done):
                    break
        return new

    def _perform(self, new, r, c, value, rule: _Rule, ctx, bound: _Bound, done) -> bool:
        """Execută acțiunea regulii. Returnează False dacă nu a fost posibilă (ex. nicio țintă)."""
        updates = {k: e.evaluate(ctx) for k, e in rule.sets.items()}
        new_value = rule.become.evaluate(ctx) if rule.become is not None else value

        if rule.move_to is not None:
            targets = self._targets(new, r, c, rule, bound)
            if not targets:
                return False
            tr, tc = targets[0] if rule.choose == "first" else self._rng.choice(targets)
            target_value = new.cells[tr][tc]
            target_attrs = self._read_attrs(new, tr, tc)
            mover_attrs = self._read_attrs(new, r, c)

            if rule.leave is not None:
                ctx["target"] = target_value
                leave_value = rule.leave.evaluate(ctx)
            else:
                leave_value = 0

            # Agentul se mută în țintă, cu atributele lui
            new.cells[tr][tc] = new_value
            self._write_attrs(new, tr, tc, mover_attrs)
            if new_value != value:
                self._write_attrs(new, tr, tc, bound.default_attrs(new_value), age=0)
            self._write_attrs(new, tr, tc, updates)

            # În urmă rămâne `leave` (gol, un pui, sau celula țintă — schimb de locuri)
            new.cells[r][c] = leave_value
            if leave_value == target_value and rule.leave is not None:
                self._write_attrs(new, r, c, target_attrs)
            else:
                self._write_attrs(new, r, c, bound.default_attrs(leave_value), age=0)
            done[tr][tc] = True
            done[r][c] = True
            return True

        if rule.spawn_state is not None:
            spots = [
                (rr, cc) for rr in range(new.height) for cc in range(new.width)
                if new.cells[rr][cc] in rule.spawn_on and (rr, cc) != (r, c)
            ]
            if not spots:
                return False
            sr, sc = self._rng.choice(spots)
            new.cells[sr][sc] = rule.spawn_state
            self._write_attrs(new, sr, sc, bound.default_attrs(rule.spawn_state), age=0)
            done[sr][sc] = True

        new.cells[r][c] = new_value
        if new_value != value:
            self._write_attrs(new, r, c, bound.default_attrs(new_value), age=0)
        self._write_attrs(new, r, c, updates)
        done[r][c] = True
        return True

    def __repr__(self) -> str:
        return (f"GeneralRule(rule_id={self.rule_id}, name='{self.name}', "
                f"update='{self.update}', rules={len(self.rules)})")
