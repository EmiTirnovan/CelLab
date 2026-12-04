from cellab.rules.general_rule import GeneralRule

# Stări: 0 = OFF, 1 = FIRING, 2 = DYING (id-uri numerice, ca să funcționeze
# indiferent de numele date tipurilor de celule în AutomatonDefinition)
BRIANS_BRAIN_SPEC = {
    "neighborhood": "MOORE",
    "rules": [
        {"state": 1, "become": 2},                          # FIRING -> DYING
        {"state": 2, "become": 0},                          # DYING  -> OFF
        {"state": 0, "if": "count(1) == 2", "become": 1},   # OFF -> FIRING dacă exact 2 vecini FIRING
    ],
}


class BriansBrainRule(GeneralRule):
    def __init__(self, rule_id: int | None = None):
        super().__init__(BRIANS_BRAIN_SPEC, name="Brian's Brain", rule_id=rule_id)
