from cellab.rules.general_rule import GeneralRule

# Stări: 0 = EMPTY, 1 = TREE, 2 = FIRE (varianta deterministă)
FOREST_FIRE_SPEC = {
    "neighborhood": "MOORE",
    "rules": [
        {"state": 2, "become": 0},                          # FIRE -> EMPTY
        {"state": 1, "if": "count(2) >= 1", "become": 2},   # TREE -> FIRE dacă are un vecin FIRE
    ],                                                       # EMPTY -> EMPTY (implicit)
}


class ForestFireRule(GeneralRule):
    def __init__(self, rule_id: int | None = None):
        super().__init__(FOREST_FIRE_SPEC, name="Forest Fire", rule_id=rule_id)
