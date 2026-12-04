from cellab.rules.general_rule import GeneralRule

# Rule 30 exprimat prin regula generală: noua stare = bitul (4*stânga + 2*centru + dreapta)
# din codul Wolfram 30 (00011110 în binar). Echivalent cu tabelul:
#   111->0 110->0 101->0 100->1 011->1 010->1 001->1 000->0
RULE30_SPEC = {
    "neighborhood": "ELEMENTARY_1D",
    "wolfram": 30,
}


class Rule30(GeneralRule):
    def __init__(self, rule_id: int | None = None):
        super().__init__(RULE30_SPEC, name="Rule 30", rule_id=rule_id)
