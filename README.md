CelLab/
├── cellab/
│   ├── __init__.py
│   ├── core/
│   │   ├── __init__.py
│   │   ├── id_generator.py
│   │   └── models.py
│   ├── world/          # (Director gol cu __init__.py - pregătit pentru Petru)
│   │   └── __init__.py
│   ├── rules/          # (Director gol cu __init__.py - pregătit pentru Daniel)
│   │   └── __init__.py
│   ├── engine/         # (Director gol cu __init__.py - pregătit pentru Daniel)
│   │   └── __init__.py
│   ├── storage/        # (Director gol cu __init__.py - pregătit pentru Cosmin)
│   │   └── __init__.py
│   └── presets/        # (Director gol cu __init__.py - pregătit pentru Cosmin)
│       └── __init__.py
├── tests/
│   ├── __init__.py
│   └── test_core_and_ids.py
├── saved_experiments/   # (Director pentru fișierele JSON salvate)
├── agent_interactions_log/ # (Pentru logul conversațiilor AI - cerință obligatorie)
└── main_l2_demo.py

---

## Regula generală (GeneralRule) — un singur mecanism pentru toate automatele

Toate automatele sunt descrise **declarativ**, în `configs/*.json`, și rulate de aceeași clasă:
`cellab/rules/general_rule.py`. Nu mai există cod Python specific fiecărui automat
(`Rule30`, `BriansBrainRule`, `ForestFireRule` sunt doar specificații predefinite ale regulii generale).

O regulă = o listă ordonată de reguli de forma
**„în starea S, DACĂ condiție [cu probabilitatea p], ATUNCI acțiune”**. Prima regulă care se potrivește câștigă;
altfel celula rămâne neschimbată.

```json
"rule": {
  "neighborhood": "MOORE",
  "rules": [
    { "state": "FIRE", "become": "EMPTY" },
    { "state": "TREE", "if": "count(FIRE) >= 1", "become": "FIRE" },
    { "state": "EMPTY", "probability": "p", "become": "TREE" }
  ],
  "constants": { "p": 0.05 }
}
```

| Câmp | Semnificație |
|---|---|
| `update` | `synchronous` (CA clasic) sau `sequential` (agenți care se mișcă, fără conflicte) |
| `neighborhood` | `MOORE`, `VON_NEUMANN`, `ELEMENTARY_1D` sau listă de direcții |
| `constants` | parametri folosiți în expresii (prag, probabilități...) |
| `attributes` | date per celulă (ex. `energy`), cu valori implicite per stare; `age` există automat |
| `wolfram` | scurtătură pentru automatele elementare 1D (ex. `30`) |
| `state` / `if` / `probability` | cui se aplică regula, condiția, probabilitatea (expresii) |
| `become` / `set` | noua stare / noile valori ale atributelor |
| `move_to`, `directions`, `range`, `choose`, `leave`, `spawn` | mișcare, mâncare, reproducere (doar `sequential`) |

În expresii: `cell`, `next_state`, `neighbors`, `n`, `age`, numele stărilor (`FIRE`, `TREE`...),
`count(S...)`, `count_not(S...)`, `nb('N'|'S'|'E'|'W'|'NE'|...)`, `rand()`, `sum`, `min`, `max`, `round`...
Expresiile sunt verificate (AST cu listă albă) — nu se poate executa cod arbitrar.

### Automate incluse (`configs/`)

Rule 30, Brian's Brain, Cyclic CA, Langton's Ant, Forest Fire (determinist + stocastic), Sandpile, Traffic,
Predator–Prey, Epidemic (determinist + probabilist), Schelling, Voter, Crystal Growth, Heat Diffusion,
Falling Sand, Artificial Ecosystem, plus Game of Life.

### Interfața grafică

```bash
python3 gui_app.py          # se deschide http://127.0.0.1:8765 în browser
```

Rulează local (server din biblioteca standard + pagină web), fără dependențe și fără apeluri externe.
- **Descriere**: alegi un automat din `configs/` sau scrii/editezi regula JSON; butonul *Validează* arată erorile clar.
- **Parametri**: dimensiuni, număr de generații, margini fixe/toroidale, seed, păstrarea generațiilor intermediare.
- **Stare inițială**: din configurație / aleatoare / o celulă în centru / goală, plus desenare cu mouse-ul pe hartă.
- **Vizualizare**: play/pauză, slider pe generații (← → Space), vedere spațiu-timp pentru automatele 1D, culori pentru valori numerice.
- **Analiză** (întrebările din enunț): starea după N generații, starea stabilă, ciclul (perioada), numărul de celule
  pe tip (bare + grafic în timp), căutarea unei configurații în toate generațiile.
- **Experimente**: salvare în `saved_experiments/` și redeschidere.

```bash
python3 main_l2_demo.py                         # rulează toate automatele
python3 main_l2_demo.py configs/langtons_ant.json
python3 -m unittest                             # toate testele
```
