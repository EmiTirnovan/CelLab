"""
Modele PyTorch care prezic generația următoare a unui automat celular.

Intrare : grila la pasul T, shape (B, H*W) cu id-urile stărilor (0 .. num_states-1)
Ieșire  : logits shape (B, num_states, H, W) -> softmax pe dimensiunea 1 = probabilitățile
          stărilor pentru FIECARE celulă (câte num_states "neuroni finali" per celulă).

Același cod servește toate jocurile; diferă doar:
  * num_states - câte stări are jocul (Forest Fire 3, Brian's Brain 3, Langton's Ant 10)
  * boundary   - "FIXED" (în afara hărții nu e nimic) sau "WRAP" (harta e un tor:
                 marginea din dreapta e vecină cu cea din stânga, sus cu jos)

Două variante:
  * ForestFireMLP : 5 straturi complet conectate. Vede toată harta deodată, deci
                    marginile WRAP le învață din date, fără nimic special.
  * ForestFireCNN : 5 straturi convoluționale; primul vede vecinătatea 3x3.
                    Pentru WRAP folosește padding circular (exact ca harta toroidală).
(Numele claselor au rămas "ForestFire..." ca să se încarce salvările existente.)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_STATES = 3  # implicit (Forest Fire), pentru salvările vechi fără "num_states"


def one_hot_grid(x: torch.Tensor, height: int, width: int, num_states: int = NUM_STATES) -> torch.Tensor:
    """(B, H*W) întregi -> (B, num_states, H, W) float one-hot."""
    x = x.long().view(-1, height, width)
    return F.one_hot(x, num_states).permute(0, 3, 1, 2).float()


class ForestFireMLP(nn.Module):
    def __init__(self, height: int = 8, width: int = 8, hidden: int = 512,
                 num_layers: int = 5, dropout: float = 0.0, num_states: int = NUM_STATES):
        super().__init__()
        self.height, self.width, self.num_states = height, width, num_states
        cells = height * width
        in_dim = out_dim = cells * num_states

        layers = []
        dim = in_dim
        for _ in range(num_layers - 1):  # num_layers-1 straturi ascunse + 1 strat de ieșire
            layers += [nn.Linear(dim, hidden), nn.LayerNorm(hidden), nn.GELU()]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            dim = hidden
        layers.append(nn.Linear(dim, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        h = one_hot_grid(x, self.height, self.width, self.num_states).flatten(1)
        out = self.net(h)
        # (B, H, W, S) -> (B, S, H, W) ca să meargă direct în CrossEntropyLoss
        return out.view(b, self.height, self.width, self.num_states).permute(0, 3, 1, 2)


class ForestFireCNN(nn.Module):
    def __init__(self, height: int = 8, width: int = 8, channels: int = 64,
                 num_layers: int = 5, dropout: float = 0.0, num_states: int = NUM_STATES,
                 boundary: str = "FIXED"):
        super().__init__()
        self.height, self.width, self.num_states = height, width, num_states
        # Primul strat vede vecinătatea 3x3:
        #   FIXED -> padding cu zero: în afara hărții nu e nicio stare
        #   WRAP  -> padding circular: vecinul de dincolo de margine e celula de pe partea opusă
        pad_mode = "circular" if boundary == "WRAP" else "zeros"
        layers = [nn.Conv2d(num_states, channels, 3, padding=1, padding_mode=pad_mode), nn.GELU()]
        for _ in range(num_layers - 2):
            layers += [nn.Conv2d(channels, channels, 1), nn.GELU()]
            if dropout > 0:
                layers.append(nn.Dropout2d(dropout))
        layers.append(nn.Conv2d(channels, num_states, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = one_hot_grid(x, self.height, self.width, self.num_states)
        return self.net(x)                                            # (B, S, H, W)


def build_model(config: dict) -> nn.Module:
    kind = config["model"]
    kw = dict(height=config["height"], width=config["width"],
              num_layers=config["num_layers"], dropout=config["dropout"],
              num_states=config.get("num_states", NUM_STATES))
    if kind == "mlp":
        return ForestFireMLP(hidden=config["hidden"], **kw)
    if kind == "cnn":
        return ForestFireCNN(channels=config.get("cnn_channels", 64),
                             boundary=config.get("boundary", "FIXED"), **kw)
    raise ValueError(f"Model necunoscut: {kind} (mlp | cnn)")


@torch.no_grad()
def predict(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """(B, H*W) -> (B, H*W) starea prezisă (argmax după softmax)."""
    model.eval()
    logits = model(x)
    return logits.softmax(dim=1).argmax(dim=1).flatten(1)
