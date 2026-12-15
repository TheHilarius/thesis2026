"""
05c_cnn_models.py
Simplest 1D-CNN for fixed-29 window embeddings. Mirrors MODEL_REGISTRY
style in config.py (display_name + params dict).

Input convention: (N, D, L=29) float32. Naive GAP over all 29 slots.
"""

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover - import-time hint only
    raise ImportError("torch required: use env_esmc_server or GPU env")

CNN_REGISTRY = {
    "cnn_simple": {
        "display_name": "Simple CNN (1x Conv k=3 + GAP)",
        "params": {"channels": 32, "kernel": 3},
    },
    "cnn_simple_k5": {
        "display_name": "Simple CNN (1x Conv k=5 + GAP)",
        "params": {"channels": 32, "kernel": 5},
    },
    "cnn_simple_k7": {
        "display_name": "Simple CNN (1x Conv k=7 + GAP)",
        "params": {"channels": 32, "kernel": 7},
    },
    "cnn_simple_k9": {
        "display_name": "Simple CNN (1x Conv k=9 + GAP)",
        "params": {"channels": 32, "kernel": 9},
    },
    "cnn_simple_k11": {
        "display_name": "Simple CNN (1x Conv k=11 + GAP)",
        "params": {"channels": 32, "kernel": 11},
    },
    "cnn_simple_k13": {
        "display_name": "Simple CNN (1x Conv k=13 + GAP)",
        "params": {"channels": 32, "kernel": 13},
    },
    "cnn_simple_k15": {
        "display_name": "Simple CNN (1x Conv k=15 + GAP)",
        "params": {"channels": 32, "kernel": 15},
    },
    "cnn_simple_k17": {
        "display_name": "Simple CNN (1x Conv k=17 + GAP)",
        "params": {"channels": 32, "kernel": 17},
    },
    "cnn_simple_k19": {
        "display_name": "Simple CNN (1x Conv k=19 + GAP)",
        "params": {"channels": 32, "kernel": 19},
    },
    "cnn_simple_k21": {
        "display_name": "Simple CNN (1x Conv k=21 + GAP)",
        "params": {"channels": 32, "kernel": 21},
    },
    "cnn_simple_k23": {
        "display_name": "Simple CNN (1x Conv k=23 + GAP)",
        "params": {"channels": 32, "kernel": 23},
    },
    "cnn_simple_k25": {
        "display_name": "Simple CNN (1x Conv k=25 + GAP)",
        "params": {"channels": 32, "kernel": 25},
    },
    "cnn_simple_k27": {
        "display_name": "Simple CNN (1x Conv k=27 + GAP)",
        "params": {"channels": 32, "kernel": 27},
    },
    "cnn_simple_k29": {
        "display_name": "Simple CNN (1x Conv k=29 + GAP)",
        "params": {"channels": 32, "kernel": 29},
    },
    "cnn_2layer": {
        "display_name": "CNN 2-layer (2x Conv k=3 + GAP, receptive field 5)",
        "params": {"channels": 32, "kernel": 3},
    },
    "cnn_2layer_k17_k3": {
        "display_name": "CNN 2-layer (k1=17 + k2=3 + GAP)",
        "params": {"channels": 32, "kernel1": 17, "kernel2": 3},
    },
    "cnn_2layer_k17_k5": {
        "display_name": "CNN 2-layer (k1=17 + k2=5 + GAP)",
        "params": {"channels": 32, "kernel1": 17, "kernel2": 5},
    },
    "cnn_2layer_k17_k7": {
        "display_name": "CNN 2-layer (k1=17 + k2=7 + GAP)",
        "params": {"channels": 32, "kernel1": 17, "kernel2": 7},
    },
    "cnn_2layer_k17_k9": {
        "display_name": "CNN 2-layer (k1=17 + k2=9 + GAP)",
        "params": {"channels": 32, "kernel1": 17, "kernel2": 9},
    },
    "cnn_2layer_k17_k11": {
        "display_name": "CNN 2-layer (k1=17 + k2=11 + GAP)",
        "params": {"channels": 32, "kernel1": 17, "kernel2": 11},
    },
    "cnn_2layer_k17_k13": {
        "display_name": "CNN 2-layer (k1=17 + k2=13 + GAP)",
        "params": {"channels": 32, "kernel1": 17, "kernel2": 13},
    },
    "cnn_2layer_k17_k15": {
        "display_name": "CNN 2-layer (k1=17 + k2=15 + GAP)",
        "params": {"channels": 32, "kernel1": 17, "kernel2": 15},
    },
    "cnn_2layer_k17_k17": {
        "display_name": "CNN 2-layer (k1=17 + k2=17 + GAP)",
        "params": {"channels": 32, "kernel1": 17, "kernel2": 17},
    },
    "cnn_2layer_k17_k19": {
        "display_name": "CNN 2-layer (k1=17 + k2=19 + GAP)",
        "params": {"channels": 32, "kernel1": 17, "kernel2": 19},
    },
    "cnn_2layer_k19_k3": {
        "display_name": "CNN 2-layer (k1=19 + k2=3 + GAP)",
        "params": {"channels": 32, "kernel1": 19, "kernel2": 3},
    },
    "cnn_2layer_k19_k5": {
        "display_name": "CNN 2-layer (k1=19 + k2=5 + GAP)",
        "params": {"channels": 32, "kernel1": 19, "kernel2": 5},
    },
    "cnn_2layer_k19_k7": {
        "display_name": "CNN 2-layer (k1=19 + k2=7 + GAP)",
        "params": {"channels": 32, "kernel1": 19, "kernel2": 7},
    },
    "cnn_2layer_k19_k9": {
        "display_name": "CNN 2-layer (k1=19 + k2=9 + GAP)",
        "params": {"channels": 32, "kernel1": 19, "kernel2": 9},
    },
    "cnn_2layer_k19_k11": {
        "display_name": "CNN 2-layer (k1=19 + k2=11 + GAP)",
        "params": {"channels": 32, "kernel1": 19, "kernel2": 11},
    },
    "cnn_2layer_k19_k13": {
        "display_name": "CNN 2-layer (k1=19 + k2=13 + GAP)",
        "params": {"channels": 32, "kernel1": 19, "kernel2": 13},
    },
    "cnn_2layer_k19_k15": {
        "display_name": "CNN 2-layer (k1=19 + k2=15 + GAP)",
        "params": {"channels": 32, "kernel1": 19, "kernel2": 15},
    },
    "cnn_2layer_k19_k17": {
        "display_name": "CNN 2-layer (k1=19 + k2=17 + GAP)",
        "params": {"channels": 32, "kernel1": 19, "kernel2": 17},
    },
    "cnn_2layer_k19_k19": {
        "display_name": "CNN 2-layer (k1=19 + k2=19 + GAP)",
        "params": {"channels": 32, "kernel1": 19, "kernel2": 19},
    },
}

DEFAULT_CNN_MODEL = "cnn_simple"


def get_cnn_config(model_key):
    if model_key not in CNN_REGISTRY:
        valid = ", ".join(sorted(CNN_REGISTRY.keys()))
        raise KeyError(f"Unknown CNN model '{model_key}'. Valid: {valid}")
    return CNN_REGISTRY[model_key]


def _validate_pool(pool):
    if pool not in ("mean", "max", "meanmax", "attention"):
        raise ValueError(f"Unknown pool {pool!r} "
                         "(expected mean/max/meanmax/attention)")


def _pooled_dim(pool, channels):
    """Feature dim after pooling (meanmax concatenates mean and max)."""
    return 2 * channels if pool == "meanmax" else channels


def _make_attn(pool, channels):
    """Attention score head; zero-init so training starts at uniform
    slot weighting (softmax of all-zero scores == mean pooling)."""
    if pool != "attention":
        return None
    attn = nn.Linear(channels, 1)
    nn.init.zeros_(attn.weight)
    nn.init.zeros_(attn.bias)
    return attn


def _pool_features(h, pool, attn=None):
    """Pool the post-ReLU map (N, C, L) -> (N, C) or (N, 2C).

    mean: naive GAP over all slots (filler stays in the average); max:
    per-channel max; meanmax: both concatenated; attention: learned
    per-slot scores -> softmax over L -> weighted sum.
    """
    if pool == "mean":
        return h.mean(-1)
    if pool == "max":
        return h.max(-1).values
    if pool == "meanmax":
        return torch.cat([h.mean(-1), h.max(-1).values], dim=-1)
    if pool == "attention":
        a = torch.softmax(attn(h.transpose(1, 2)), dim=1)  # (N, L, 1)
        return (h * a.transpose(1, 2)).sum(-1)             # (N, C)
    raise ValueError(f"Unknown pool {pool!r}")


class SimpleCNN(nn.Module):
    """One Conv1d over L=29 + ReLU + naive mean + linear.

    Per peptide: 29 D-vectors in, 1 logit out. Kernel k=3 looks at
    3 neighbour slots at a time, same weights everywhere.

    Naive GAP: plain mean over all 29 slots, no pad mask. The filler
    (padtoken / BOS-EOS vectors) stays in the average. Justified
    because only ~3.5% rows have any pads, and a masked vs naive
    comparison showed identical performance.

    Optional dropout (default 0.0 = off) on the post-ReLU feature map
    BEFORE pooling, mirroring TwoLayerCNN's placement:
    relu(conv) -> dropout -> pool -> fc.

    Pooling variants over the post-ReLU map (N, C, L) via the `pool`
    ctor param (default "mean" = naive GAP, exact old behavior):
      mean      -> h.mean(-1)          (fc input C)
      max       -> h.max(-1).values    (fc input C)
      meanmax   -> cat[mean, max]      (fc input 2C)
      attention -> learned nn.Linear(C, 1) slot scores, softmax over L,
                   weighted sum (fc input C; scores zero-init so the
                   first step is exactly uniform weighting == mean)
    """

    def __init__(self, in_channels, channels=32, kernel=3, dropout=0.0,
                 pool="mean"):
        super().__init__()
        _validate_pool(pool)
        self.pool = pool
        self.conv = nn.Conv1d(in_channels, channels, kernel,
                              padding=kernel // 2)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.attn = _make_attn(pool, channels)
        self.fc = nn.Linear(_pooled_dim(pool, channels), 1)

    def forward(self, x):
        # x: (N, D, L)
        h = self.relu(self.conv(x))  # (N, C, L)
        h = self.dropout(h)  # identity when p=0 (default)
        h = _pool_features(h, self.pool, self.attn)  # (N, C) / (N, 2C)
        return self.fc(h).squeeze(-1)


class TwoLayerCNN(nn.Module):
    """2x Conv1d (k1 then k2) + ReLU, then pooled head + linear.

    Same pooling machinery as SimpleCNN (pool="mean" = naive GAP,
    the unchanged default). Layer 2 can compare a
    peptide trigram against flanking trigrams; still translation
    equivariant, so no explicit peptide-vs-context position signal.

    Per-layer widths: channels (conv1) and channels2 (conv2); the GAP +
    linear head reads channels2 features. channels2=None keeps the
    legacy single-width behavior (both convs share `channels`), so all
    existing registry entries are unchanged.
    """

    def __init__(self, in_channels, channels=32, channels2=None, kernel1=17,
                 kernel2=17, dropout=0.0, pool="mean"):
        super().__init__()
        if channels2 is None:
            channels2 = channels  # backward compat: one width for both convs
        _validate_pool(pool)
        self.pool = pool
        pad1, pad2 = kernel1 // 2, kernel2 // 2
        self.conv1 = nn.Conv1d(in_channels, channels, kernel1, padding=pad1)
        self.conv2 = nn.Conv1d(channels, channels2, kernel2, padding=pad2)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.attn = _make_attn(pool, channels2)
        self.fc = nn.Linear(_pooled_dim(pool, channels2), 1)

    def forward(self, x):
        h = self.relu(self.conv1(x))
        h = self.dropout(h)
        h = self.relu(self.conv2(h))
        h = _pool_features(h, self.pool, self.attn)
        return self.fc(h).squeeze(-1)


def build_cnn(model_key, in_channels, window=29, channels_override=None,
              dropout_override=None, pool_override=None):
    """Build by registry key; channels_override beats registry C.

    channels_override: single int (both convs same width, legacy channel
    sweep) or a (C1, C2) pair for per-layer 2-layer sweeps; the pair also
    beats any registry channels2. An optional registry "channels2" param
    key is honored when no override is given (absent -> legacy shared width).

    dropout_override beats the registry "dropout" param in BOTH branches
    (absent/None -> registry value or default 0.0). It must flow through
    here explicitly: a params-only merge silently trains the default.

    pool_override beats the registry "pool" param in BOTH branches
    (absent/None -> registry value or default "mean"). Same rule: the
    override must flow through here explicitly, not just the params dict.
    """
    cfg = get_cnn_config(model_key)["params"]
    pair = isinstance(channels_override, (tuple, list)) and len(channels_override) == 2
    if pair:
        c1, c2 = int(channels_override[0]), int(channels_override[1])
    elif channels_override is not None:
        c1 = c2 = int(channels_override)
    else:
        c1 = cfg["channels"]
        c2 = cfg.get("channels2")  # absent -> None -> conv2 falls back to c1
    pool = cfg.get("pool", "mean")
    if pool_override is not None:
        pool = pool_override
    if model_key.startswith("cnn_2layer"):
        kernel1 = cfg.get("kernel1", cfg.get("kernel", 17))
        kernel2 = cfg.get("kernel2", cfg.get("kernel", 17))
        dropout = cfg.get("dropout", 0.0)
        if dropout_override is not None:
            dropout = float(dropout_override)
        return TwoLayerCNN(in_channels, channels=c1, channels2=c2,
                           kernel1=kernel1, kernel2=kernel2, dropout=dropout,
                           pool=pool)
    if pair:
        raise ValueError(f"--channels pair requires a cnn_2layer model, got {model_key!r}")
    return SimpleCNN(in_channels, c1, cfg["kernel"],
                     dropout=(cfg.get("dropout", 0.0) if dropout_override is None
                              else float(dropout_override)),
                     pool=pool)
