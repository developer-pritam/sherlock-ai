"""The model: a small transformer, the same kind of network as the big chat models.

It reads up to `block` characters and gives every character it knows a score
for "this one comes next".
"""
import torch
import torch.nn as nn
from torch.nn import functional as F


class Attention(nn.Module):
    """Lets every position look back at the earlier characters and pick what matters."""

    def __init__(self, n_embd, n_head, dropout):
        super().__init__()
        self.n_head, self.dropout = n_head, dropout
        self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.out = nn.Linear(n_embd, n_embd)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in self.qkv(x).split(C, dim=2))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0)
        return self.out(y.transpose(1, 2).contiguous().view(B, T, C))


class Block(nn.Module):
    """One layer: look back (attention), then think about it (a small network)."""

    def __init__(self, n_embd, n_head, dropout):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(n_embd), nn.LayerNorm(n_embd)
        self.attn = Attention(n_embd, n_head, dropout)
        self.mlp = nn.Sequential(nn.Linear(n_embd, 4 * n_embd), nn.GELU(), nn.Linear(4 * n_embd, n_embd), nn.Dropout(dropout))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, chars, block=128, n_layer=6, n_embd=384, dropout=0.2):
        super().__init__()
        self.chars, self.block = chars, block
        self.stoi = {c: i for i, c in enumerate(chars)}          # character -> number
        self.config = {"block": block, "n_layer": n_layer, "n_embd": n_embd, "dropout": dropout}
        V = len(chars)
        self.tok, self.pos = nn.Embedding(V, n_embd), nn.Embedding(block, n_embd)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([Block(n_embd, n_embd // 64, dropout) for _ in range(n_layer)])
        self.ln = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, V, bias=False)

    def forward(self, idx, targets=None):
        T = idx.shape[1]
        x = self.drop(self.tok(idx) + self.pos(torch.arange(T, device=idx.device)))
        for b in self.blocks:
            x = b(x)
        logits = self.head(self.ln(x))                           # a score for every character, at every position
        loss = None if targets is None else F.cross_entropy(logits.view(-1, logits.shape[-1]), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def next_scores(self, text, temperature=0.8):
        """The chance the model gives each character of coming right after `text`."""
        self.eval()
        dev = self.head.weight.device
        idx = torch.tensor([[self.stoi[c] for c in text[-self.block:]]], device=dev)
        logits, _ = self(idx)
        return F.softmax(logits[0, -1] / temperature, dim=-1)

    @torch.no_grad()
    def write(self, prompt, n=300, temperature=0.8):
        """Continue `prompt` by n characters: score, pick one, add it, repeat."""
        was_training = self.training
        self.eval()
        dev = self.head.weight.device
        idx = torch.tensor([[self.stoi[c] for c in prompt]], device=dev)
        for _ in range(n):
            logits, _ = self(idx[:, -self.block:])
            p = F.softmax(logits[:, -1, :] / temperature, dim=-1)
            idx = torch.cat([idx, torch.multinomial(p, 1)], dim=1)
        self.train(was_training)
        return "".join(self.chars[i] for i in idx[0].tolist())


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"                                             # the graphics chip in Apple laptops
    return "cpu"


def load(path="model.pt", device=None):
    """Open a trained model file. Works with the model.pt in this repo and with anything train.py saves."""
    device = device or pick_device()
    ck = torch.load(path, map_location=device)
    sd = ck["model"]
    cfg = ck.get("config") or {
        "block": sd["pos.weight"].shape[0],
        "n_embd": sd["tok.weight"].shape[1],
        "n_layer": len({k.split(".")[1] for k in sd if k.startswith("blocks.")}),
        "dropout": 0.2,
    }
    model = GPT(ck["chars"], **cfg).to(device)
    model.load_state_dict(sd)
    model.eval()
    return model
