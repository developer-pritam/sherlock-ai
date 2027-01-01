"""Train the model from scratch on a text file.

  python train.py                                   # holmes.txt, 4,000 steps
  python train.py --text mybook.txt --out my.pt     # any text of your own
  python train.py --steps 1000                      # shorter run

One step: take 64 random pieces of the text, guess the next character at every
position, measure how wrong the guesses were, nudge every number slightly.
"""
import argparse, math, time
import torch
from model import GPT, pick_device

ap = argparse.ArgumentParser()
ap.add_argument("--text", default="holmes.txt")
ap.add_argument("--out", default="model.pt")
ap.add_argument("--steps", type=int, default=4000)
ap.add_argument("--batch", type=int, default=64, help="pieces of text per step")
ap.add_argument("--block", type=int, default=128, help="characters the model can look back at")
ap.add_argument("--layers", type=int, default=6)
ap.add_argument("--width", type=int, default=384, help="must be a multiple of 64")
ap.add_argument("--lr", type=float, default=1e-3, help="size of each nudge")
ap.add_argument("--seed", type=int, default=1337)
a = ap.parse_args()

torch.manual_seed(a.seed)
device = pick_device()

# 1. the text, and a number for every character in it
text = open(a.text, encoding="utf-8").read()
chars = sorted(set(text))
stoi = {c: i for i, c in enumerate(chars)}
data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
cut = int(0.9 * len(data))
train, held_back = data[:cut], data[cut:]            # the last 10% is never trained on, only used to check

# 2. the model, every number random
model = GPT(chars, block=a.block, n_layer=a.layers, n_embd=a.width).to(device)
model.train()
print(f"text: {len(text):,} characters, {len(chars)} different ones")
print(f"model: {sum(p.numel() for p in model.parameters()):,} numbers, all random")
print(f"device: {device}")


def pieces(d):
    """64 random pieces of text, and the same pieces moved on by one character (the right answers)."""
    at = torch.randint(len(d) - a.block - 1, (a.batch,))
    x = torch.stack([d[i:i + a.block] for i in at]).to(device)
    y = torch.stack([d[i + 1:i + a.block + 1] for i in at]).to(device)
    return x, y


@torch.no_grad()
def check():
    """How wrong it is on text it has never trained on. Lower is better."""
    model.eval()
    loss = sum(model(*pieces(held_back))[1].item() for _ in range(20)) / 20
    model.train()
    return loss


def nudge_size(step, warm=100):
    """Start gentle, reach full size after 100 steps, then shrink towards the end."""
    if step < warm:
        return a.lr * (step + 1) / warm
    return a.lr / 10 + 0.5 * (a.lr - a.lr / 10) * (1 + math.cos(math.pi * (step - warm) / max(1, a.steps - warm)))


def save():
    torch.save({"model": model.state_dict(), "chars": chars, "config": model.config}, a.out)


# 3. training
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.1, betas=(0.9, 0.99))
CHECK_AT = {0, 20, 50, 100, 200, 300, 500, 750, 1000, 1500, 2000, 3000, 4000, a.steps}
t0 = time.time()
for step in range(a.steps + 1):
    if step in CHECK_AT:
        s = int(time.time() - t0)
        print(f"\nstep {step:5d} | {s // 60}m {s % 60:02d}s | loss {check():.3f}")
        print(model.write("\n", 320)[1:])              # what it writes right now
        save()
    if step == a.steps:
        break
    for g in opt.param_groups:
        g["lr"] = nudge_size(step)
    loss = model(*pieces(train))[1]                    # guess, and measure how wrong
    opt.zero_grad(set_to_none=True)
    loss.backward()                                    # which way should every number move?
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()                                         # nudge
s = int(time.time() - t0)
print(f"\ndone in {s // 60}m {s % 60:02d}s | saved {a.out}")
