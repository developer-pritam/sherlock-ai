"""Let the trained model write.

  python ask.py "The capital of France is"     # continue this text
  python ask.py                                 # keep typing beginnings, one per line
  python ask.py "My dear Watson," --n 400 --seed 3 --temperature 0.6 --model model.pt

It does not answer questions. It continues your text with whatever sounds most
like the books it read.
"""
import argparse
import torch
from model import load

ap = argparse.ArgumentParser()
ap.add_argument("prompt", nargs="?")
ap.add_argument("--n", type=int, default=160, help="how many characters to write")
ap.add_argument("--seed", type=int, default=1, help="same seed, same text")
ap.add_argument("--temperature", type=float, default=0.8, help="lower = safer and more repetitive, higher = wilder")
ap.add_argument("--model", default="model.pt")
a = ap.parse_args()

model = load(a.model)


def ask(prompt):
    unknown = sorted({c for c in prompt if c not in model.stoi})
    if unknown:
        return "The model never saw these characters, leave them out: " + " ".join(unknown)
    torch.manual_seed(a.seed)
    return model.write(prompt, a.n, a.temperature)


if a.prompt:
    print(ask(a.prompt))
else:
    print("Type the beginning of a sentence and press Enter. Ctrl+C to stop.")
    while True:
        try:
            prompt = input("\n> ")
        except (EOFError, KeyboardInterrupt):
            break
        if prompt.strip():
            print(ask(prompt))
