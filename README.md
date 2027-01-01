# Sherlock AI

A small language model trained from scratch on a laptop. All it has ever read is eight Sherlock Holmes books, so everything it writes sounds like one.

```
$ python ask.py "The capital of France is" --seed 3
The capital of France is surprised. I am sure that they have known it,
Watson. You will remember my throat, and I do not feel that you have spoken
to this matter upon them."
```

This repo has the trained model (`model.pt`, 43 MB), the code that made it (about 200 lines), and the text it was trained on. You can use the model as it is, or train your own on any text file.

## Use the model

You need Python and PyTorch.

```
pip install torch

python ask.py "My dear Watson,"
```

It continues your text by 160 characters. More options:

```
python ask.py                                  # keep typing beginnings, one per line
python ask.py "It was a dark" --n 400          # write 400 characters
python ask.py "It was a dark" --seed 7         # a different continuation (same seed, same text)
python ask.py "It was a dark" --temperature 0.5    # safer and more repetitive; 1.2 is wilder
```

It does not answer questions. It was never trained to. It continues your text with whatever sounds most like the books, which is why `"Two plus two is" --seed 2` gives "secret upon it for him".

### From your own Python code

```python
from model import load

model = load("model.pt")
print(model.write("Holmes looked at", n=200))

# the chance it gives every character of coming next
scores = model.next_scores('"Well, then, my dear ', temperature=1.0)
for chance, i in zip(*scores.topk(5)):
    print(repr(model.chars[i]), f"{chance:.1%}")      # 'W' 65.4%, 'f' 9.4%, 's' 6.0% ...
```

## Train it on your own text

Put any plain text in a file: a book, your notes, your exported messages. Then:

```
python train.py --text mytext.txt --out my.pt --steps 1000
python ask.py "Once upon a time" --model my.pt
```

`pride.txt` (Pride and Prejudice) and `pride.pt` are here as an example. That model had 750 steps, under five minutes, and already writes about Mrs. Bennet and Longbourn:

```
python ask.py "My dear Watson," --model pride.pt
```

Things to know:

- **More text is better.** Under about 500,000 characters it starts copying the text instead of learning from it.
- **It can only write characters it has seen.** If your prompt uses one it has not, `ask.py` tells you which.
- **Speed.** On an Apple laptop's graphics chip, or an NVIDIA card, 1,000 steps take a few minutes. On a processor alone it is about five times slower, so start with `--steps 300`, or a smaller model: `--layers 4 --width 256`.
- **The model is saved at every checkpoint**, so you can stop with Ctrl+C and still use what you have.

## How it was made

1. **Something to read.** Eight Sherlock Holmes books from Project Gutenberg, joined into `holmes.txt`: 3,270,291 characters, 574,730 words, 98 different characters.
2. **Numbers.** Every character gets a number, in alphabetical order. Capital S is 42, small h is 60. The text becomes one long list of numbers.
3. **The model.** A transformer, the same kind of network as the big chat models, but tiny: 6 layers, 6 attention heads, 384 numbers wide. It reads the last 128 characters and gives each of the 98 characters a score for coming next. That is 10,765,056 numbers, all random at the start.
4. **Training.** One step: take 64 random pieces of the text, 128 characters each. At every position the model guesses the next character. Measure how wrong the guesses were, then nudge every number slightly towards less wrong. 4,000 steps took 29 minutes 15 seconds on a MacBook Pro.
5. **Writing.** Score every character, pick one by those chances, add it to the text, ask again. One character at a time.

### What it wrote while training

| Step | Time | Error | What it wrote |
|---|---|---|---|
| 0 | 0m 15s | 4.794 | `Z3)nNcNêGºi[` |
| 100 | 1m 13s | 2.295 | `and   gaknitha and noronalys win licarsoul` |
| 300 | 2m 56s | 1.625 | `"We dis a hend a lappe ward braction."` |
| 750 | 6m 44s | 1.284 | `But it is the man.` |
| 1,500 | 11m 57s | 1.147 | `said Holmes, and he had` |
| 3,000 | 22m 33s | 1.062 | `"Well, then, my dear Watson," said he.` |
| 4,000 | 29m 15s | 1.044 | `he was on reached in the corner of the night` |

The full output is in `logs/train.log`. "Error" is how wrong its guesses are on the last tenth of the text, which it never trains on. Lower is better.

### The settings

| Setting | Value | Flag |
|---|---|---|
| Pieces of text per step | 64 | `--batch` |
| Characters it can look back at | 128 | `--block` |
| Layers | 6 | `--layers` |
| Width | 384 (6 attention heads) | `--width` |
| Steps | 4,000 | `--steps` |
| Size of each nudge (learning rate) | 0.001, warmed up over 100 steps, then shrinking to 0.0001 | `--lr` |
| Optimizer | AdamW, weight decay 0.1 | |
| Dropout | 0.2 | |
| Random seed | 1337 | `--seed` |

## Files

| File | What it does |
|---|---|
| `model.py` | The transformer, and `load()` to open a trained model |
| `train.py` | Trains a model from scratch on a text file |
| `ask.py` | Lets a trained model continue your text |
| `model.pt` | The trained Sherlock Holmes model |
| `holmes.txt` | The eight books, with the Project Gutenberg licence text removed |
| `pride.txt`, `pride.pt` | Pride and Prejudice, and the model trained on it for 750 steps |
| `logs/` | The real output of the training runs |

## Good to know

- The books are in the public domain. They are the Project Gutenberg editions of A Study in Scarlet, The Sign of the Four, The Adventures, The Memoirs, The Hound of the Baskervilles, The Return, The Valley of Fear and His Last Bow.
- A rerun with the same seed gives similar results, not identical ones: graphics chips do not add numbers in the same order every time.
- `model.pt` was saved by an earlier version of `train.py`. `ask.py` opens both that file and anything the current `train.py` saves.
- The big chat models start the same way, by guessing what comes next, but they work on pieces of words, have many thousands of times more numbers, and get more training afterwards.
