"""Grokking on (a + b) mod p with a tiny transformer. MLX only.

Watch train accuracy reach 100% long before test accuracy does.
Usage: python train.py [--seed 0] [--weight-decay 1.0] [--steps 20000] [--out log.csv]
"""
import argparse
import math

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten

P, WIDTH, HEADS = 97, 128, 4


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.tokens = nn.Embedding(P + 1, WIDTH)  # numbers plus "="
        self.positions = nn.Embedding(3, WIDTH)
        self.blocks = [nn.TransformerEncoderLayer(WIDTH, HEADS, 4 * WIDTH, norm_first=True) for _ in range(2)]
        self.out = nn.Linear(WIDTH, P, bias=False)

    def __call__(self, x):
        h = self.tokens(x) + self.positions(mx.arange(x.shape[1]))
        mask = nn.MultiHeadAttention.create_additive_causal_mask(x.shape[1])
        for block in self.blocks:
            h = block(h, mask)
        return self.out(h[:, -1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--weight-decay", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--train-fraction", type=float, default=0.4)
    ap.add_argument("--out", default="log.csv")
    args = ap.parse_args()

    mx.random.seed(args.seed)
    pairs = mx.array([[a, b, P] for a in range(P) for b in range(P)])
    labels = (pairs[:, 0] + pairs[:, 1]) % P
    order = mx.random.permutation(P * P)
    cut = int(P * P * args.train_fraction)
    train, test = order[:cut], order[cut:]

    model = Model()
    mx.eval(model.parameters())
    print("parameters", sum(v.size for _, v in tree_flatten(model.parameters())))
    optimizer = optim.AdamW(learning_rate=1e-3, betas=[0.9, 0.98], weight_decay=args.weight_decay)

    def loss_fn(model, idx):
        return nn.losses.cross_entropy(model(pairs[idx]), labels[idx], reduction="mean")

    step_fn = nn.value_and_grad(model, loss_fn)

    def accuracy(idx):
        return (model(pairs[idx]).argmax(1) == labels[idx]).astype(mx.float32).mean().item()

    with open(args.out, "w") as log:
        log.write("step,train_loss,train_acc,test_acc\n")
        for step in range(1, args.steps + 1):
            batch = train[mx.random.randint(0, cut, (min(512, cut),))]
            loss, grads = step_fn(model, batch)
            optimizer.update(model, grads)
            mx.eval(model.parameters(), optimizer.state)
            if step % 200 == 0:
                tr, te = accuracy(train), accuracy(test)
                log.write(f"{step},{loss.item():.5f},{tr:.4f},{te:.4f}\n")
                log.flush()
                if step % 1000 == 0:
                    print(f"step {step} train {tr:.3f} test {te:.3f}", flush=True)
                if te > 0.99 and not math.isnan(loss.item()):
                    print(f"generalized at step {step}")
                    break


if __name__ == "__main__":
    main()
