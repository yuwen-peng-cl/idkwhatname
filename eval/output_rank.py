"""
A finer look at the LM head than top-1 accuracy.

For every held-out hearts fact asked in B, take the LM head's probabilities over
the 8 hearts values (averaged over templates, renormalised over the 8) and record
  rank   where the correct value ends up (1 = best, chance 4.5)
  prob   the probability given to the correct value (chance 0.125)
  acc    top-1 among the 8 (the same as lm_fc in evaluate.py)
A near miss counts for something here, so small effects show up with less noise.

Usage
    python eval/output_rank.py --out results/output_rank.csv worlds/nestk_k1 worlds/nestk_k1_same4 ...
    (every model_both_s* folder inside each world is evaluated)
"""

import argparse
import csv
import json
from pathlib import Path

from evaluate import Model, mask_states


def score(m, world):
    target = world['target']
    values = [f'{target}_{i}' for i in range(world['n_target_values'])]
    vocab = world['vocab_b']
    ids = m.ids([vocab[v] for v in values])
    held = [tuple(f) for f in world['held_out']]
    probs, _ = mask_states(m, world, vocab, held)
    p = probs.mean(1)[:, ids]
    p = p / p.sum(1, keepdim=True)
    gold = [values.index(t) for _, _, t in held]
    ranks, golds = [], []
    for row, g in zip(p, gold):
        golds.append(float(row[g]))
        ranks.append(int((row > row[g]).sum()) + 1)
    n = len(held)
    return {'rank': sum(ranks) / n, 'prob': sum(golds) / n, 'acc': sum(r == 1 for r in ranks) / n}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('worlds', nargs='+')
    p.add_argument('--out', required=True)
    args = p.parse_args()

    rows = []
    for w in args.worlds:
        wdir = Path(w).expanduser()
        world = json.loads((wdir / 'world.json').read_text(encoding='utf-8'))
        for mdir in sorted(wdir.glob('model_both_s*/final')):
            r = score(Model(str(mdir)), world)
            r.update(world=wdir.name, model=mdir.parent.name)
            rows.append(r)
            print(f"{wdir.name:16s} {mdir.parent.name:16s} rank {r['rank']:.2f}  prob {r['prob']:.3f}  acc {r['acc']:.3f}")

    with open(args.out, 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=['world', 'model', 'rank', 'prob', 'acc'])
        wr.writeheader()
        wr.writerows(rows)


if __name__ == '__main__':
    main()
