"""Self-contained demo on SYNTHETIC data (no MIMIC-IV needed).

Scenario: a federated model is trained in an early era; in a later era the
baseline risk shifts differently in each client (hospital service). We compare
three ways of updating the model on recent data (the personalized-intercept
strategy of the paper is part of client_calibration_study.py) and report calibration-in-the-
large (CITL, ideal 0), O/E (ideal 1) and ICI (ideal 0) per client.

    python demo_synthetic.py [--seed 0]

Everything here is simulated; numbers are illustrative and are NOT results of
the paper.
"""

import argparse

import numpy as np

import calib_core as cc


def make_client(rng, n, w_true, intercept):
    x = rng.normal(size=(n, w_true.size))
    p = cc.sigmoid(x @ w_true + intercept)
    return x, (rng.random(n) < p).astype(float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    d = 5
    w_true = np.array([0.8, -0.5, 0.4, 0.3, -0.2])
    names = ["client A", "client B", "client C"]
    sizes = [1500, 900, 400]
    early = [-1.8, -1.6, -1.9]   # baseline log-odds in the early era
    late = [-1.8, -1.0, -2.6]    # temporal shift differs by client

    # 1) federated training on the early era
    train = [make_client(rng, n, w_true, b) for n, b in zip(sizes, early)]
    w, _ = cc.fedavg_personal(train, personal=False, rounds=150)
    b0 = np.mean([cc.fit_offset(x @ w, y) for x, y in train])  # shared intercept

    # 2) recent-era data per client (small update set + large test set)
    upd = [make_client(rng, n // 3, w_true, b) for n, b in zip(sizes, late)]
    test = [make_client(rng, 4000, w_true, b) for b in late]

    # 3) three updating strategies, as intercept shifts of the linear predictor
    fed_a, rounds = cc.federated_newton([(x @ w + b0, y) for x, y in upd], n_par=1)
    shifts = {
        "no update": [0.0] * len(sizes),
        "federated recal.": [float(fed_a[0])] * len(sizes),
        "local recal.": [cc.fit_offset(x @ w + b0, y) or 0.0 for x, y in upd],
    }

    print(f"Federated Newton converged in {rounds} rounds (offset recalibration)\n")
    print(f"{'strategy':<20}{'client':<10}{'CITL':>8}{'O/E':>8}{'ICI':>8}")
    for label, sh in shifts.items():
        for k, (x, y) in enumerate(test):
            p = cc.sigmoid(x @ w + b0 + sh[k])
            m = cc.calibration(y, p)
            print(f"{label:<20}{names[k]:<10}{m['citl']:>8.2f}{m['o_e']:>8.2f}{m['ici']:>8.3f}")
        print()


if __name__ == "__main__":
    main()
