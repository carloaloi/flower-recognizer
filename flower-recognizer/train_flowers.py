"""
Addestra il riconoscitore di fiori (102 specie + le tue).

    python train_flowers.py                       # solo le 102 specie Oxford
    python train_flowers.py --extra mie_specie    # + una cartella con le tue specie
    python train_flowers.py --skip-features       # riusa le feature già estratte

La prima volta scarica ~330 MB di foto e i pesi della rete pre-addestrata.
"""
import argparse
import os

from floranet.training import build_feature_cache, train_flower_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra", help="cartella con sottocartelle = nuove specie")
    ap.add_argument("--aug", type=int, default=2, help="varianti aumentate per foto di training")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--hidden", type=int, nargs="+", default=[512])
    ap.add_argument("--skip-features", action="store_true")
    a = ap.parse_args()

    cache = "data/features.npz"
    if not (a.skip_features and os.path.exists(cache)):
        build_feature_cache("data", a.extra, a.aug, cache)
    train_flower_model(cache, "models/flowers_mlp.npz", hidden=a.hidden, epochs=a.epochs)


if __name__ == "__main__":
    main()
