"""
Pipeline di addestramento:
  1. scarica il dataset Oxford Flowers 102 (+ eventuali specie aggiunte da te)
  2. estrae le feature di ogni foto con la rete pre-addestrata (una volta sola, poi cache)
  3. addestra la MLP NumPy e misura l'accuratezza sul test set
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .info import oxford_order
from .mlp import MLP

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
Progress = Optional[Callable[[float, str], None]]


def _say(progress: Progress, frac: float, text: str):
    print(text)
    if progress:
        progress(max(0.0, min(1.0, frac)), text)


def _oxford_splits(root: str) -> Tuple[List[str], List[int], List[str], List[int]]:
    """Ritorna (percorsi_train, etichette_train, percorsi_test, etichette_test)."""
    from torchvision.datasets import Flowers102

    def get(split):
        ds = Flowers102(root=root, split=split, download=True)
        return [str(p) for p in ds._image_files], [int(l) for l in ds._labels]

    tr_p, tr_y = get("train")
    va_p, va_y = get("val")
    te_p, te_y = get("test")
    # train + val ufficiali (20 foto per specie) diventano il nostro training set
    return tr_p + va_p, tr_y + va_y, te_p, te_y


def _custom_folder(extra_dir: str, first_label: int, seed: int = 0):
    """
    Cartella con una sottocartella per ogni nuova specie:
        mie_specie/
            Lavanda/  foto1.jpg foto2.jpg ...
            Gelsomino/ ...
    Ogni specie viene divisa 70% training / 30% test.
    """
    rng = np.random.default_rng(seed)
    names, tr, te = [], ([], []), ([], [])
    for i, d in enumerate(sorted(p for p in Path(extra_dir).iterdir() if p.is_dir())):
        files = sorted(str(f) for f in d.iterdir() if f.suffix.lower() in IMG_EXT)
        if len(files) < 4:
            print(f"  [!] '{d.name}' ignorata: servono almeno 4 foto (trovate {len(files)})")
            continue
        label = first_label + len(names)
        names.append(d.name)
        files = list(rng.permutation(files))
        cut = max(1, int(round(len(files) * 0.3)))
        te[0].extend(files[:cut]); te[1].extend([label] * cut)
        tr[0].extend(files[cut:]); tr[1].extend([label] * (len(files) - cut))
    return names, tr, te


def build_feature_cache(
    data_root: str = "data",
    extra_dir: Optional[str] = None,
    aug_views: int = 2,
    cache_path: str = "data/features.npz",
    progress: Progress = None,
) -> str:
    from .features import FeatureExtractor

    _say(progress, 0.0, "Download / verifica del dataset Oxford Flowers 102…")
    tr_p, tr_y, te_p, te_y = _oxford_splits(data_root)
    class_names = list(oxford_order())

    if extra_dir:
        names, (etr_p, etr_y), (ete_p, ete_y) = _custom_folder(extra_dir, len(class_names))
        class_names += names
        tr_p += etr_p; tr_y += etr_y; te_p += ete_p; te_y += ete_y
        _say(progress, 0.02, f"Aggiunte {len(names)} specie personalizzate: {', '.join(names) or '-'}")

    _say(progress, 0.03, "Caricamento della rete pre-addestrata…")
    fx = FeatureExtractor()

    jobs = [("training (originali)", tr_p, False)] + [
        (f"training (variante {k + 1})", tr_p, True) for k in range(aug_views)
    ] + [("test", te_p, False)]
    total = sum(len(j[1]) for j in jobs)
    done = 0
    out = []
    for name, paths, aug in jobs:
        def cb(n, tot, _name=name, _base=done):
            _say(progress, 0.05 + 0.9 * (_base + n) / total, f"Estrazione feature {_name}: {n}/{tot}")
        out.append(fx.extract_paths(paths, augment=aug, progress=cb))
        done += len(paths)

    X_train = np.concatenate(out[:-1]).astype(np.float32)
    y_train = np.array(tr_y * (1 + aug_views))
    X_test, y_test = out[-1].astype(np.float32), np.array(te_y)

    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    np.savez_compressed(
        cache_path, X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test,
        class_names=np.array(class_names),
    )
    _say(progress, 1.0, f"Feature salvate in {cache_path}")
    return cache_path


def train_flower_model(
    cache_path: str = "data/features.npz",
    out_path: str = "models/flowers_mlp.npz",
    hidden: Sequence[int] = (512,),
    epochs: int = 150,
    seed: int = 0,
    progress: Progress = None,
) -> Dict[str, float]:
    from .features import BACKBONE_NAME

    d = np.load(cache_path)
    X_train, y_train = d["X_train"], d["y_train"]
    X_test, y_test = d["X_test"], d["y_test"]
    class_names = [str(c) for c in d["class_names"]]

    # dal test set ricaviamo un piccolo validation set per l'early stopping
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(X_test))
    n_val = min(1000, len(X_test) // 5)
    vi, ti = perm[:n_val], perm[n_val:]
    X_val, y_val, X_test, y_test = X_test[vi], y_test[vi], X_test[ti], y_test[ti]

    sizes = [X_train.shape[1], *hidden, len(class_names)]
    mlp = MLP(sizes, seed=seed)
    mlp.class_names = class_names

    def cb(ep, h):
        _say(progress, (ep + 1) / epochs,
             f"Epoca {ep + 1}/{epochs} — loss {h['train_loss']:.3f} — val acc {h.get('val_acc', 0) * 100:.1f}%")

    mlp.fit(X_train, y_train, X_val, y_val, epochs=epochs, batch_size=64, lr=0.01,
            momentum=0.9, lr_decay=0.02, weight_decay=1e-3, dropout=0.3, patience=20,
            verbose=False, callback=cb)

    P = mlp.predict_proba(X_test)
    pred = P.argmax(1)
    top5 = np.argsort(-P, axis=1)[:, :5]
    per_class = {}
    for c, name in enumerate(class_names):
        m = y_test == c
        if m.any():
            per_class[name] = float(np.mean(pred[m] == c))
    mlp.meta = {
        "tipo": "fiori",
        "backbone": BACKBONE_NAME,
        "architettura": sizes,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "test_acc": float(np.mean(pred == y_test)),
        "top5_acc": float(np.mean((top5 == y_test[:, None]).any(1))),
        "per_class_acc": per_class,
    }
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    mlp.save(out_path)
    _say(progress, 1.0, f"Accuratezza sul test set: {mlp.meta['test_acc'] * 100:.2f}% "
                        f"(top-5: {mlp.meta['top5_acc'] * 100:.2f}%) — modello salvato in {out_path}")
    return mlp.meta
