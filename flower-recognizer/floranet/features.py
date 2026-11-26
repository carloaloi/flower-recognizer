"""
Estrazione delle caratteristiche (feature) da una fotografia.

Una rete convoluzionale pre-addestrata su ImageNet (EfficientNet-B0) viene usata
"congelata" come occhio del sistema: trasforma ogni foto in un vettore di 1280
numeri che descrive forme, colori e texture. Sopra questo vettore lavora la
nostra MLP in NumPy, che è la parte che impara davvero a distinguere i fiori
(transfer learning).
"""
from __future__ import annotations

from typing import Callable, Iterable, List, Optional

import numpy as np
from PIL import Image

BACKBONE_NAME = "EfficientNet-B0 (ImageNet)"
FEATURE_DIM = 1280


def _device():
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class FeatureExtractor:
    def __init__(self):
        import torch
        from torchvision import models, transforms

        self.torch = torch
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1
        net = models.efficientnet_b0(weights=weights)
        net.classifier = torch.nn.Identity()  # togliamo la "testa" ImageNet
        self.device = _device()
        self.net = net.eval().to(self.device)

        norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        # trasformazione standard (per test e per le foto dell'utente)
        self.tf_eval = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            norm,
        ])
        # trasformazione con data augmentation (per moltiplicare i dati di training)
        self.tf_aug = transforms.Compose([
            transforms.RandomResizedCrop(224, scale=(0.5, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.2, 0.2, 0.1),
            transforms.ToTensor(),
            norm,
        ])

    def _run(self, batch):
        with self.torch.no_grad():
            return self.net(batch.to(self.device)).float().cpu().numpy()

    def extract_images(self, images: Iterable[Image.Image], augment: bool = False) -> np.ndarray:
        tf = self.tf_aug if augment else self.tf_eval
        tensors = [tf(img.convert("RGB")) for img in images]
        return self._run(self.torch.stack(tensors))

    def extract_one(self, image: Image.Image) -> np.ndarray:
        return self.extract_images([image])[0]

    def extract_paths(
        self,
        paths: List[str],
        augment: bool = False,
        batch_size: int = 32,
        progress: Optional[Callable[[int, int], None]] = None,
    ) -> np.ndarray:
        feats = []
        for start in range(0, len(paths), batch_size):
            imgs = []
            for p in paths[start:start + batch_size]:
                with Image.open(p) as im:
                    imgs.append(im.convert("RGB"))
            feats.append(self.extract_images(imgs, augment=augment))
            if progress:
                progress(min(start + batch_size, len(paths)), len(paths))
        return np.concatenate(feats) if feats else np.zeros((0, FEATURE_DIM), np.float32)
