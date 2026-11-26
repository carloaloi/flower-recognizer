# 🌸 FloraNet — riconoscimento di fiori da fotografia

Carichi la foto di un fiore e l'app ti dice **di che specie si tratta**, con quale **confidenza**,
quali sono le **specie più simili** e una **scheda** con nome italiano, nome scientifico, famiglia
e avvertenze (per esempio se la pianta è tossica).

Il progetto nasce da un esercizio universitario: una rete neurale **MLP scritta da zero in NumPy**
che classificava i fiori *Iris* a partire da 4 misure (codice originale in [`legacy/`](legacy/)).
FloraNet porta quella stessa rete dalle misure alle fotografie.

## Come funziona

```
 foto ──► EfficientNet-B0 pre-addestrata ──► 1280 feature ──► MLP NumPy ──► specie + probabilità
          (congelata: fa da "occhio")                          1280 → 512 → 102+
```

| Componente | Cosa fa |
|---|---|
| `floranet/mlp.py` | MLP da zero: forward e backpropagation a mano, ReLU + Softmax, cross-entropy, mini-batch SGD con momentum, learning rate decrescente, weight decay L2, dropout, early stopping, salvataggio `.npz` |
| `floranet/features.py` | Transfer learning: EfficientNet-B0 (ImageNet) trasforma la foto in un vettore di 1280 numeri, con data augmentation |
| `floranet/training.py` | Scarica Oxford Flowers 102, estrae le feature (una volta sola, poi cache), addestra e valuta la MLP |
| `app.py` | Interfaccia grafica (Streamlit): foto caricata o scattata, modalità Iris, statistiche |
| `tests/` | Controllo numerico dei gradienti e test di apprendimento |

**Dataset:** [Oxford Flowers 102](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/), con 8.189 foto
di 102 specie. Si possono aggiungere **specie proprie** mettendo le foto in `mie_specie/<NomeSpecie>/`.

**Iris:** con la nuova MLP l'accuratezza sul test set sale dal **91,1% al 95,6%**, a parità di split.

## Installazione

Serve Python **3.10 o superiore**: il Python 3.9 del vecchio progetto non è più supportato da PyTorch e Streamlit.

```bash
cd flower-recognizer
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Uso

```bash
python train_flowers.py           # 1ª volta: scarica i dati e addestra (10–30 min)
streamlit run app.py              # apre l'interfaccia nel browser
```

Il modello Iris è già addestrato e incluso (`models/iris_mlp.npz`).
Il modello dei fiori si può addestrare anche dall'app, con il pulsante **"Addestra il modello adesso"**.

Altri comandi:

```bash
python train_flowers.py --extra mie_specie     # aggiunge le tue specie
python train_flowers.py --skip-features        # ri-addestra solo la MLP (pochi secondi)
python train_iris.py                           # ri-addestra il modello Iris
python tests/test_mlp.py                       # test
```

## Limiti

- Riconosce le specie su cui è stato addestrato: le 102 di Oxford più quelle che aggiungi tu.
  Se la foto mostra una specie sconosciuta, l'app risponde con la specie più simile.
  Sotto il 40% di confidenza avvisa che il risultato è incerto.
- Le schede botaniche sono indicative. Non usare l'app per decidere se una pianta è commestibile.

---
Un progetto di Giulio La Malfa
