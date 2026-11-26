"""
FloraNet — interfaccia grafica.

    streamlit run app.py
"""
import os

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from floranet.info import IRIS_INFO, species_info
from floranet.mlp import MLP

FLOWERS_MODEL = "models/flowers_mlp.npz"
IRIS_MODEL = "models/iris_mlp.npz"
SOGLIA_INCERTEZZA = 0.40

st.set_page_config(page_title="FloraNet — riconoscimento fiori", page_icon="🌸", layout="wide")


# ----------------------------------------------------------------- caricamenti
@st.cache_resource(show_spinner="Carico il modello…")
def load_model(path, mtime):
    return MLP.load(path)


@st.cache_resource(show_spinner="Carico la rete per leggere le foto (solo la prima volta)…")
def load_extractor():
    from floranet.features import FeatureExtractor

    return FeatureExtractor()


def get_model(path):
    if not os.path.exists(path):
        return None
    return load_model(path, os.path.getmtime(path))


# ----------------------------------------------------------------- componenti
def scheda_specie(info, confidenza):
    st.markdown(f"## {info['nome']}")
    if info["scientifico"] not in ("—", info["nome"]):
        st.markdown(f"*{info['scientifico']}*")
    c1, c2 = st.columns(2)
    c1.metric("Confidenza", f"{confidenza * 100:.1f}%")
    c2.metric("Famiglia", info["famiglia"])
    nota = info.get("nota", "")
    if nota:
        if any(w in nota.lower() for w in ("velen", "tossic", "irritant")):
            st.warning(f"⚠️ {nota}")
        else:
            st.info(nota)


def tabella_probabilita(probs, keys, k=5, nome_fn=lambda k: k):
    order = np.argsort(-probs)[:k]
    df = pd.DataFrame({
        "Specie": [nome_fn(keys[i]) for i in order],
        "Probabilità": [float(probs[i]) for i in order],
    })
    st.dataframe(
        df, hide_index=True,
        column_config={"Probabilità": st.column_config.ProgressColumn(
            "Probabilità", format="%.3f", min_value=0.0, max_value=1.0)},
    )


def grafici_storia(h, titolo):
    if not h or not h.get("train_loss"):
        return
    st.markdown(f"**{titolo}**")
    c1, c2 = st.columns(2)
    loss = {"Training": h["train_loss"]}
    acc = {"Training": h["train_acc"]}
    if h.get("val_loss"):
        loss["Validation"] = h["val_loss"]
        acc["Validation"] = h["val_acc"]
    with c1:
        st.caption("Errore (cross-entropy) per epoca")
        st.line_chart(pd.DataFrame(loss))
    with c2:
        st.caption("Accuratezza per epoca")
        st.line_chart(pd.DataFrame(acc))


# ----------------------------------------------------------------- pagine
def pagina_addestramento():
    st.warning("Il modello dei fiori non è ancora stato addestrato su questo computer.")
    st.markdown(
        "L'addestramento scarica il dataset **Oxford Flowers 102** (~330 MB), estrae le "
        "caratteristiche di ogni foto e allena la MLP. Ci vogliono **10–30 minuti** la prima volta.\n\n"
        "Puoi anche lanciarlo da terminale con `python train_flowers.py`."
    )
    extra = None
    if os.path.isdir("mie_specie"):
        if st.checkbox("Includi le specie della cartella `mie_specie/`", value=True):
            extra = "mie_specie"
    if st.button("🚀 Addestra il modello adesso", type="primary"):
        from floranet.training import build_feature_cache, train_flower_model

        bar = st.progress(0.0, text="Avvio…")
        upd = lambda f, t: bar.progress(f, text=t)
        build_feature_cache("data", extra, 2, "data/features.npz", progress=upd)
        meta = train_flower_model("data/features.npz", FLOWERS_MODEL, progress=upd)
        st.success(f"Fatto! Accuratezza sul test set: {meta['test_acc'] * 100:.1f}%")
        st.rerun()


def pagina_fiori():
    st.title("🌸 Riconosci un fiore")
    model = get_model(FLOWERS_MODEL)
    if model is None:
        pagina_addestramento()
        return
    st.caption(f"Conosco **{len(model.class_names)} specie** · accuratezza sul test set "
               f"**{model.meta.get('test_acc', 0) * 100:.1f}%**")

    t1, t2 = st.tabs(["📁 Carica una foto", "📷 Scatta una foto"])
    with t1:
        up = st.file_uploader("Trascina qui la foto del fiore", type=["jpg", "jpeg", "png", "webp", "bmp"])
    with t2:
        cam = st.camera_input("Inquadra il fiore")
    src = up or cam
    if src is None:
        st.info("Carica la foto di un fiore: ti dirò di che specie si tratta, con quale "
                "confidenza e le specie più simili.")
        return

    img = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
    with st.spinner("Analizzo la foto…"):
        feats = load_extractor().extract_one(img)
        probs = model.predict_proba(feats)[0]
    best = int(probs.argmax())
    key = model.class_names[best]

    c1, c2 = st.columns([1, 1.2])
    with c1:
        st.image(img)
    with c2:
        if probs[best] < SOGLIA_INCERTEZZA:
            st.error("🤔 Non sono sicuro. Potrebbe essere una specie che non conosco, "
                     "oppure la foto non mostra bene il fiore. Ecco l'ipotesi più probabile:")
        scheda_specie(species_info(key), float(probs[best]))
        st.markdown("#### Specie più simili")
        tabella_probabilita(probs, model.class_names, 5, lambda k: species_info(k)["nome"])


def pagina_iris():
    st.title("📏 Iris — classificazione dalle misure")
    model = get_model(IRIS_MODEL)
    if model is None:
        st.warning("Modello Iris mancante: esegui `python train_iris.py`.")
        return
    st.caption(f"Il progetto originale, migliorato · accuratezza sul test set "
               f"**{model.meta['test_acc'] * 100:.1f}%** (versione originale 91.1%)")
    names = model.meta["feature_names"]
    ranges = model.meta["feature_ranges"]
    default = [5.8, 3.0, 4.35, 1.3]
    cols = st.columns(4)
    x = [cols[i].slider(names[i], float(ranges[i][0]), float(ranges[i][1]), default[i], 0.1)
         for i in range(4)]
    probs = model.predict_proba(np.array(x))[0]
    best = int(probs.argmax())
    c1, c2 = st.columns(2)
    with c1:
        scheda_specie(IRIS_INFO[model.class_names[best]], float(probs[best]))
    with c2:
        st.markdown("#### Probabilità per specie")
        tabella_probabilita(probs, model.class_names, 3, lambda k: IRIS_INFO[k]["nome"])


def pagina_statistiche():
    st.title("📊 Statistiche dei modelli")
    for path, titolo in [(FLOWERS_MODEL, "Riconoscitore di fiori"), (IRIS_MODEL, "Iris")]:
        m = get_model(path)
        st.subheader(titolo)
        if m is None:
            st.caption("Non ancora addestrato.")
            continue
        meta = m.meta
        c = st.columns(4)
        c[0].metric("Accuratezza test", f"{meta['test_acc'] * 100:.1f}%")
        if "top5_acc" in meta:
            c[1].metric("Accuratezza top-5", f"{meta['top5_acc'] * 100:.1f}%")
        c[2].metric("Esempi training", meta.get("n_train", "—"))
        c[3].metric("Esempi test", meta.get("n_test", "—"))
        arch = " → ".join(str(s) for s in meta.get("architettura", m.layer_sizes))
        st.caption(f"Architettura MLP: {arch}" +
                   (f" · feature da {meta['backbone']}" if "backbone" in meta else ""))
        grafici_storia(m.history, "Andamento dell'addestramento")
        if meta.get("per_class_acc"):
            df = pd.DataFrame(
                [(species_info(k)["nome"], v) for k, v in meta["per_class_acc"].items()],
                columns=["Specie", "Accuratezza"],
            ).sort_values("Accuratezza")
            a, b = st.columns(2)
            cfg = {"Accuratezza": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1)}
            a.markdown("**Specie più difficili**")
            a.dataframe(df.head(10), hide_index=True, column_config=cfg)
            b.markdown("**Specie riconosciute meglio**")
            b.dataframe(df.tail(10).iloc[::-1], hide_index=True, column_config=cfg)
        st.divider()


def pagina_info():
    st.title("ℹ️ Come funziona")
    st.markdown(
        """
**FloraNet** nasce da un progetto universitario: una rete neurale MLP scritta da zero in NumPy
che classificava i fiori Iris partendo da 4 misure. Questa versione la porta sulle fotografie.

```
 foto ──► EfficientNet-B0 pre-addestrata ──► 1280 feature ──► MLP NumPy (la nostra) ──► specie
          (congelata, "occhio")                               1280 → 512 → 102+
```

- **Transfer learning**: la rete convoluzionale pre-addestrata su ImageNet riassume la foto in
  1280 numeri; la MLP impara a distinguere le specie a partire da questi.
- **MLP da zero**: forward e backpropagation scritti a mano, ReLU + Softmax, cross-entropy,
  mini-batch SGD con momentum, learning rate decrescente, weight decay, dropout, early stopping.
- **Dataset**: Oxford Flowers 102 (8.189 foto, 102 specie) + le specie che aggiungi tu
  nella cartella `mie_specie/`.
- **Incertezza**: sotto il 40% di confidenza l'app avvisa che la specie potrebbe non essere tra quelle note.
"""
    )


PAGINE = {
    "🌸 Riconosci un fiore": pagina_fiori,
    "📏 Iris (misure)": pagina_iris,
    "📊 Statistiche": pagina_statistiche,
    "ℹ️ Come funziona": pagina_info,
}
with st.sidebar:
    st.markdown("# 🌸 FloraNet")
    scelta = st.radio("Sezione", list(PAGINE), label_visibility="collapsed")
    st.caption("MLP in NumPy + transfer learning")
PAGINE[scelta]()
