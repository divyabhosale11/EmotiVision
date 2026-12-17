"""
train_emotion.py  -  Part 1 of EmotiVision NLP pipeline

Corpus      : GoEmotions (Google, ~58k Reddit comments, human labelled)
Emotions    : 16 classes (chosen below)
Pipeline    : corpus -> preprocessing (nlp_utils) -> vocabulary -> embedding (trainable, optional GloVe)
              -> BiLSTM -> Dense -> SOFTMAX output layer
Evaluation  : accuracy, precision, recall, F1, confusion matrix

Run:  python train_emotion.py
"""
import json
import random
from collections import Counter

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datasets import load_dataset
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks

from nlp_utils import preprocess

random.seed(42)
np.random.seed(42)
tf.random.set_seed(42)

# ----------------------------------------------------------------- settings
SELECTED = [
    "neutral", "joy", "sadness", "anger", "fear", "surprise", "disgust",
    "love", "gratitude", "admiration", "amusement", "curiosity",
    "annoyance", "disappointment", "excitement", "confusion",
]  # 16 emotions (well represented in GoEmotions)
MAX_LEN, VOCAB_SIZE, EMB_DIM = 40, 15000, 100
NEUTRAL_CAP = 3500          # 'neutral' is huge, cap it so it does not dominate

# ----------------------------------------------------------------- 1. corpus
print("Loading GoEmotions corpus ...")
ds = load_dataset("google-research-datasets/go_emotions", "simplified")
names = ds["train"].features["labels"].feature.names
id2cls = {names.index(e): i for i, e in enumerate(SELECTED)}


def load_split(split, cap_neutral=False):
    data = list(ds[split])
    random.shuffle(data)
    rows, neutral = [], 0
    for ex in data:
        # keep single-label sentences of our 16 chosen emotions
        if len(ex["labels"]) != 1 or ex["labels"][0] not in id2cls:
            continue
        y = id2cls[ex["labels"][0]]
        if cap_neutral and SELECTED[y] == "neutral":
            if neutral >= NEUTRAL_CAP:
                continue
            neutral += 1
        toks = preprocess(ex["text"])           # 2. preprocessing
        if toks:
            rows.append((ex["text"], toks, y))
    return rows


train, val, test = load_split("train", True), load_split("validation"), load_split("test")

raw_words = sum(len(t.split()) for t, _, _ in train)
proc_words = sum(len(k) for _, k, _ in train)
print("\n=== CORPUS STATISTICS (put these in your report) ===")
print(f"Sentences  train/val/test : {len(train)} / {len(val)} / {len(test)}")
print(f"Words in training corpus  : {raw_words}  (requirement: >= 10,000)")
print(f"Words after stop-word removal + lemmatization: {proc_words}")

dist = Counter(SELECTED[y] for _, _, y in train)
plt.figure(figsize=(10, 4))
plt.bar(dist.keys(), dist.values())
plt.xticks(rotation=60, ha="right")
plt.title("Class distribution (training set)")
plt.tight_layout()
plt.savefig("class_distribution.png", dpi=150)
plt.close()

# ----------------------------------------------------------------- 3. vocabulary
counter = Counter(w for _, toks, _ in train for w in toks)
word_index = {w: i + 2 for i, (w, _) in enumerate(counter.most_common(VOCAB_SIZE - 2))}  # 0=pad, 1=unknown
print(f"Vocabulary size: {len(word_index)}")


def encode(rows):
    X = np.zeros((len(rows), MAX_LEN), dtype="int32")
    for r, (_, toks, _) in enumerate(rows):
        ids = [word_index.get(w, 1) for w in toks][:MAX_LEN]
        if ids:
            X[r, MAX_LEN - len(ids):] = ids          # pre-padding: zeros on the LEFT
    return X, np.array([y for _, _, y in rows])


Xtr, ytr = encode(train)
Xva, yva = encode(val)
Xte, yte = encode(test)

# ----------------------------------------------------------------- 4. embedding (GloVe)
emb = np.random.normal(0, 0.1, (len(word_index) + 2, EMB_DIM)).astype("float32")
emb[0] = 0
import os
GLOVE_FILE = "glove.6B.100d.txt"
if not os.path.exists(GLOVE_FILE) and not os.environ.get("SKIP_GLOVE"):
    try:                                   # one-time download of pre-trained GloVe (~820 MB zip)
        import zipfile
        from huggingface_hub import hf_hub_download
        print("Downloading GloVe (one time, ~820 MB) ... set SKIP_GLOVE=1 to skip")
        z = hf_hub_download("stanfordnlp/glove", "glove.6B.zip")
        with zipfile.ZipFile(z) as zf:
            zf.extract(GLOVE_FILE, ".")
    except Exception as e:
        print("GloVe auto-download failed:", e)
if os.path.exists("glove.6B.100d.txt"):      # optional pre-trained GloVe file (Stanford)
    print("Loading GloVe from glove.6B.100d.txt ...")
    hit = 0
    with open("glove.6B.100d.txt", encoding="utf8") as f:
        for line in f:
            parts = line.rstrip().split(" ")
            i = word_index.get(parts[0])
            if i is not None:
                emb[i] = np.asarray(parts[1:], dtype="float32")
                hit += 1
    print(f"GloVe vectors found for {hit}/{len(word_index)} words")
else:
    print("glove.6B.100d.txt not found -> using a TRAINABLE embedding layer learned from the corpus")

# ----------------------------------------------------------------- 5. model with SOFTMAX
model = models.Sequential([
    layers.Embedding(len(word_index) + 2, EMB_DIM,
                     embeddings_initializer=tf.keras.initializers.Constant(emb)),
    layers.SpatialDropout1D(0.3),
    layers.Bidirectional(layers.LSTM(64, return_sequences=True)),
    layers.GlobalMaxPooling1D(),
    layers.Dropout(0.5),
    layers.Dense(64, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(1e-4)),
    layers.Dropout(0.4),
    layers.Dense(len(SELECTED), activation="softmax"),   # softmax output layer
])
model.build((None, MAX_LEN))
model.compile(optimizer=tf.keras.optimizers.Adam(5e-4),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.summary()

# rare emotions get a larger weight so the model does not ignore them
cnt = Counter(int(c) for c in ytr)
class_weight = {c: (len(ytr) / (len(SELECTED) * n)) ** 0.5 for c, n in cnt.items()}

hist = model.fit(
    Xtr, ytr, validation_data=(Xva, yva), epochs=25, batch_size=64,
    class_weight=class_weight,
    callbacks=[callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
               callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=1)],
)

# ----------------------------------------------------------------- 6. evaluation
loss, acc = model.evaluate(Xte, yte, verbose=0)
print(f"\nTEST ACCURACY: {acc:.3f}")
ypred = model.predict(Xte, verbose=0).argmax(axis=1)
print(classification_report(yte, ypred, target_names=SELECTED, zero_division=0))
from sklearn.metrics import f1_score
print(f"MACRO F1 (fair score, every emotion counts equally): {f1_score(yte, ypred, average='macro'):.3f}")

cm = confusion_matrix(yte, ypred)
plt.figure(figsize=(9, 8))
plt.imshow(cm, cmap="Blues")
plt.xticks(range(len(SELECTED)), SELECTED, rotation=60, ha="right")
plt.yticks(range(len(SELECTED)), SELECTED)
plt.title("Confusion matrix (test set)")
plt.colorbar()
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
plt.close()

plt.figure(figsize=(9, 3.5))
plt.subplot(1, 2, 1); plt.plot(hist.history["accuracy"], label="train"); plt.plot(hist.history["val_accuracy"], label="val"); plt.title("Accuracy"); plt.legend()
plt.subplot(1, 2, 2); plt.plot(hist.history["loss"], label="train"); plt.plot(hist.history["val_loss"], label="val"); plt.title("Loss"); plt.legend()
plt.tight_layout()
plt.savefig("training_curves.png", dpi=150)
plt.close()

# ----------------------------------------------------------------- 7. save for Flask
model.save("emotion_model.keras")
json.dump(word_index, open("word_index.json", "w"))
json.dump({"labels": SELECTED, "max_len": MAX_LEN, "padding": "pre"}, open("emotion_config.json", "w"))
print("Saved: emotion_model.keras, word_index.json, emotion_config.json")


# ----------------------------------------------------------------- demo
def predict(sentence, top=3):
    toks = preprocess(sentence)
    ids = [word_index.get(w, 1) for w in toks][:MAX_LEN]
    X = np.zeros((1, MAX_LEN), dtype="int32")
    if ids:
        X[0, MAX_LEN - len(ids):] = ids
    p = model.predict(X, verbose=0)[0]          # softmax probabilities (sum = 1)
    return [(SELECTED[i], round(float(p[i]), 3)) for i in p.argsort()[::-1][:top]]


print("\n=== DEMO PREDICTIONS ===")
for s in ["Rahul sees his friend unexpectedly and gasps.",
          "She cried alone at night after he left.",
          "I am so proud and happy, thank you everyone!",
          "How dare you shout at me like that!"]:
    print(s, "->", predict(s))