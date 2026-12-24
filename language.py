"""Word vector experiments and an LSTM command interpreter for the survivor."""

import json
import os
import re

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
from tensorflow import keras

from classical import ARTIFACTS


LABELS = ("escape", "balanced", "avoid")
MAX_LENGTH = 12
COMMANDS = {
    "escape": ["find the safe zone", "head to safety", "reach the exit", "escape the city",
               "get to the safe house", "leave quickly", "run to safety", "exit immediately",
               "go straight to shelter", "get out of the city", "reach shelter fast"],
    "balanced": ["collect supplies", "gather food and escape", "find resources", "pick up food",
                 "collect the crates", "gather the supplies", "bring food to safety", "loot the city",
                 "find both supply crates", "stock up on resources", "resupply before leaving"],
    "avoid": ["avoid zombies", "stay away from enemies", "keep distance from undead",
              "avoid danger", "stay clear of zombies", "keep away from the zombie",
              "take a safe route away from enemies", "avoid being caught", "keep a safe distance",
              "stay away from infected", "do not approach zombies"],
}
HELD_OUT = [("escape to the safe zone", "escape"), ("go to shelter quickly", "escape"),
            ("find food and supplies", "balanced"), ("pick up both crates", "balanced"),
            ("stay away from zombies", "avoid"), ("avoid the undead", "avoid")]


def tokenize(text):
    return re.findall(r"[a-z]+", text.lower())


def vocabulary():
    words = sorted({word for examples in COMMANDS.values() for text in examples for word in tokenize(text)})
    return {"<pad>": 0, "<unk>": 1, **{word: i + 2 for i, word in enumerate(words)}}


def encode(text, vocab):
    words = [vocab.get(word, 1) for word in tokenize(text)[:MAX_LENGTH]]
    return words + [0] * (MAX_LENGTH - len(words))


def train_embeddings(vocab, method, rng):
    """Learn context relationships using the CBOW or Skip-Gram prediction objective."""
    examples = []
    for sentences in COMMANDS.values():
        for sentence in sentences:
            tokens = [vocab[word] for word in tokenize(sentence)]
            for i, word in enumerate(tokens):
                context = tokens[max(0, i - 2):i] + tokens[i + 1:i + 3]
                if method == "cbow":
                    examples.append((context + [0] * (4 - len(context)), word))
                else:
                    examples.extend(([word], neighbour) for neighbour in context)

    x, y = map(np.array, zip(*examples))
    inputs = keras.Input((x.shape[1],), dtype="int32")
    layer = keras.layers.Embedding(len(vocab), 16, mask_zero=True)
    pooled = keras.layers.GlobalAveragePooling1D()(layer(inputs))
    outputs = keras.layers.Dense(len(vocab), activation="softmax")(pooled)
    model = keras.Model(inputs, outputs)
    model.compile(optimizer=keras.optimizers.Adam(0.01), loss="sparse_categorical_crossentropy")
    for _ in range(180):
        batch = rng.choice(len(x), 32)
        model.train_on_batch(x[batch], y[batch])
    weights = layer.get_weights()[0]
    np.save(ARTIFACTS / f"{method}_embeddings.npy", weights)
    return weights


def cosine_similarity(a, b):
    return float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-8))


def train_language(seed=7):
    keras.utils.set_random_seed(seed)
    rng = np.random.default_rng(seed)
    ARTIFACTS.mkdir(exist_ok=True)
    vocab = vocabulary()
    cbow = train_embeddings(vocab, "cbow", rng)
    train_embeddings(vocab, "skipgram", rng)
    examples = [(text, LABELS.index(label)) for label, phrases in COMMANDS.items() for text in phrases]
    # Generate short variants from the training phrases with optional command prefixes.
    training = [(prefix + text, label) for text, label in examples for prefix in ("", "please ", "now ")]
    x = np.array([encode(text, vocab) for text, _ in training])
    y = np.array([label for _, label in training])
    inputs = keras.Input((MAX_LENGTH,), dtype="int32")
    embedding = keras.layers.Embedding(len(vocab), 16, weights=[cbow], mask_zero=True)(inputs)
    hidden = keras.layers.LSTM(24)(embedding)
    outputs = keras.layers.Dense(len(LABELS), activation="softmax")(hidden)
    model = keras.Model(inputs, outputs)
    model.compile(optimizer=keras.optimizers.Adam(0.008), loss="sparse_categorical_crossentropy")
    for _ in range(220):
        batch = rng.choice(len(x), 24)
        model.train_on_batch(x[batch], y[batch])
    model.save(ARTIFACTS / "commands.keras")
    (ARTIFACTS / "vocab.json").write_text(json.dumps(vocab, indent=2), encoding="utf-8")
    predictions = model(np.array([encode(text, vocab) for text, _ in HELD_OUT]), training=False).numpy()
    correct = 0
    for (text, expected), vector in zip(HELD_OUT, predictions):
        predicted = LABELS[int(vector.argmax())]
        correct += predicted == expected
        print(f"{text!r}: {predicted} (expected {expected})")
    print(f"Held-out accuracy: {correct}/{len(HELD_OUT)}")
    print("CBOW similarity, food/supplies:", round(cosine_similarity(cbow[vocab['food']], cbow[vocab['supplies']]), 3))


def interpret(text):
    vocab = json.loads((ARTIFACTS / "vocab.json").read_text(encoding="utf-8"))
    if not any(word in vocab for word in tokenize(text)):
        raise ValueError("No known words in the command. Try 'find supplies' or 'avoid zombies'.")
    model = keras.models.load_model(ARTIFACTS / "commands.keras", compile=False)
    probabilities = model(np.array([encode(text, vocab)]), training=False).numpy()[0]
    index = int(probabilities.argmax())
    return LABELS[index], float(probabilities[index])


if __name__ == "__main__":
    train_language()
