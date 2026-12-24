"""Train a CNN to label the city from pixels; generate zombie sprites with a GAN."""

import argparse
import os

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf
from tensorflow import keras
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from classical import ARTIFACTS
from environment import ZombieSurvivalEnv


CLASSES = ("ground", "wall", "safe zone", "supply", "survivor", "zombie")
PALETTE = np.array([[48, 59, 70], [102, 114, 124], [44, 136, 95],
                    [226, 181, 76], [123, 200, 107], [213, 99, 99]], dtype=np.float32) / 255
TILE_SIZE = 8


def board_labels(state):
    env = ZombieSurvivalEnv
    board = np.zeros((env.SIZE, env.SIZE), dtype=np.int32)
    for tile in env.WALLS:
        board[tile] = 1
    board[env.SAFE_ZONE] = 2
    for index, tile in enumerate(env.SUPPLIES):
        if int(state[4]) & (1 << index):
            board[tile] = 3
    board[tuple(state[:2])] = 4
    board[tuple(state[2:4])] = 5
    return board


def render_board(board, rng=None):
    """Create a compact RGB observation from the game-world sprite palette."""
    image = np.repeat(np.repeat(PALETTE[board], TILE_SIZE, axis=0), TILE_SIZE, axis=1)
    image = image.copy()
    if rng is not None:
        image += rng.normal(0, 0.045, image.shape).astype(np.float32)
        image *= rng.uniform(0.85, 1.15)
    return np.clip(image, 0, 1)


def synthetic_scene(rng):
    board = np.zeros((7, 7), dtype=np.int32)
    cells = rng.choice(49, size=12, replace=False)
    board.flat[cells[:7]] = 1
    board.flat[cells[7]] = 2
    board.flat[cells[8:10]] = 3
    board.flat[cells[10]] = 4
    board.flat[cells[11]] = 5
    return render_board(board, rng), board


def train_vision(seed=7):
    keras.utils.set_random_seed(seed)
    rng = np.random.default_rng(seed)
    ARTIFACTS.mkdir(exist_ok=True)
    images, labels = map(np.stack, zip(*(synthetic_scene(rng) for _ in range(480))))
    inputs = keras.Input((56, 56, 3))
    x = keras.layers.Conv2D(16, 3, padding="same", activation="relu")(inputs)
    x = keras.layers.MaxPooling2D(2)(x)
    x = keras.layers.Conv2D(32, 3, padding="same", activation="relu")(x)
    x = keras.layers.MaxPooling2D(4)(x)
    logits = keras.layers.Conv2D(len(CLASSES), 1)(x)
    model = keras.Model(inputs, logits)
    model.compile(optimizer=keras.optimizers.Adam(0.003),
                  loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True))
    weights = np.array([1, 2, 6, 4, 6, 6], dtype=np.float32)
    for _ in range(160):
        batch = rng.choice(400, 16)
        model.train_on_batch(images[batch], labels[batch], sample_weight=weights[labels[batch]])
    model.save(ARTIFACTS / "vision.keras")
    predicted = model(images[400:], training=False).numpy().argmax(axis=-1)
    print("Vision held-out tile accuracy:", float(np.mean(predicted == labels[400:])))
    for index, name in enumerate(CLASSES):
        actual, found = labels[400:] == index, predicted == index
        iou = np.sum(actual & found) / max(1, np.sum(actual | found))
        print(f"  {name}: IoU {iou:.3f}")

    initial, _ = ZombieSurvivalEnv().reset()
    sample = render_board(board_labels(initial))
    prediction = model(sample[None], training=False).numpy()[0].argmax(axis=-1)
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(sample)
    axes[0].set_title("RGB observation")
    axes[1].imshow(PALETTE[prediction])
    axes[1].set_title("CNN segmentation")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(ARTIFACTS / "vision_demo.png", dpi=130)
    plt.close(fig)


def detection_boxes(model, state):
    """Convert the tile segmentation into bounding boxes in grid coordinates."""
    image = render_board(board_labels(state))
    predicted = model(image[None], training=False).numpy()[0].argmax(axis=-1)
    return [(int(row), int(col), CLASSES[predicted[row, col]])
            for row, col in np.argwhere(predicted >= 3)]


def real_sprite(rng):
    """Procedural 16x16 zombie-face sprites used as the GAN's training distribution."""
    y, x = np.mgrid[:16, :16]
    center_x = rng.uniform(7, 8)
    center_y = rng.uniform(7, 8)
    face = (((x - center_x) / rng.uniform(5, 6.5)) ** 2 +
            ((y - center_y) / rng.uniform(6, 7)) ** 2 < 1).astype(np.float32)
    for eye in (5, 10):
        eye_x = int(eye + rng.integers(-1, 2))
        face[5:7, eye_x:eye_x + 2] = 0.15
    face[10:12, 6:10] = 0.15
    return np.clip(face + rng.normal(0, 0.03, face.shape), 0, 1)[..., None].astype(np.float32)


def train_gan(steps=1200, seed=7):
    keras.utils.set_random_seed(seed)
    rng = np.random.default_rng(seed)
    ARTIFACTS.mkdir(exist_ok=True)
    generator = keras.Sequential([
        keras.Input((32,)), keras.layers.Dense(4 * 4 * 32, use_bias=False),
        keras.layers.BatchNormalization(), keras.layers.ReLU(),
        keras.layers.Reshape((4, 4, 32)),
        keras.layers.Conv2DTranspose(32, 4, strides=2, padding="same", use_bias=False),
        keras.layers.BatchNormalization(), keras.layers.ReLU(),
        keras.layers.Conv2DTranspose(16, 4, strides=2, padding="same", use_bias=False),
        keras.layers.BatchNormalization(), keras.layers.ReLU(),
        keras.layers.Conv2D(1, 3, padding="same", activation="sigmoid"),
    ])
    discriminator = keras.Sequential([
        keras.Input((16, 16, 1)), keras.layers.Conv2D(16, 4, strides=2, padding="same"),
        keras.layers.LeakyReLU(0.2), keras.layers.Conv2D(32, 4, strides=2, padding="same"),
        keras.layers.LeakyReLU(0.2), keras.layers.Flatten(), keras.layers.Dense(1),
    ])
    g_optimizer = keras.optimizers.Adam(0.0004, beta_1=0.5)
    d_optimizer = keras.optimizers.Adam(0.0002, beta_1=0.5)
    loss_fn = keras.losses.BinaryCrossentropy(from_logits=True)

    @tf.function
    def update(real, latent):
        with tf.GradientTape() as d_tape, tf.GradientTape() as g_tape:
            generated = generator(latent, training=True)
            real_logits = discriminator(real, training=True)
            fake_logits = discriminator(generated, training=True)
            d_loss = loss_fn(tf.fill(tf.shape(real_logits), 0.9), real_logits) + loss_fn(tf.zeros_like(fake_logits), fake_logits)
            g_loss = loss_fn(tf.ones_like(fake_logits), fake_logits)
        d_optimizer.apply_gradients(zip(d_tape.gradient(d_loss, discriminator.trainable_variables), discriminator.trainable_variables))
        g_optimizer.apply_gradients(zip(g_tape.gradient(g_loss, generator.trainable_variables), generator.trainable_variables))
        return d_loss, g_loss

    for _ in range(steps):
        real = np.stack([real_sprite(rng) for _ in range(32)])
        latent = rng.normal(size=(32, 32)).astype(np.float32)
        d_loss, g_loss = update(real, latent)
    generator.save(ARTIFACTS / "zombie_generator.keras")
    generated = generator(rng.normal(size=(8, 32)).astype(np.float32), training=False).numpy()
    fig, axes = plt.subplots(2, 8, figsize=(11, 3))
    for i in range(8):
        axes[0, i].imshow(real_sprite(rng).squeeze(), cmap="gray", vmin=0, vmax=1)
        axes[1, i].imshow(generated[i].squeeze(), cmap="gray", vmin=0, vmax=1)
        axes[0, i].axis("off")
        axes[1, i].axis("off")
    fig.suptitle("Procedural training sprites (top) | GAN outputs (bottom)")
    fig.tight_layout()
    fig.savefig(ARTIFACTS / "gan_gallery.png", dpi=130)
    plt.close(fig)
    print(f"GAN final losses: discriminator={float(d_loss):.3f}, generator={float(g_loss):.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--component", choices=["cnn", "gan", "both"], default="both")
    parser.add_argument("--gan-steps", type=int, default=1200)
    args = parser.parse_args()
    if args.component in ("cnn", "both"):
        train_vision()
    if args.component in ("gan", "both"):
        train_gan(args.gan_steps)
