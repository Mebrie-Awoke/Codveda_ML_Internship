"""Level 3, Task 3: Feed-forward neural network for MNIST digit classification."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

OUTPUT_DIR = Path(__file__).resolve().parent


def main():
    tf.keras.utils.set_random_seed(42)

    # Keras downloads MNIST once and caches it locally for later runs.
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    model = keras.Sequential([
        layers.Input(shape=(28, 28)),
        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.30),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.20),
        layers.Dense(10, activation="softmax"),
    ], name="mnist_feed_forward_classifier")

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=3, restore_best_weights=True
    )
    history = model.fit(
        x_train, y_train,
        validation_split=0.1,
        epochs=15,
        batch_size=128,
        callbacks=[early_stop],
        verbose=1,
    )

    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_accuracy:.4f}")

    model_path = OUTPUT_DIR / "mnist_classifier.keras"
    model.save(model_path)
    print(f"Trained model saved to: {model_path}")

    plt.figure(figsize=(8, 5))
    plt.plot(history.history["loss"], label="Training loss")
    plt.plot(history.history["val_loss"], label="Validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("MNIST Neural Network – Training and Validation Loss")
    plt.legend()
    plt.tight_layout()
    loss_path = OUTPUT_DIR / "training_validation_loss.png"
    plt.savefig(loss_path, dpi=160)
    print(f"Loss chart saved to: {loss_path}")

    predictions = np.argmax(model.predict(x_test[:12], verbose=0), axis=1)
    plt.figure(figsize=(10, 5))
    for i in range(12):
        plt.subplot(3, 4, i + 1)
        plt.imshow(x_test[i], cmap="gray")
        plt.title(f"Pred: {predictions[i]} | True: {y_test[i]}")
        plt.axis("off")
    plt.tight_layout()
    sample_path = OUTPUT_DIR / "sample_predictions.png"
    plt.savefig(sample_path, dpi=160)
    print(f"Sample predictions saved to: {sample_path}")


if __name__ == "__main__":
    main()
