# Level 3 – Task 3: Neural Networks with TensorFlow/Keras

## Dataset
Uses the MNIST handwritten digit dataset supplied through `tensorflow.keras.datasets`. Keras downloads and caches the dataset automatically the first time the script runs. No manual CSV download is required.

- 60,000 training images and 10,000 test images
- Grayscale images of 28 × 28 pixels
- Ten classes representing digits 0–9

## Architecture and training
1. Loads MNIST and normalizes pixel values from 0–255 to 0–1.
2. Flattens each 28 × 28 image into an input vector.
3. Builds a feed-forward network with two ReLU hidden layers, dropout, and a 10-class softmax output.
4. Trains with Adam and sparse categorical cross-entropy, using a validation split and early stopping.
5. Evaluates test loss and accuracy.
6. Saves the trained model, training/validation loss chart, and example predictions.

## Folder structure

```
Task3/
├── Data/
├── Neural_network.py
└── README.md
```

## Run

```bash
python Neural_network.py
```

Install dependencies from the repository root with `pip install -r LEVEL3/requirements.txt`. TensorFlow requires a supported Python version; Python 3.10–3.12 is recommended.

## Generated outputs
- `mnist_classifier.keras`
- `training_validation_loss.png`
- `sample_predictions.png`

**Internship:** Codveda Technologies  
**Level:** 3  
**Task:** 3 – Neural Networks with TensorFlow/Keras
