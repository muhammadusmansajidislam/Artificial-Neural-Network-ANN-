# Artificial-Neural-Network-ANN-
This Python code develops an Artificial Neural Network (ANN) using Scikit-Learn's MLPClassifier for a binary classification problem.
# ==============================
# Install Required Package
# ==============================
import sys
import subprocess

try:
    from sklearn.neural_network import MLPClassifier
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "scikit-learn"])
    from sklearn.neural_network import MLPClassifier

# ==============================
# Import Libraries
# ==============================
import numpy as np
import matplotlib.pyplot as plt

# ==============================
# Create Dataset
# ==============================
X = np.array([
    [1, 2, 3],
    [2, 1, 0],
    [3, 2, 1],
    [0, 1, 2],
    [4, 3, 4],
    [5, 4, 5],
    [6, 5, 6],
    [7, 6, 7]
])

y = np.array([0, 1, 0, 1, 0, 1, 0, 1])

# ==============================
# Train ANN Model
# Architecture:
# 3 Inputs -> 5 Hidden Neurons -> 1 Output
# ==============================
ann_model = MLPClassifier(
    hidden_layer_sizes=(5,),
    activation='logistic',
    solver='lbfgs',
    max_iter=1000,
    random_state=42
)

ann_model.fit(X, y)

# ==============================
# Model Information
# ==============================
print("ANN Model Summary")
print("-" * 30)
print("Number of Layers:", ann_model.n_layers_)
print("Number of Inputs:", X.shape[1])
print("Hidden Neurons:", 5)
print("Number of Outputs:", ann_model.n_outputs_)
print("Training Accuracy:", round(ann_model.score(X, y), 4))

# ==============================
# Prediction
# ==============================
new_data = np.array([[2, 3, 1]])

probability = ann_model.predict_proba(new_data)
prediction = ann_model.predict(new_data)

print("\nPrediction Results")
print("-" * 30)
print("Input:", new_data)
print("Probability [Class0, Class1]:")
print(probability)
print("Predicted Class:", prediction[0])

# ==============================
# ANN Architecture Graph
# ==============================
layers = ["Input Layer", "Hidden Layer", "Output Layer"]
neurons = [3, 5, 1]

plt.figure(figsize=(7,5))
plt.bar(layers, neurons)
plt.title("Artificial Neural Network Architecture")
plt.ylabel("Number of Neurons")
plt.show()
