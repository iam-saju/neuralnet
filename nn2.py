import numpy as np


# ----------------------------------------------------------
# ACTIVATION FUNCTION + COST FUNCTION
# ----------------------------------------------------------

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(a):
    return a * (1 - a)

def cost(y_hat, y):
    # binary cross entropy
    losses = -((y * np.log(y_hat)) + (1 - y) * np.log(1 - y_hat))
    m = y.shape[1]
    return np.sum(losses) / m


# ----------------------------------------------------------
# NETWORK STRUCTURE
# ----------------------------------------------------------

n = [2, 3, 3, 1]   # [input, layer1, layer2, output]

W1 = np.random.randn(n[1], n[0])
W2 = np.random.randn(n[2], n[1])
W3 = np.random.randn(n[3], n[2])

b1 = np.random.randn(n[1], 1)
b2 = np.random.randn(n[2], 1)
b3 = np.random.randn(n[3], 1)


# ----------------------------------------------------------
# TRAINING DATA
# ----------------------------------------------------------

x = np.array([
    [150, 70],
    [254, 73],
    [312, 68],
    [120, 60],
    [154, 61],
    [212, 65],
    [216, 67],
    [145, 67],
    [184, 64],
    [130, 69],
])

a0 = x.T                     # shape: (2, 10)
m = a0.shape[1]

y = np.array([0,1,1,0,0,1,1,0,1,0]).reshape(1, m)   # shape (1,10)


# ----------------------------------------------------------
# FORWARD PASS (returns cache)
# ----------------------------------------------------------

def feed_forward(a0):
    z1 = W1 @ a0 + b1
    a1 = sigmoid(z1)

    z2 = W2 @ a1 + b2
    a2 = sigmoid(z2)

    z3 = W3 @ a2 + b3
    a3 = sigmoid(z3)

    cache = {
        "A0": a0,
        "Z1": z1, "A1": a1,
        "Z2": z2, "A2": a2,
        "Z3": z3, "A3": a3
    }

    return a3, cache


# ----------------------------------------------------------
# BACKPROP LAYER 3
# ----------------------------------------------------------

def backprop_layer_3(a3, y, cache):
    A2 = cache["A2"]

    dZ3 = (1/m) * (a3 - y)               # shape (1,m)
    dW3 = dZ3 @ A2.T                     # shape (1,3)
    db3 = np.sum(dZ3, axis=1, keepdims=True)

    dA2 = W3.T @ dZ3                     # shape (3,m)

    return dW3, db3, dA2


# ----------------------------------------------------------
# BACKPROP LAYER 2
# ----------------------------------------------------------

def backprop_layer_2(dA2, cache):
    A1 = cache["A1"]
    A2 = cache["A2"]
    Z2 = cache["Z2"]

    dZ2 = dA2 * sigmoid_derivative(A2)   # shape (3,m)
    dW2 = dZ2 @ A1.T                     # shape (3,3)
    db2 = np.sum(dZ2, axis=1, keepdims=True)

    dA1 = W2.T @ dZ2                     # shape (3,m)

    return dW2, db2, dA1


# ----------------------------------------------------------
# BACKPROP LAYER 1
# ----------------------------------------------------------

def backprop_layer_1(dA1, cache):
    A0 = cache["A0"]
    A1 = cache["A1"]

    dZ1 = dA1 * sigmoid_derivative(A1)   # shape (3,m)
    dW1 = dZ1 @ A0.T                     # shape (3,2)
    db1 = np.sum(dZ1, axis=1, keepdims=True)

    return dW1, db1


# ----------------------------------------------------------
# TRAINING LOOP
# ----------------------------------------------------------

def train():
    global W1, W2, W3, b1, b2, b3

    epochs = 2000
    alpha = 0.1
    costs = []

    for e in range(epochs):

        # 1. FORWARD
        y_hat, cache = feed_forward(a0)

        # 2. COST
        c = cost(y_hat, y)
        costs.append(c)

        # 3. BACKPROP
        dW3, db3, dA2 = backprop_layer_3(y_hat, y, cache)
        dW2, db2, dA1 = backprop_layer_2(dA2, cache)
        dW1, db1      = backprop_layer_1(dA1, cache)

        # 4. UPDATE
        W3 -= alpha * dW3
        W2 -= alpha * dW2
        W1 -= alpha * dW1

        b3 -= alpha * db3
        b2 -= alpha * db2
        b1 -= alpha * db1

        if e % 100 == 0:
            print(f"epoch {e} cost = {c:.4f}")

    return costs


# ----------------------------------------------------------
# RUN TRAINING
# ----------------------------------------------------------

costs = train()
