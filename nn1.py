import numpy as np


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def cost(y_hat, y):
    """
    y_hat should be a n^L x m matrix
    y should be a n^L x m matrix
    """
    # 1. losses is a n^L x m
    losses = -((y * np.log(y_hat)) + (1 - y) * np.log(1 - y_hat))

    m = y_hat.reshape(-1).shape[0]

    # 2. summing across axis = 1 means we sum across rows,
    #   making this a n^L x 1 matrix
    summed_losses = (1 / m) * np.sum(losses, axis=1)

    # 3. unnecessary, but useful if working with more than one node
    #   in output layer
    return np.sum(summed_losses)


n = [2, 3, 3, 1]
print("layer 0 / input layer size", n[0])
print("layer 1 size", n[1])
print("layer 2 size", n[2])
print("layer 3 size", n[3])


w1 = np.random.randn(n[1], n[0])
w2 = np.random.randn(n[2], n[1])
w3 = np.random.randn(n[3], n[2])
b1 = np.random.randn(n[1], 1)
b2 = np.random.randn(n[2], 1)
b3 = np.random.randn(n[3], 1)


print(w1)

# training data
x = np.array(
    [
        [150, 70],  # it's our boy Jimmy again! 150 pounds, 70 inches tall.
        [254, 73],
        [312, 68],
        [120, 60],
        [154, 61],
        [212, 65],
        [216, 67],
        [145, 67],
        [184, 64],
        [130, 69],
    ]
)
# transpose of matrix of the training examples
print(x)
x_t = x.T
print("transposed matrix of x", x_t)
a0 = x_t

# training labels
y = np.array(
    [
        0,  # whew, thank God Jimmy isn't at risk for cardiovascular disease.
        1,  # damn, this guy wasn't as lucky
        1,  # ok, this guy should have seen it coming. 5"8, 312 lbs isn't great.
        0,
        0,
        1,
        1,
        0,
        1,
        0,
    ]
)

# adjusting the matrx dimension of the labels
m = len(x)
y = y.reshape(n[3], m)

print(f"a1 shape{w1.shape}")


def feed_forward(a0: np.ndarray):
    # forward propagation
    # layer 1 calc that means from input to layer1 connections
    z1 = w1 @ a0 + b1
    assert z1.shape == (n[1], m)
    a1 = sigmoid(z1)

    # layer 2 calc
    z2 = w2 @ a1 + b2
    assert z2.shape == (n[2], m)
    a2 = sigmoid(z2)

    # layer 3 calculations
    z3 = w3 @ a2 + b3
    assert z3.shape == (n[3], m)
    a3 = sigmoid(z3)

    cache = {"A0": a1, "A1": a2, "A2": a3}

    return a3, cache


def backprop1(y_pred, y, m, a2, w3):
    a3 = y_pred
    # step 1. calculate dC/dZ3
    dc_dz3 = (1 / m) * (a3 - y)
    assert dc_dz3.shape == (n[3], m)

    dz3_dw3 = a2
    assert dz3_dw3.shape == (n[2], m)

    dc_dw3 = dc_dz3 @ dz3_dw3.T

    dc_db3 = np.sum(dc_dz3, axis=1, keepdims=True)
    assert dc_db3.shape == (n[3], 1)

    # propagator
    dz3_da2 = w3
    dc_da3 = w3.T @ dc_dz3
    assert dc_da3.shape == (n[2], m)

    return dc_dw3, dc_db3, dc_da2


def backprop2(prop_dc_da2, a1, a2, w2):
    # step 1. calculate dC/dZ2 = dC/dA2 * dA2/dZ2

    # use sigmoid derivation to arrive at this answer:
    #   sigmoid'(z) = sigmoid(z) * (1 - sigmoid(z))
    #     and if a = sigmoid(z), then sigmoid'(z) = a * (1 - a)
    da2_dz2 = a2 * (1 - a2)
    dc_dz2 = propagator_dc_da2 * da2_dz2
    assert dc_dz2.shape == (n[2], m)

    # step 2. calculate dC/dW2 = dC/dZ2 * dZ2/dW2
    dz2_dw2 = A1
    assert dz2_dw2.shape == (n[1], m)

    dc_dw2 = dc_dz2 @ dz2_dw2.T
    assert dc_dw2.shape == (n[2], n[1])

    # step 3. calculate dC/db2 = np.sum(dC/dZ2, axis=1, keepdims=True)
    dc_db2 = np.sum(dc_dw2, axis=1, keepdims=True)
    assert dc_db2.shape == (n[2], 1)

    # step 4. calculate propagator dC/dA1 = dC/dZ2 * dZ2/dA1
    dz2_da1 = W2
    dc_da1 = dz2_da1.T @ dc_dz2
    assert dc_da1.shape == (n[2], m)

    return dc_dw2, dc_b2, dc_da1


def backprop3(prop_dc_da1, a1, a0, w1):
    # step 1. calculate dC/dZ1 = dC/dA1 * dA1/dZ1

    # use sigmoid derivation to arrive at this answer:
    #   sigmoid'(z) = sigmoid(z) * (1 - sigmoid(z))
    #     and if a = sigmoid(z), then sigmoid'(z) = a * (1 - a)
    da1_dz1 = a1 * (1 - a1)
    dc_dz1 = prop_dc_da1 * da1_dz1

    assert dc_dz1.shape == (n[1], m)

    # step 2. calculate dC/dW1 = dC/dZ1 * dZ1/dW1
    dz1_dw1 = a0
    assert dz1_dw1.shape == (n[0], m)

    dc_dw1 = dc_dz1 @ dz1_dw1.T
    assert dc_dw1.shape == (n[1], n[0])

    # step 3. calculate dC/db1 = np.sum(dC/dZ1, axis=1, keepdims=True)
    dc_db1 = np.sum(dc_dw1, axis=1, keepdims=True)
    assert dc_db1.shape == (n[1], 1)

    return dc_dw1, dc_db1


def train():
    # must use global keyword in order to modify global variables
    W3 = w3
    W2 = w2
    W1 = w1
    global b3, b2, b1

    epochs = 1000  # training for 1000 iterations
    alpha = 0.1  # set learning rate to 0.1
    costs = []  # list to store costs

    for e in range(epochs):
        # 1. FEED FORWARD
        y_hat, cache = feed_forward(a0)

        # 2. COST CALCULATION
        error = cost(y_hat, y)
        costs.append(error)

        # 3. BACKPROP CALCULATIONS

        dC_dW3, dC_db3, dC_dA2 = backprop1(y_hat, y, m, cache["A2"], W3)

        dC_dW2, dC_db2, dC_dA1 = backprop2(dC_dA2, cache["A1"], cache["A2"], W2)

        dC_dW1, dC_db1 = backprop3(dC_dA1, cache["A1"], cache["A0"], W1)

        # 4. UPDATE WEIGHTS
        W3 = W3 - (alpha * dC_dW3)
        W2 = W2 - (alpha * dC_dW2)
        W1 = W1 - (alpha * dC_dW1)

        b3 = b3 - (alpha * dC_db3)
        b2 = b2 - (alpha * dC_db2)
        b1 = b1 - (alpha * dC_db1)

        if e % 20 == 0:
            print(f"epoch {e}: cost = {error:4f}")

    return costs


costs = train()


# errros
