import numpy as np


class MLP:
    def __init__(self, seed, hidden=16):
        # Initialize the shared weights and biases.
        rng = np.random.default_rng(seed)
        self.params = [
            rng.normal(0, np.sqrt(2 / 6), (6, hidden)),
            np.zeros(hidden, dtype=np.float64),
            rng.normal(0, np.sqrt(1 / hidden), (hidden, 1)),
            np.zeros(1, dtype=np.float64),
        ]

    def forward(self, inputs, mask):
        # Score each candidate with the same network.
        w1, b1, w2, b2 = self.params
        hidden = np.maximum(inputs @ w1 + b1, 0)
        logits = (hidden @ w2 + b2).squeeze(-1)

        # Mask unavailable cities and stabilize softmax.
        if not mask.any(axis=1).all():
            raise ValueError('Each decision needs at least one candidate')
        logits = np.where(mask, logits, -np.inf)
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        return probs, hidden

    def loss(self, probs, labels):
        # Cross-entropy of the reference decisions.
        selected = probs[np.arange(len(labels)), labels]
        return -np.log(np.maximum(selected, 1e-30)).mean()

    def gradients(self, inputs, mask, labels):
        # Differentiate softmax and cross-entropy together.
        probs, hidden = self.forward(inputs, mask)
        error = probs.copy()
        error[np.arange(len(labels)), labels] -= 1
        error = error.reshape(-1, 1) / len(labels)

        # Backpropagate through the shared ReLU layer.
        flat_hidden = hidden.reshape(-1, hidden.shape[-1])
        flat_inputs = inputs.reshape(-1, inputs.shape[-1])
        hidden_error = (error @ self.params[2].T) * (flat_hidden > 0)

        grad_w1 = flat_inputs.T @ hidden_error
        grad_b1 = hidden_error.sum(axis=0)
        grad_w2 = flat_hidden.T @ error
        grad_b2 = error.sum(axis=0)
        grads = [grad_w1, grad_b1, grad_w2, grad_b2]
        return self.loss(probs, labels), grads


class Optimizer:
    names = ('SGD', 'Momentum', 'Adam', 'RMSprop', 'AdaGrad')

    def __init__(self, name, params, lr=0.01):
        # Allocate only the state needed by this optimizer.
        if name not in self.names:
            raise ValueError('Unknown optimizer')
        self.name = name
        self.lr = lr
        self.step = 0
        self.first = []
        self.second = []

        if name in ('Momentum', 'Adam'):
            self.first = [np.zeros_like(param) for param in params]
        if name in ('Adam', 'RMSprop', 'AdaGrad'):
            self.second = [np.zeros_like(param) for param in params]

    def update(self, params, grads):
        # Apply one update to every weight and bias.
        momentum = 0.9
        beta1 = 0.9
        beta2 = 0.999
        decay = 0.9
        eps = 1e-8
        self.step += 1

        for i, (param, grad) in enumerate(zip(params, grads)):
            if self.name == 'SGD':
                # Use the current gradient.
                update = grad
            elif self.name == 'Momentum':
                # Accumulate velocity.
                self.first[i] = momentum * self.first[i] + grad
                update = self.first[i]
            elif self.name == 'Adam':
                # Estimate both moments and correct their bias.
                self.first[i] = beta1 * self.first[i] + (1 - beta1) * grad
                self.second[i] = beta2 * self.second[i] + (1 - beta2) * grad ** 2
                mean = self.first[i] / (1 - beta1 ** self.step)
                variance = self.second[i] / (1 - beta2 ** self.step)
                update = mean / (np.sqrt(variance) + eps)
            elif self.name == 'RMSprop':
                # Track a moving average of squared gradients.
                self.second[i] = decay * self.second[i] + (1 - decay) * grad ** 2
                update = grad / (np.sqrt(self.second[i]) + eps)
            elif self.name == 'AdaGrad':
                # Accumulate all squared gradients.
                self.second[i] += grad ** 2
                update = grad / (np.sqrt(self.second[i]) + eps)

            param -= self.lr * update
