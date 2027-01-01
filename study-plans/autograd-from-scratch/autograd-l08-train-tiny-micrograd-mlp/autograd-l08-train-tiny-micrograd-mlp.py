import torch


def train_tiny_micrograd_mlp(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    weights: list[torch.Tensor],
    biases: list[torch.Tensor],
    learning_rate: float,
    steps: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    list[torch.Tensor],
    list[torch.Tensor],
    list[torch.Tensor],
]:
    """
    Returns final predictions, final loss, trained weights, trained biases, and pre-update loss history.
    """
    dtype = inputs.dtype
    device = inputs.device

    x = inputs.detach().to(device=device, dtype=dtype)
    y = targets.detach().to(device=device, dtype=dtype).reshape(-1)

    trained_weights = [
        w.detach().to(device=device, dtype=dtype).clone() for w in weights
    ]
    trained_biases = [
        b.detach().to(device=device, dtype=dtype).clone() for b in biases
    ]

    def forward() -> list[torch.Tensor]:
        activations = [x]
        h = x
        for w, b in zip(trained_weights, trained_biases):
            h = torch.tanh(h @ w.T + b)
            activations.append(h)
        return activations

    loss_history: list[torch.Tensor] = []

    for _ in range(steps):
        activations = forward()
        preds = activations[-1].reshape(-1)
        diff = preds - y
        loss = (diff * diff).sum()
        loss_history.append(loss.clone())

        # Backpropagate manually from output layer to first layer
        grad_h = (2.0 * diff).reshape_as(activations[-1])
        grad_weights: list[torch.Tensor] = [torch.empty(0)] * len(trained_weights)
        grad_biases: list[torch.Tensor] = [torch.empty(0)] * len(trained_biases)

        for idx in range(len(trained_weights) - 1, -1, -1):
            h_curr = activations[idx + 1]
            h_prev = activations[idx]
            w = trained_weights[idx]
            b = trained_biases[idx]

            # dL/dZ = dL/dH * (1 - tanh^2(Z))
            delta = grad_h * (1.0 - h_curr * h_curr)

            grad_weights[idx] = delta.T @ h_prev
            grad_biases[idx] = delta.sum(dim=0).reshape_as(b)
            grad_h = delta @ w

        # Simultaneous gradient descent update
        for w, gw in zip(trained_weights, grad_weights):
            w.sub_(learning_rate * gw)
        for b, gb in zip(trained_biases, grad_biases):
            b.sub_(learning_rate * gb)

    final_activations = forward()
    final_preds = final_activations[-1].reshape(-1)
    final_diff = final_preds - y
    final_loss = (final_diff * final_diff).sum()

    return (
        final_preds,
        final_loss,
        trained_weights,
        trained_biases,
        loss_history,
    )
