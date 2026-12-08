
import torch

def dense_layer_forward(inputs: torch.Tensor, weight_matrix: torch.Tensor,
                        biases: torch.Tensor, nonlinear: bool) -> torch.Tensor:

    weight_matrix = weight_matrix.to(dtype=inputs.dtype, device=inputs.device)
    biases = biases.to(dtype=inputs.dtype, device=inputs.device)

    output = torch.matmul(weight_matrix, inputs) + biases

    if nonlinear:
        output = torch.tanh(output)

    return output
