import torch
from rebayes.core.quantities import AtomicQuantity, Quantity


def get_cost_metric(accuracy: Quantity) -> Quantity:
    def compute_cost_accuracy(batch, space, **kwargs):
        prediction = accuracy(batch, space="log", **kwargs)
        predicted_path = prediction["path"]

        target = batch[1].to(predicted_path.device)
        target_path = target[..., 0]
        target_weights = target[..., 1]

        predicted_cost = (predicted_path * target_weights).sum(dim=-1)  # (B,)
        target_cost = (target_path * target_weights).sum(dim=-1)  # (B,)

        same = torch.isclose(predicted_cost, target_cost, atol=1e-4).float()
        return same

    return AtomicQuantity(compute_cost_accuracy)
