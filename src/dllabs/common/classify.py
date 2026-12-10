"""Training and scoring a classifier, shared by the labs that need one."""
import torch
import torch.nn.functional as F


def train(model, images, labels, steps: int = 400, batch_size: int = 64, lr: float = 1e-3, seed: int = 0, augment=None, device="cpu", on_log=None):
    """Train with Adam on random batches. ``augment`` is applied to each batch of images if given."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    images, labels = images.to(device), labels.to(device)
    for step in range(1, steps + 1):
        chosen = torch.randint(0, len(images), (batch_size,), generator=g).to(device)
        batch = images[chosen] if augment is None else augment(images[chosen])
        loss = F.cross_entropy(model(batch), labels[chosen])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if on_log and (step % 50 == 0 or step == 1):
            on_log(step, loss.item())
    return model


@torch.no_grad()
def accuracy(model, images, labels, batch_size: int = 1000) -> float:
    device = next(model.parameters()).device
    right = sum((model(images[i:i + batch_size].to(device)).argmax(dim=1).cpu() == labels[i:i + batch_size]).sum().item() for i in range(0, len(images), batch_size))
    return right / len(images)
