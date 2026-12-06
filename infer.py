"""Quick inference check using a trained best_model.pth."""

import argparse
from pathlib import Path

import torch
from torchvision import datasets, transforms

from model import SimpleCNN


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="Run inference with best_model.pth")
    parser.add_argument("--weights", type=Path, default=Path("./output/best_model.pth"))
    parser.add_argument("--data-dir", type=Path, default=Path("./data"))
    parser.add_argument("--num-samples", type=int, default=5)
    args = parser.parse_args()

    if not args.weights.exists():
        raise FileNotFoundError(f"Weights not found: {args.weights}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SimpleCNN().to(device)
    model.load_state_dict(torch.load(args.weights, map_location=device, weights_only=True))
    model.eval()

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    test_set = datasets.MNIST(root=args.data_dir, train=False, download=True, transform=transform)

    for idx in range(args.num_samples):
        image, label = test_set[idx]
        logits = model(image.unsqueeze(0).to(device))
        pred = logits.argmax(dim=1).item()
        print(f"Sample #{idx}: True={label}, Predicted={pred}")


if __name__ == "__main__":
    main()
