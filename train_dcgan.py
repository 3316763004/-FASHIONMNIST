import argparse
import json
import logging
import math
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision import datasets, transforms, utils
from tqdm import tqdm


class Generator(nn.Module):
    """DCGAN Generator for Fashion MNIST."""

    def __init__(self, latent_dim: int, feature_maps: int = 64) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.feature_maps = feature_maps

        self.project = nn.Sequential(
            nn.Linear(latent_dim, feature_maps * 4 * 7 * 7, bias=False),
            nn.BatchNorm1d(feature_maps * 4 * 7 * 7),
            nn.ReLU(inplace=True),
        )

        self.net = nn.Sequential(
            nn.ConvTranspose2d(feature_maps * 4, feature_maps * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feature_maps * 2),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(feature_maps * 2, feature_maps, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feature_maps),
            nn.ReLU(inplace=True),
            nn.Conv2d(feature_maps, 1, 3, 1, 1),
            nn.Tanh(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.project(z)
        x = x.view(z.size(0), self.feature_maps * 4, 7, 7)
        return self.net(x)


class Discriminator(nn.Module):
    """DCGAN Discriminator for Fashion MNIST."""

    def __init__(self, feature_maps: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, feature_maps, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(feature_maps, feature_maps * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feature_maps * 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(feature_maps * 2, 1, 7, 1, 0, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        return out.view(-1, 1)


def initialize_weights(module: nn.Module) -> None:
    """Custom weight initialization as described in the DCGAN paper."""

    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
        nn.init.normal_(module.weight.data, 0.0, 0.02)
        if getattr(module, "bias", None) is not None:
            nn.init.constant_(module.bias.data, 0.0)
    elif isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)):
        nn.init.normal_(module.weight.data, 1.0, 0.02)
        nn.init.constant_(module.bias.data, 0.0)


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(preferred: str | None = None) -> torch.device:
    if preferred:
        device = torch.device(preferred)
        return device

    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():  # type: ignore[attr-defined]
        return torch.device("mps")
    return torch.device("cpu")


def setup_logging(output_dir: Path) -> logging.Logger:
    log_dir = output_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "training.log"

    logger = logging.getLogger("dcgan")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    for handler in list(logger.handlers):
        logger.removeHandler(handler)

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")

    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    return logger


def save_sample_images(
    generator: Generator,
    fixed_noise: torch.Tensor,
    epoch: int,
    samples_dir: Path,
    device: torch.device,
) -> Path:
    generator.eval()
    with torch.no_grad():
        fake_images = generator(fixed_noise.to(device)).cpu()
    generator.train()

    nrow = int(math.sqrt(fake_images.size(0)))
    nrow = max(nrow, 1)

    grid = utils.make_grid(fake_images, nrow=nrow, normalize=True, value_range=(-1, 1))
    samples_dir.mkdir(parents=True, exist_ok=True)
    output_path = samples_dir / f"epoch_{epoch:03d}.png"
    utils.save_image(grid, output_path)
    return output_path


def train(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logging(output_dir)
    logger.info("Starting Fashion MNIST DCGAN training")
    logger.info("Hyperparameters:\n%s", json.dumps(vars(args), indent=2))

    set_random_seed(args.seed)
    device = choose_device(args.device)
    logger.info("Using device: %s", device)

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),
        ]
    )

    data_root = Path(args.data_root)
    dataset = datasets.FashionMNIST(root=data_root, train=True, transform=transform, download=True)

    num_workers = min(max(args.num_workers, 0), os.cpu_count() or 0)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        drop_last=True,
    )

    generator = Generator(args.latent_dim, args.generator_feature_maps).to(device)
    discriminator = Discriminator(args.discriminator_feature_maps).to(device)

    generator.apply(initialize_weights)
    discriminator.apply(initialize_weights)

    criterion = nn.BCEWithLogitsLoss()
    optimizer_g = optim.Adam(generator.parameters(), lr=args.learning_rate, betas=(args.beta1, args.beta2))
    optimizer_d = optim.Adam(discriminator.parameters(), lr=args.learning_rate, betas=(args.beta1, args.beta2))

    fixed_noise = torch.randn(args.num_sample_images, args.latent_dim, device=device)

    tensorboard_dir = output_dir / "tensorboard"
    writer: SummaryWriter | None = None
    if not args.disable_tensorboard:
        writer = SummaryWriter(log_dir=str(tensorboard_dir))
        logger.info("TensorBoard logging enabled at %s", tensorboard_dir)

    samples_dir = output_dir / "samples"
    models_dir = output_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    global_step = 0
    real_label = 1.0
    fake_label = 0.0

    for epoch in range(1, args.epochs + 1):
        generator.train()
        discriminator.train()

        progress = tqdm(dataloader, desc=f"Epoch {epoch}/{args.epochs}", leave=False)

        running_loss_g = 0.0
        running_loss_d = 0.0

        for real_images, _ in progress:
            real_images = real_images.to(device)
            batch_size = real_images.size(0)

            # Train Discriminator
            optimizer_d.zero_grad(set_to_none=True)

            label_real = torch.full((batch_size, 1), real_label, dtype=torch.float, device=device)
            output_real = discriminator(real_images)
            loss_real = criterion(output_real, label_real)

            noise = torch.randn(batch_size, args.latent_dim, device=device)
            fake_images = generator(noise)
            label_fake = torch.full((batch_size, 1), fake_label, dtype=torch.float, device=device)
            output_fake = discriminator(fake_images.detach())
            loss_fake = criterion(output_fake, label_fake)

            loss_d = (loss_real + loss_fake) * 0.5
            loss_d.backward()
            optimizer_d.step()

            # Train Generator
            optimizer_g.zero_grad(set_to_none=True)
            label_gen = torch.full((batch_size, 1), real_label, dtype=torch.float, device=device)
            output_gen = discriminator(fake_images)
            loss_g = criterion(output_gen, label_gen)
            loss_g.backward()
            optimizer_g.step()

            running_loss_d += loss_d.item()
            running_loss_g += loss_g.item()
            global_step += 1

            if writer is not None:
                writer.add_scalar("Loss/Discriminator", loss_d.item(), global_step)
                writer.add_scalar("Loss/Generator", loss_g.item(), global_step)

            progress.set_postfix({"D_loss": f"{loss_d.item():.4f}", "G_loss": f"{loss_g.item():.4f}"})

        avg_loss_d = running_loss_d / len(dataloader)
        avg_loss_g = running_loss_g / len(dataloader)
        logger.info("Epoch %d/%d | D loss: %.4f | G loss: %.4f", epoch, args.epochs, avg_loss_d, avg_loss_g)

        if writer is not None:
            writer.add_scalar("Epoch/D_loss", avg_loss_d, epoch)
            writer.add_scalar("Epoch/G_loss", avg_loss_g, epoch)

        if epoch % args.sample_every == 0 or epoch == 1:
            sample_path = save_sample_images(generator, fixed_noise, epoch, samples_dir, device)
            logger.info("Saved sample images to %s", sample_path)
            if writer is not None:
                generator.eval()
                with torch.no_grad():
                    sample_images = generator(fixed_noise.to(device)).cpu()
                generator.train()
                sample_grid = utils.make_grid(
                    sample_images,
                    nrow=int(math.sqrt(sample_images.size(0))) or 1,
                    normalize=True,
                    value_range=(-1, 1),
                )
                writer.add_image("Samples", sample_grid, global_step)

    checkpoint = {
        "generator_state_dict": generator.state_dict(),
        "discriminator_state_dict": discriminator.state_dict(),
        "args": vars(args),
        "epochs": args.epochs,
    }
    checkpoint_path = models_dir / "dcgan_checkpoint.pth"
    torch.save(checkpoint, checkpoint_path)
    torch.save(generator.state_dict(), models_dir / "generator_final.pth")
    torch.save(discriminator.state_dict(), models_dir / "discriminator_final.pth")
    logger.info("Saved model checkpoint to %s", checkpoint_path)

    if writer is not None:
        writer.close()

    logger.info("Training complete")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a DCGAN on the Fashion MNIST dataset")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=128, help="Mini-batch size")
    parser.add_argument("--latent-dim", type=int, default=100, help="Latent vector dimensionality")
    parser.add_argument("--learning-rate", type=float, default=2e-4, help="Learning rate for Adam optimizer")
    parser.add_argument("--beta1", type=float, default=0.5, help="Beta1 hyperparameter for Adam")
    parser.add_argument("--beta2", type=float, default=0.999, help="Beta2 hyperparameter for Adam")
    parser.add_argument("--generator-feature-maps", type=int, default=64, help="Base feature maps for generator")
    parser.add_argument("--discriminator-feature-maps", type=int, default=64, help="Base feature maps for discriminator")
    parser.add_argument("--data-root", type=str, default="./data", help="Dataset storage directory")
    parser.add_argument("--output-dir", type=str, default="./outputs", help="Directory for logs, models, and samples")
    parser.add_argument("--num-workers", type=int, default=4, help="Dataloader worker processes")
    parser.add_argument("--sample-every", type=int, default=5, help="Save generated samples every N epochs")
    parser.add_argument("--num-sample-images", type=int, default=64, help="Number of images in sample grid")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--device", type=str, default=None, help="Force a specific device (cpu, cuda, mps)")
    parser.add_argument(
        "--disable-tensorboard",
        action="store_true",
        help="Disable TensorBoard logging",
    )

    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
