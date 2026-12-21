import torch.nn as nn

LATENT_DIM = 100


class Generator(nn.Module):
    """DCGAN generator: (N, 100, 1, 1) noise -> (N, 1, 28, 28) image in [-1, 1]."""

    def __init__(self, latent_dim=LATENT_DIM, features=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, features * 4, 7, 1, 0, bias=False),  # 7x7
            nn.BatchNorm2d(features * 4),
            nn.ReLU(True),
            nn.ConvTranspose2d(features * 4, features * 2, 4, 2, 1, bias=False),  # 14x14
            nn.BatchNorm2d(features * 2),
            nn.ReLU(True),
            nn.ConvTranspose2d(features * 2, 1, 4, 2, 1, bias=False),  # 28x28
            nn.Tanh(),
        )

    def forward(self, z):
        return self.net(z)
