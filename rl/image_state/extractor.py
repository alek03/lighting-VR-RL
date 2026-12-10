import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class PositionImageExtractor(BaseFeaturesExtractor):
    """Learned position embedding, added to every image grid cell.

    obs = [x, y, z, (context,) image...], where image is the grid cells one after another,
    each with `channels` values (layer 19, 4x4 grid: 16 cells x 768).
    Everything before the image (position, plus context if used) goes through pos_encoder.
    """

    def __init__(self, observation_space, features_dim=256, channels=768, cell_dim=64):
        super().__init__(observation_space, features_dim)
        self.channels = channels
        self.n_cells = observation_space.shape[0] // channels                     # 12291 // 768 = 16 cells
        self.pos_dim = observation_space.shape[0] - self.n_cells * channels       # 3 (position), or 10 with context

        # Position encoder: [x, y, z (+ context)] -> one value per image channel
        self.pos_encoder = nn.Sequential(
            nn.Linear(self.pos_dim, 64),
            nn.ReLU(),
            nn.Linear(64, channels),
        )

        # Same small layer applied to every cell: 768 -> 64
        self.cell_encoder = nn.Sequential(
            nn.Linear(channels, cell_dim),
            nn.ReLU(),
        )

        # Join the cells and compress: 16 * 64 = 1024 -> 256
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.n_cells * cell_dim, features_dim),
            nn.ReLU(),
        )

    def forward(self, obs):
        position = obs[:, :self.pos_dim]                                        # (batch, 3 or 10)
        image = obs[:, self.pos_dim:].view(-1, self.n_cells, self.channels)     # (batch, 16, 768)

        pos = self.pos_encoder(position)                              # (batch, 768)
        cells = image + pos.unsqueeze(1)                              # (batch, 16, 768): same pos added to each cell

        cells = self.cell_encoder(cells)                              # (batch, 16, 64)
        return self.head(cells)                                       # (batch, 256)
