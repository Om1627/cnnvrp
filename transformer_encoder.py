import torch
import torch.nn as nn

from resnet_encoder import ViARCNN
from bilinear_sampling import sample_node_features


class ViARTransformerEncoder(nn.Module):
    """
    CNN + bilinear sampling + Transformer encoder for ViAR.

    Inputs:
        image:       (B, 5, 128, 128)
        coords:      (B, N+1, 2), original depot/customer coordinates
                     in [0, 1], with the depot at index 0.
        norm_demands:(B, N+1), demands divided by vehicle capacity.
                     Depot demand should be 0.

    Output:
        node_embeddings: (B, N+1, 128)
    """

    def __init__(
        self,
        in_channels=5,
        embedding_dim=128,
        num_heads=8,
        num_layers=3,
        feedforward_dim=512,
        dropout=0.1,
        image_size=128,
        padding=4,
    ):
        super().__init__()

        if embedding_dim % num_heads != 0:
            raise ValueError("embedding_dim must be divisible by num_heads.")

        self.image_size = image_size
        self.padding = padding

        self.cnn = ViARCNN(in_channels=in_channels)

        # 256 visual features + x + y + normalized demand = 259 features.
        self.node_projection = nn.Linear(256 + 3, embedding_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            activation="relu",
            batch_first=True,
            norm_first=False,
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(embedding_dim),
        )

    def _coords_to_pixels(self, coords):
        """
        Convert original [0, 1] coordinates to the same pixel positions
        used by build_5ch_images.scale_coords_to_canvas().

        Returns:
            cols, rows: each with shape (B, N+1)
        """
        size = self.image_size
        padding = self.padding

        mins = coords.amin(dim=1, keepdim=True)
        maxs = coords.amax(dim=1, keepdim=True)
        normalized = (coords - mins) / (maxs - mins).clamp_min(1e-8)

        pixels = torch.round(
            padding + normalized * (size - 1 - 2 * padding)
        ).long()

        cols = pixels[..., 0]
        rows = (size - 1) - pixels[..., 1]

        return cols, rows

    def forward(self, image, coords, norm_demands):
        """
        Args:
            image:        (B, 5, 128, 128)
            coords:       (B, N+1, 2)
            norm_demands: (B, N+1)

        Returns:
            (B, N+1, 128) contextual node embeddings.
        """
        if image.ndim != 4:
            raise ValueError(
                f"image must have shape (B, C, H, W), got {tuple(image.shape)}"
            )

        if coords.ndim != 3 or coords.size(-1) != 2:
            raise ValueError(
                f"coords must have shape (B, N+1, 2), got {tuple(coords.shape)}"
            )

        if norm_demands.ndim != 2:
            raise ValueError(
                "norm_demands must have shape (B, N+1)."
            )

        if image.size(0) != coords.size(0) or coords.size(0) != norm_demands.size(0):
            raise ValueError("image, coords and norm_demands must have the same batch size.")

        if coords.size(1) != norm_demands.size(1):
            raise ValueError("coords and norm_demands must contain the same number of nodes.")

        # 1. Extract the spatial feature map from the five-channel image.
        feature_map = self.cnn(image)  # (B, 256, 32, 32)

        # 2. Convert coordinates to image pixel positions.
        cols, rows = self._coords_to_pixels(coords)

        # 3. Sample the CNN feature map at every depot/customer location.
        visual_features = sample_node_features(
            feature_map,
            cols,
            rows,
            img_size=self.image_size,
        )  # (B, N+1, 256)

        # 4. Combine visual features with coordinates and normalized demand.
        node_features = torch.cat(
            [
                visual_features,
                coords.float(),
                norm_demands.float().unsqueeze(-1),
            ],
            dim=-1,
        )  # (B, N+1, 259)

        # 5. Project node features to the Transformer embedding dimension.
        node_embeddings = self.node_projection(node_features)  # (B, N+1, 128)

        # 6. Contextualize all nodes using self-attention.
        node_embeddings = self.transformer(node_embeddings)  # (B, N+1, 128)

        return node_embeddings


if __name__ == "__main__":
    torch.manual_seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    batch_size = 4
    num_customers = 100

    image = torch.rand(batch_size, 5, 128, 128, device=device)
    coords = torch.rand(batch_size, num_customers + 1, 2, device=device)
    norm_demands = torch.rand(batch_size, num_customers + 1, device=device)
    norm_demands[:, 0] = 0.0

    model = ViARTransformerEncoder().to(device)
    model.eval()

    with torch.no_grad():
        embeddings = model(image, coords, norm_demands)

    num_params = sum(p.numel() for p in model.parameters())

    print("Input image shape:       ", tuple(image.shape))
    print("Input coordinates shape: ", tuple(coords.shape))
    print("Output embedding shape:  ", tuple(embeddings.shape))
    print(f"Total parameters:         {num_params:,}")
