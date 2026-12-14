import torch
import torch.nn as nn


# ---------------------------------------------------------------
# 1. RESIDUAL BLOCK: output = input + small learned correction
# ---------------------------------------------------------------
class ResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()

        # 3x3 conv with padding=1 keeps height and width unchanged.
        # bias=False because BatchNorm right after has its own shift term.
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)

        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + identity
        return self.relu(out)


# ---------------------------------------------------------------
# 2. THE CNN ENCODER
# Input:  (B, 5, 128, 128)
# Output: (B, 256, 32, 32)
# ---------------------------------------------------------------
class ViARCNN(nn.Module):
    def __init__(self, in_channels=5):
        super().__init__()

        # Stage 1: 7x7 conv, stride 2, input channels -> 128 channels.
        # 128x128 becomes 64x64.
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 128, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )

        # Stage 2: one residual block at 128 channels.
        self.block1 = ResBlock(128)

        # Stage 3: 3x3 conv, stride 2, 128 -> 256 channels.
        # 64x64 becomes 32x32.
        self.down = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )

        # Stage 4: two residual blocks at 256 channels.
        self.block2 = ResBlock(256)
        self.block3 = ResBlock(256)

    def forward(self, x):
        # x: (B, 5, 128, 128)
        x = self.stem(x)       # (B, 128, 64, 64)
        x = self.block1(x)     # (B, 128, 64, 64)
        x = self.down(x)       # (B, 256, 32, 32)
        x = self.block2(x)     # (B, 256, 32, 32)
        x = self.block3(x)     # (B, 256, 32, 32)
        return x               # feature map


# ---------------------------------------------------------------
# 3. FORWARD-PASS CHECK (uses dummy input; no dataset loading)
# ---------------------------------------------------------------
if __name__ == "__main__":
    torch.manual_seed(0)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = ViARCNN(in_channels=5).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params:,}")

    # Dummy input checks the architecture without loading any dataset.
    dummy_input = torch.randn(1, 5, 128, 128).to(device)

    model.eval()
    with torch.no_grad():
        features = model(dummy_input)

    print("Input shape:", tuple(dummy_input.shape))
    print("Output shape:", tuple(features.shape))
