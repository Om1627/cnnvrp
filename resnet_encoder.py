import numpy as np                       # loading the .npy file and making the random split
import torch                             # main deep-learning library
import torch.nn as nn                    # layers (Conv2d, BatchNorm2d, ...)
from torch.utils.data import Dataset, DataLoader   # standard way to feed data to a model


# ---------------------------------------------------------------
# 1. DATASET: wraps your (N, 5, 128, 128) array so PyTorch can read it
# ---------------------------------------------------------------
class ViARImageDataset(Dataset):
    def __init__(self, data, indices):
        self.data = data                 # the full array, shape (N, 5, 128, 128)
        self.indices = indices           # which instances belong to this split (train or test)

    def __len__(self):
        return len(self.indices)         # PyTorch asks "how many samples?" through this

    def __getitem__(self, i):
        real_idx = self.indices[i]                    # map position i to the instance's real index
        x = np.array(self.data[real_idx])             # copy one instance out of the memory-mapped file
        return torch.from_numpy(x)                    # numpy -> tensor, shape (5, 128, 128)


def make_splits(npy_path, train_frac=0.8, seed=42, batch_size=32):
    data = np.load(npy_path, mmap_mode="r")           # mmap = read from disk lazily, not all into RAM
    n = len(data)                                     # number of instances N

    rng = np.random.default_rng(seed)                 # seeded generator, so the split is reproducible
    perm = rng.permutation(n)                         # random ordering of 0..N-1
    n_train = int(train_frac * n)                     # 80% of N
    train_idx = perm[:n_train]                        # first 80% of the shuffled indices -> train
    test_idx = perm[n_train:]                         # remaining 20% -> test
    # Splitting by instance index means one instance never lands in both sets.

    train_ds = ViARImageDataset(data, train_idx)
    test_ds = ViARImageDataset(data, test_idx)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)    # reshuffle every epoch
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)     # fixed order for evaluation
    return train_loader, test_loader


# ---------------------------------------------------------------
# 2. RESIDUAL BLOCK: output = input + small learned correction
# ---------------------------------------------------------------
class ResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        # 3x3 conv with padding=1 keeps height and width unchanged.
        # bias=False because BatchNorm right after has its own shift term.
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)       # normalises activations, which stabilises training
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)         # keeps positives, zeroes negatives (non-linearity)

    def forward(self, x):
        identity = x                              # remember the input for the skip connection
        out = self.relu(self.bn1(self.conv1(x)))  # conv -> norm -> ReLU
        out = self.bn2(self.conv2(out))           # conv -> norm (no ReLU yet)
        out = out + identity                      # skip connection: add the original input back
        return self.relu(out)                     # final ReLU after the addition


# ---------------------------------------------------------------
# 3. THE CNN ENCODER (matches Appendix A.2 of the paper, but with 5 input channels)
# ---------------------------------------------------------------
class ViARCNN(nn.Module):
    def __init__(self, in_channels=5):
        super().__init__()

        # Stage 1: 7x7 conv, stride 2, 5 -> 128 channels.
        # padding=3 makes 128x128 shrink to exactly 64x64.
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 128, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )

        # Stage 2: one residual block at 128 channels (64x64 stays 64x64).
        self.block1 = ResBlock(128)

        # Stage 3: 3x3 conv, stride 2, 128 -> 256 channels (64x64 becomes 32x32).
        self.down = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )

        # Stage 4: two residual blocks at 256 channels (32x32 stays 32x32).
        self.block2 = ResBlock(256)
        self.block3 = ResBlock(256)

    def forward(self, x):                # x: (B, 5, 128, 128)
        x = self.stem(x)                 # (B, 128, 64, 64)
        x = self.block1(x)               # (B, 128, 64, 64)
        x = self.down(x)                 # (B, 256, 32, 32)
        x = self.block2(x)               # (B, 256, 32, 32)
        x = self.block3(x)               # (B, 256, 32, 32)
        return x                         # the feature map


# ---------------------------------------------------------------
# 4. FORWARD-PASS CHECK
# ---------------------------------------------------------------
if __name__ == "__main__":
    torch.manual_seed(0)                                       # reproducible weight initialisation
    device = "cuda" if torch.cuda.is_available() else "cpu"    # use the GPU if you have one

    train_loader, test_loader = make_splits("viar_dataset/channels_dataset.npy")
    print("train instances:", len(train_loader.dataset))
    print("test instances: ", len(test_loader.dataset))

    model = ViARCNN(in_channels=5).to(device)                  # build the network, move it to the device
    n_params = sum(p.numel() for p in model.parameters())      # count all learnable weights
    print(f"parameters: {n_params:,}")

    model.eval()                                               # eval mode: BatchNorm uses running stats
    with torch.no_grad():                                      # no gradients needed for a shape check
        batch = next(iter(train_loader)).to(device)            # grab one batch
        feat = model(batch)                                    # run the CNN
    print("input shape: ", tuple(batch.shape))                 # expect (B, 5, 128, 128)
    print("output shape:", tuple(feat.shape))                  # expect (B, 256, 32, 32)