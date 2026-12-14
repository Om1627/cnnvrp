import torch
import torch.nn.functional as F


def pixels_to_grid(cols, rows, img_size=128):
    x = (cols.float() + 0.5) / img_size * 2 - 1
    y = (rows.float() + 0.5) / img_size * 2 - 1
    grid = torch.stack([x, y], dim=-1)
    return grid.unsqueeze(1)


def sample_node_features(feat, cols, rows, img_size=128):
    grid = pixels_to_grid(cols, rows, img_size)
    out = F.grid_sample(feat, grid, mode="bilinear",
                        padding_mode="border", align_corners=False)
    return out.squeeze(2).transpose(1, 2)