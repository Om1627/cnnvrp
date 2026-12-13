# ViAR / CNN-VRP (`cnnvrp`)

A repository for converting Capacitated Vehicle Routing Problem (CVRP) instances into **5-channel 2D image tensors** (following the ViAR — Vision-based/Visual representation for VRP — formulation) for downstream CNN/vision-based models.

---

## Current Repository Contents

| File | Size | Description |
| :--- | :--- | :--- |
| `original_instance_data.npz` | ~788 KB | Raw dataset containing 100 CVRP instances (1 depot + 1,000 customers each). |
| `make_channels_from_dataset.py` | 527 lines | Preprocessing, 5-channel tensor generation, sanity-checking, and visualization script. |

> **Current Status:** The repository currently implements **data ingestion, 5-channel spatial encoding, validation, and visualization**. Model architectures, training loops, and route decoding/evaluation scripts have not been added yet.

---

## Dataset (`original_instance_data.npz`)

The `.npz` archive contains 100 CVRP instances stored as `float32` arrays:

- `depot`: shape `(100, 2)` — depot $(x, y)$ coordinates in `[0.0098, 0.9964]`
- `locations`: shape `(100, 1000, 2)` — 1,000 customer $(x, y)$ coordinates per instance in `[3.59e-06, 1.0000]`
- `demands`: shape `(100, 1000)` — customer demands in `[1.0, 9.0]`
- `capacities`: shape `(100,)` — vehicle capacity $Q = 150.0$ for all instances

`make_channels_from_dataset.py` also supports a fallback JSON directory format (`instance_XXXX.json` with keys `depot`, `customers`, `demands`, `capacity`).

---

## 5-Channel Image Pipeline (`make_channels_from_dataset.py`)

### 1. Coordinate Scaling (`scale_coords_to_canvas`)
- Per-instance min-max normalization maps all node coordinates (depot + customers) to $[0, 1]^2$.
- Coordinates are rounded to integer pixels within `[padding, size - 1 - padding]` (defaults: `size=128`, `padding=4`).
- The $y$-axis is flipped so Cartesian $y = 1$ maps to the top image rows and $y = 0$ maps to the bottom rows.

### 2. Tensor Construction (`create_viar_image`)
Each instance is converted into a `float32` tensor of shape `(5, 128, 128)` with values in `[0.0, 1.0]` (using Gaussian smoothing $\sigma = 5$ and `customer_radius = 1` when $N \ge 500$, else `2`):

| Channel | Name | Encoding |
| :---: | :--- | :--- |
| **0** | **Depot (Red)** | $5 \times 5$ filled square of value `1.0` centered at the depot pixel. |
| **1** | **Customers (Blue)** | Filled circles of radius `customer_radius` with intensity $\text{clip}(\text{demand} / Q, 0, 1)$. Lower-demand nodes are drawn first so overlapping higher-demand nodes remain visible. |
| **2** | **Demand Density** | Sparse pixel map of $\text{demand} / Q$ smoothed with a Gaussian filter ($\sigma = 5$) and normalized by its maximum to $[0, 1]$. |
| **3** | **Depot Distance** | Euclidean pixel distance from every pixel to the depot, normalized to $[0, 1]$ by the maximum corner distance. |
| **4** | **Route Pressure** | Local capacity pressure computed from the unnormalized smoothed demand $L_{\text{dem}}$: $\text{clip}\!\left(\frac{2\pi \sigma^2 L_{\text{dem}}}{4}, 0, 1\right)$ (ViAR Appendix A.1, Eq. 3). |

### 3. Validation & Visualization
- **`run_sanity_checks`**: Verifies shape `(5, size, size)`, `float32` dtype, finite values in `[0.0, 1.0]`, padded pixel bounds, non-empty channels 0–2, and `[0, 1]` span for channel 3. Also tracks the mean percentage of unique customer pixels after discretization.
- **`visualize_scaling_sanity_check`**: Generates a 3-panel dark-themed plot comparing original continuous coordinates, scaled integer pixels (with padding box and unique-pixel count), and the rendered Red/Blue preview (`sanity_check_scaled_128x128.png`).
- **`show_five_channels`**: Renders all 5 channels side-by-side (`random_sample_<name>_5channels.png`) using Red, Blue, and `viridis` colormaps.

---

## Usage

Run from inside `cnnvrp/`:

```bash
# Generate 5-channel .npy files and save plots without opening GUI windows
python make_channels_from_dataset.py --no-show

# Custom input/output and reproducible random sample visualization
python make_channels_from_dataset.py --input original_instance_data.npz --output-dir viar_dataset --seed 42 --no-show

# Re-run visualizations only from already generated .npy files
python make_channels_from_dataset.py --visualize-only --no-show
```

### Generated Outputs (in `--output-dir`, default `viar_dataset/`)
- `instance_XXXX_channels.npy`: Individual `(5, 128, 128)` `float32` tensor per instance.
- `channels_dataset.npy`: Combined `(N, 5, 128, 128)` `float32` array (written via `numpy.lib.format.open_memmap`, with fallback to `channels_dataset.tmp.npy` if the target file is locked, e.g., by OneDrive sync).
- `sanity_check_scaled_128x128.png`: Coordinate-scaling sanity-check figure.
- `random_sample_instance_XXXX_5channels.png`: 5-channel overview figure for a randomly selected instance.
