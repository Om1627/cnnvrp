import argparse
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from scipy.ndimage import gaussian_filter


RED_CMAP = LinearSegmentedColormap.from_list("black_red", [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)])
BLUE_CMAP = LinearSegmentedColormap.from_list("black_blue", [(0.0, 0.0, 0.0), (0.0, 0.0, 1.0)])


def scale_coords_to_canvas(coords, size=128, padding=4):
    """
    Normalize coordinates per instance and map them to integer pixel
    coordinates within [padding, size - 1 - padding].

    Returns:
        normalized: (N + 1, 2) float32 array in [0, 1]
        cols: (N + 1,) int array of x pixel indices
        rows: (N + 1,) int array of y pixel indices
    """
    coords = np.asarray(coords, dtype=np.float32)
    mins = coords.min(axis=0)
    maxs = coords.max(axis=0)
    normalized = (coords - mins) / np.maximum(maxs - mins, 1e-8)

    pixels = np.rint(
        padding + normalized * (size - 1 - 2 * padding)
    ).astype(int)

    cols = pixels[:, 0]
    # Flip y so Cartesian y=1 (top) maps to top rows and y=0 (bottom) to bottom rows.
    rows = (size - 1) - pixels[:, 1]
    return normalized, cols, rows


def create_viar_image(coords, demands, capacity, size=128, padding=4, customer_radius=None):
    """
    Convert one CVRP instance into a five-channel ViAR image:
      Channel 0: Depot (Red) - 5x5 square with value 1.0
      Channel 1: Customers (Blue) - discs with intensity proportional to demand / capacity
      Channel 2: Demand density - Gaussian-smoothed demand field normalized to [0, 1]
      Channel 3: Depot distance - normalized pixel Euclidean distance to the depot
      Channel 4: Route pressure - local capacity pressure derived from smoothed demand

    Args:
        coords:   (N + 1, 2), depot first, then customers
        demands:  (N + 1,), depot demand = 0
        capacity: vehicle capacity Q
        size:     canvas width and height (default 128)
        padding:  border margin in pixels (default 4)
        customer_radius: disc radius in pixels (default: 1 for N >= 500, else 2)

    Returns:
        image: float32 array with shape (5, size, size)
        meta:  dict of scaling sanity-check metadata
    """
    sigma = 5

    coords = np.asarray(coords, dtype=np.float32)
    demands = np.asarray(demands, dtype=np.float32)

    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError("coords must have shape (N+1, 2)")
    if len(coords) != len(demands):
        raise ValueError("coords and demands must contain the same number of nodes")
    if capacity <= 0:
        raise ValueError("capacity must be positive")
    if 2 * padding >= size:
        raise ValueError("2 * padding must be smaller than size")

    num_customers = len(coords) - 1
    if customer_radius is None:
        customer_radius = 1 if num_customers >= 500 else 2

    # 1. Scale coordinates to 128x128 canvas with padding.
    normalized, cols, rows = scale_coords_to_canvas(coords, size=size, padding=padding)

    # Channel 0: Depot (Red).
    depot_ch = np.zeros((size, size), dtype=np.float32)
    cv2.rectangle(
        depot_ch,
        (int(cols[0]) - 2, int(rows[0]) - 2),
        (int(cols[0]) + 2, int(rows[0]) + 2),
        1.0,
        -1,
    )

    # Channel 1: Customers (Blue), brightness proportional to demand / capacity.
    # Draw lower-demand customers first so overlapping high-demand nodes stay visible.
    customer_ch = np.zeros((size, size), dtype=np.float32)
    customer_intensities = np.clip(demands[1:] / capacity, 0.0, 1.0)
    draw_order = np.argsort(customer_intensities, kind="stable") + 1

    for i in draw_order:
        intensity = float(customer_intensities[i - 1])
        cv2.circle(
            customer_ch,
            (int(cols[i]), int(rows[i])),
            customer_radius,
            intensity,
            -1,
        )

    # Sparse demand map for continuous landscapes.
    demand_map = np.zeros((size, size), dtype=np.float32)
    for i in range(1, len(coords)):
        demand_map[rows[i], cols[i]] += demands[i] / capacity

    # Channel 2: Smoothed demand density (normalized to [0, 1]).
    smoothed_demand = gaussian_filter(demand_map, sigma=sigma)
    density_ch = smoothed_demand / (smoothed_demand.max() + 1e-8)

    # Channel 3: Normalized Euclidean distance from every pixel to the depot.
    yy, xx = np.mgrid[0:size, 0:size]
    distance = np.sqrt((xx - cols[0]) ** 2 + (yy - rows[0]) ** 2)
    max_distance = max(
        np.sqrt((x - cols[0]) ** 2 + (y - rows[0]) ** 2)
        for x in (0, size - 1)
        for y in (0, size - 1)
    )
    depot_distance_ch = (distance / (max_distance + 1e-8)).astype(np.float32)

    # Channel 4: Route pressure (Eq. 3 in ViAR Appendix A.1, using unnormalized L_dem).
    route_pressure_ch = np.clip(
        (2.0 * np.pi * (sigma ** 2) * smoothed_demand) / 4.0,
        0.0,
        1.0,
    ).astype(np.float32)

    image = np.stack(
        [depot_ch, customer_ch, density_ch, depot_distance_ch, route_pressure_ch],
        axis=0,
    ).astype(np.float32)

    unique_customer_pixels = len(np.unique(np.column_stack((rows[1:], cols[1:])), axis=0))
    meta = {
        "cols": cols,
        "rows": rows,
        "normalized": normalized,
        "customer_radius": customer_radius,
        "unique_customer_pixels": unique_customer_pixels,
        "num_customers": num_customers,
    }
    return image, meta


def run_sanity_checks(image, meta, size=128, padding=4):
    """Validate coordinate scaling bounds and 5-channel tensor invariants."""
    cols, rows = meta["cols"], meta["rows"]
    assert image.shape == (5, size, size), f"Unexpected shape: {image.shape}"
    assert image.dtype == np.float32, f"Unexpected dtype: {image.dtype}"
    assert np.isfinite(image).all(), "Image contains NaN or Inf"
    assert image.min() >= 0.0 and image.max() <= 1.0, (
        f"Channel values out of [0, 1]: [{image.min()}, {image.max()}]"
    )
    assert cols.min() >= padding and cols.max() <= size - 1 - padding, "X pixels outside padded canvas"
    assert rows.min() >= padding and rows.max() <= size - 1 - padding, "Y pixels outside padded canvas"
    assert image[0].max() == 1.0, "Depot channel (Red) is empty"
    assert image[1].max() > 0.0, "Customer channel (Blue) is empty"
    assert image[2].max() > 0.0, "Demand density channel is empty"
    assert image[3].min() == 0.0 and np.isclose(image[3].max(), 1.0, atol=1e-4), (
        "Depot distance channel should span [0, 1]"
    )


def build_red_blue_rgb(depot_ch, customer_ch, normalize_blue_for_display=True):
    """Compose an RGB image with Red=depot, Green=0, Blue=customers."""
    rgb = np.zeros((*depot_ch.shape, 3), dtype=np.float32)
    rgb[..., 0] = np.clip(depot_ch, 0.0, 1.0)
    if normalize_blue_for_display and customer_ch.max() > 0:
        # Scale display brightness relative to max demand intensity while keeping pure blue hue.
        blue = np.clip(customer_ch / customer_ch.max(), 0.0, 1.0)
    else:
        blue = np.clip(customer_ch, 0.0, 1.0)
    # Keep the depot marker pure red in the combined display preview.
    rgb[..., 2] = np.where(depot_ch > 0.0, 0.0, blue)
    return rgb


def visualize_scaling_sanity_check(
    coords, demands, capacity, image, meta, instance_name,
    size=128, padding=4, save_path=None, show=True
):
    """
    Sanity check plot comparing original coordinates against the 128x128 scaled
    pixel coordinates and the rendered Red-depot / Blue-customer map.
    """
    cols, rows = meta["cols"], meta["rows"]
    customer_demands = demands[1:]
    norm_demands = np.clip(customer_demands / capacity, 0.0, 1.0)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), facecolor="#111111")
    for ax in axes:
        ax.set_facecolor("#000000")
        ax.tick_params(colors="white")
        for spine in ax.spines.values():
            spine.set_color("#555555")

    # Panel 1: Original continuous coordinates (Blue customers, Red depot).
    axes[0].scatter(
        coords[1:, 0], coords[1:, 1],
        c=norm_demands, cmap=BLUE_CMAP, vmin=0, vmax=max(norm_demands.max(), 1e-6),
        s=12, alpha=0.9, label="Customers (blue ~ demand)"
    )
    axes[0].scatter(
        coords[0, 0], coords[0, 1],
        color="red", marker="s", s=80, zorder=5, label="Depot (red)"
    )
    axes[0].set_title("Original Coordinates", color="white")
    axes[0].set_xlabel("x", color="white")
    axes[0].set_ylabel("y", color="white")
    axes[0].set_aspect("equal")
    axes[0].legend(loc="upper right", facecolor="#1a1a1a", edgecolor="#555555", labelcolor="white", fontsize=8)

    # Panel 2: Scaled integer pixel coordinates on 128x128 canvas with padding guide.
    axes[1].scatter(
        cols[1:], rows[1:],
        c=norm_demands, cmap=BLUE_CMAP, vmin=0, vmax=max(norm_demands.max(), 1e-6),
        s=12, alpha=0.9
    )
    axes[1].scatter(cols[0], rows[0], color="red", marker="s", s=80, zorder=5)
    pad_rect = plt.Rectangle(
        (padding, padding),
        size - 1 - 2 * padding,
        size - 1 - 2 * padding,
        fill=False, edgecolor="#666666", linestyle="--", linewidth=1, label=f"padding={padding}"
    )
    axes[1].add_patch(pad_rect)
    axes[1].set_xlim(-0.5, size - 0.5)
    axes[1].set_ylim(size - 0.5, -0.5)
    axes[1].set_title(
        f"Scaled {size}x{size} Pixels ({meta['unique_customer_pixels']}/{meta['num_customers']} unique)",
        color="white"
    )
    axes[1].set_xlabel("col (x)", color="white")
    axes[1].set_ylabel("row (y)", color="white")
    axes[1].set_aspect("equal")
    axes[1].legend(loc="upper right", facecolor="#1a1a1a", edgecolor="#555555", labelcolor="white", fontsize=8)

    # Panel 3: Rendered Channels 0 (Red Depot) + 1 (Blue Customers).
    rgb_preview = build_red_blue_rgb(image[0], image[1], normalize_blue_for_display=True)
    axes[2].imshow(rgb_preview, origin="upper")
    axes[2].set_title(
        f"Rendered Red/Blue Channels (r={meta['customer_radius']})",
        color="white"
    )
    axes[2].set_xlabel("col (x)", color="white")
    axes[2].set_ylabel("row (y)", color="white")

    fig.suptitle(
        f"128x128 Scaling Sanity Check: {instance_name} "
        f"(raw customer intensity [{image[1][image[1] > 0].min():.4f}, {image[1].max():.4f}])",
        color="white", fontsize=12
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    if save_path is not None:
        fig.savefig(save_path, dpi=150, facecolor=fig.get_facecolor())
        print(f"Saved scaling sanity-check plot to: {save_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)


def show_five_channels(image, instance_name, save_path=None, show=True):
    """
    Visualize all 5 channels in a single horizontal row matching Figure 1 of the ViAR paper,
    preserving the specified channel colors (Red depot, Blue customers, viridis landscapes).
    """
    fig, axes = plt.subplots(1, 5, figsize=(16, 3.6), facecolor="white")
    for ax in axes:
        ax.set_facecolor("black")
        ax.set_xticks([])
        ax.set_yticks([])

    blue_vmax = float(image[1].max()) if image[1].max() > 0 else 1.0
    rp_vmax = float(image[4].max()) if image[4].max() > 0 else 1.0

    panels = [
        (image[0], RED_CMAP, 0.0, 1.0, "Depot (Red)"),
        (image[1], BLUE_CMAP, 0.0, blue_vmax, f"Customers (Blue, max={blue_vmax:.3f})"),
        (image[2], "viridis", 0.0, 1.0, "Demand density"),
        (image[3], "viridis", 0.0, 1.0, "Depot distance"),
        (image[4], "viridis", 0.0, rp_vmax, f"Route pressure (max={rp_vmax:.3f})"),
    ]

    for ax, (channel, cmap, vmin, vmax, title) in zip(axes, panels):
        ax.imshow(channel, cmap=cmap, vmin=vmin, vmax=vmax, origin="upper")
        ax.set_title(title, fontsize=11, pad=8, color="black")

    fig.suptitle(f"ViAR 5-Channel Representation ({instance_name})", fontsize=12, color="black")
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.90])
    if save_path is not None:
        fig.savefig(save_path, dpi=180, facecolor=fig.get_facecolor(), bbox_inches="tight")
        print(f"Saved 5-channel visualization to: {save_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)


def load_npz_dataset(npz_path):
    """Load instances from an .npz archive with keys depot, locations, demands, capacities."""
    data = np.load(npz_path, allow_pickle=False)
    required = {"depot", "locations", "demands", "capacities"}
    missing = required - set(data.files)
    if missing:
        raise KeyError(f"Missing keys in {npz_path}: {sorted(missing)}")

    depots = np.asarray(data["depot"], dtype=np.float32)
    locations = np.asarray(data["locations"], dtype=np.float32)
    demands_arr = np.asarray(data["demands"], dtype=np.float32)
    capacities = np.asarray(data["capacities"], dtype=np.float32)

    instances = []
    num_instances = len(depots)
    for idx in range(num_instances):
        depot = depots[idx].reshape(1, 2)
        customers = locations[idx]
        cust_demands = demands_arr[idx]
        capacity = float(capacities[idx]) if capacities.ndim > 0 else float(capacities)

        coords = np.vstack((depot, customers))
        demands = np.concatenate(([0.0], cust_demands)).astype(np.float32)
        instances.append((f"instance_{idx:04d}", coords, demands, capacity))
    return instances


def load_json_dataset(input_dir):
    """Fallback loader for directories containing instance_XXXX.json files."""
    json_files = sorted(input_dir.glob("instance_*.json"))
    if not json_files:
        raise FileNotFoundError(f"No instance_*.json files found in '{input_dir}'.")

    instances = []
    for json_path in json_files:
        with json_path.open("r") as f:
            data = json.load(f)
        depot = np.asarray(data["depot"], dtype=np.float32).reshape(1, 2)
        customers = np.asarray(data["customers"], dtype=np.float32)
        customer_demands = np.asarray(data["demands"], dtype=np.float32)
        capacity = float(data["capacity"])

        coords = np.vstack((depot, customers))
        demands = np.concatenate(([0.0], customer_demands)).astype(np.float32)
        instances.append((json_path.stem, coords, demands, capacity))
    return instances


def main():
    parser = argparse.ArgumentParser(
        description="Convert CVRP dataset (.npz or JSON folder) into 5-channel 128x128 images."
    )
    parser.add_argument(
        "--input",
        default="original_instance_data.npz",
        help="Path to .npz dataset file or directory containing instance_*.json files",
    )
    parser.add_argument(
        "--output-dir",
        default="viar_dataset",
        help="Directory for generated 5-channel arrays and sanity-check plots",
    )
    parser.add_argument("--size", type=int, default=128, help="Canvas width and height")
    parser.add_argument("--padding", type=int, default=4, help="Canvas border padding in pixels")
    parser.add_argument(
        "--customer-radius",
        type=int,
        default=None,
        help="Customer disc radius in pixels (default: 1 for N>=500, else 2)",
    )
    parser.add_argument(
        "--sanity-index",
        type=int,
        default=0,
        help="Instance index for the 128x128 scaling sanity-check visualization",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed for picking the final random datapoint to visualize",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Save plots to output-dir without opening interactive matplotlib windows",
    )
    parser.add_argument(
        "--no-combined",
        action="store_true",
        help="Do not create the combined channels_dataset.npy file",
    )
    parser.add_argument(
        "--visualize-only",
        action="store_true",
        help="Skip regenerating .npy files if already present and only show/save visualizations",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if input_path.is_file() and input_path.suffix.lower() == ".npz":
        instances = load_npz_dataset(input_path)
    elif input_path.is_dir():
        instances = load_json_dataset(input_path)
    else:
        raise FileNotFoundError(f"Input path '{input_path}' must be an existing .npz file or directory.")

    num_instances = len(instances)
    print(f"Loaded {num_instances} instances from '{input_path}'.")

    combined_path = output_dir / "channels_dataset.npy"
    combined = None
    use_memmap = False

    if not args.visualize_only:
        if not args.no_combined:
            try:
                if combined_path.exists():
                    combined_path.unlink()
                combined = np.lib.format.open_memmap(
                    combined_path,
                    mode="w+",
                    dtype=np.float32,
                    shape=(num_instances, 5, args.size, args.size),
                )
                use_memmap = True
            except OSError:
                combined = np.empty((num_instances, 5, args.size, args.size), dtype=np.float32)

        sanity_idx = args.sanity_index % num_instances
        sanity_payload = None
        unique_pixel_ratios = []

        for idx, (name, coords, demands, capacity) in enumerate(instances):
            image, meta = create_viar_image(
                coords,
                demands,
                capacity,
                size=args.size,
                padding=args.padding,
                customer_radius=args.customer_radius,
            )
            run_sanity_checks(image, meta, size=args.size, padding=args.padding)
            unique_pixel_ratios.append(meta["unique_customer_pixels"] / max(meta["num_customers"], 1))

            individual_path = output_dir / f"{name}_channels.npy"
            np.save(individual_path, image)

            if combined is not None:
                combined[idx] = image

            if idx == sanity_idx:
                sanity_payload = (name, coords, demands, capacity, image, meta)

            if (idx + 1) % 25 == 0 or idx + 1 == num_instances:
                print(f"Processed {idx + 1}/{num_instances} instances")

        if combined is not None:
            if use_memmap:
                combined.flush()
            else:
                tmp_combined_path = output_dir / "channels_dataset.tmp.npy"
                np.save(tmp_combined_path, combined)
                try:
                    tmp_combined_path.replace(combined_path)
                except PermissionError:
                    print(
                        f"Warning: '{combined_path}' is locked by another process (e.g., OneDrive sync); "
                        f"saved combined array to '{tmp_combined_path}' instead."
                    )
                    combined_path = tmp_combined_path
            print(f"Combined dataset saved to: {combined_path}")
            print(f"Combined shape: ({num_instances}, 5, {args.size}, {args.size})")

        avg_unique = 100.0 * float(np.mean(unique_pixel_ratios))
        print(f"Sanity checks passed for all {num_instances} instances (mean unique customer pixels: {avg_unique:.2f}%).")
    else:
        sanity_idx = args.sanity_index % num_instances
        s_name, s_coords, s_demands, s_cap = instances[sanity_idx]
        s_img = np.load(output_dir / f"{s_name}_channels.npy")
        _, s_meta = create_viar_image(
            s_coords, s_demands, s_cap,
            size=args.size, padding=args.padding, customer_radius=args.customer_radius,
        )
        run_sanity_checks(s_img, s_meta, size=args.size, padding=args.padding)
        sanity_payload = (s_name, s_coords, s_demands, s_cap, s_img, s_meta)

    # Sanity-check visualization after scaling to 128x128
    s_name, s_coords, s_demands, s_cap, s_img, s_meta = sanity_payload
    visualize_scaling_sanity_check(
        s_coords,
        s_demands,
        s_cap,
        s_img,
        s_meta,
        s_name,
        size=args.size,
        padding=args.padding,
        save_path=output_dir / "sanity_check_scaled_128x128.png",
        show=not args.no_show,
    )

    # Finally, visualize one random datapoint across all 5 channels
    rng = np.random.default_rng(args.seed)
    rand_idx = int(rng.integers(0, num_instances))
    rand_name = instances[rand_idx][0]
    rand_image = np.load(output_dir / f"{rand_name}_channels.npy")
    print(f"Visualizing random datapoint [{rand_idx}]: {rand_name}")
    show_five_channels(
        rand_image,
        rand_name,
        save_path=output_dir / f"random_sample_{rand_name}_5channels.png",
        show=not args.no_show,
    )


if __name__ == "__main__":
    main()
