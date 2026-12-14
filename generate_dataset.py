import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import time

import numpy as np
from pyvrp import Model
from pyvrp.stop import MaxRuntime

from build_5ch_images import (
    create_viar_image,
    run_sanity_checks,
    show_five_channels,
    visualize_scaling_sanity_check,
)


DEFAULT_CAPACITIES = {20: 30.0, 50: 40.0, 100: 50.0}
DISTANCE_SCALE = 100_000


def solve_cvrp_pyvrp(args):
    """
    Generate one AM/POMO synthetic CVRP instance, solve it with PyVRP (HGS),
    build the 5-channel 128x128 image, and return verified arrays.
    """
    idx, num_customers, capacity, solve_seconds, seed, size, padding = args
    rng = np.random.default_rng(seed)

    depot = rng.uniform(0.0, 1.0, size=2).astype(np.float32)
    customers = rng.uniform(0.0, 1.0, size=(num_customers, 2)).astype(np.float32)
    demands = rng.integers(1, 10, size=num_customers).astype(np.float32)

    coords = np.vstack((depot.reshape(1, 2), customers))
    scaled_coords = np.rint(coords * DISTANCE_SCALE).astype(np.int64)
    dist_matrix = np.rint(
        np.linalg.norm(scaled_coords[:, None, :] - scaled_coords[None, :, :], axis=-1)
    ).astype(np.int64)

    model = Model()
    total_demand = int(demands.sum())
    num_vehicles = int(np.ceil(total_demand / capacity)) + 2
    model.add_vehicle_type(num_available=num_vehicles, capacity=int(round(capacity)))

    depot_loc = model.add_location(x=int(scaled_coords[0, 0]), y=int(scaled_coords[0, 1]))
    model.add_depot(location=depot_loc)

    for i in range(num_customers):
        loc = model.add_location(x=int(scaled_coords[i + 1, 0]), y=int(scaled_coords[i + 1, 1]))
        model.add_client(location=loc, delivery=int(demands[i]))

    locs = model.locations
    n_locs = len(locs)
    for i in range(n_locs):
        row_dists = dist_matrix[i]
        frm = locs[i]
        for j in range(n_locs):
            if i != j:
                model.add_edge(frm, locs[j], distance=int(row_dists[j]))

    result = model.solve(stop=MaxRuntime(solve_seconds), seed=seed, display=False)
    if not result.is_feasible():
        raise RuntimeError(f"PyVRP failed to find a feasible solution for instance {idx}.")

    # Build depot-separated node sequence using 1..N for customers and 0 for depot.
    sequence = [0]
    visited = []
    for route in result.best.routes():
        route_clients = [int(act.idx) + 1 for act in route if act.is_client()]
        if not route_clients:
            continue
        route_load = float(demands[np.array(route_clients) - 1].sum())
        if route_load > capacity + 1e-6:
            raise AssertionError(
                f"Instance {idx} route load {route_load} exceeds capacity {capacity}"
            )
        sequence.extend(route_clients)
        sequence.append(0)
        visited.extend(route_clients)

    if len(visited) != num_customers or set(visited) != set(range(1, num_customers + 1)):
        raise AssertionError(f"Instance {idx} did not visit every customer exactly once.")

    # Compute exact Euclidean tour cost directly on continuous [0, 1] coordinates.
    seq_arr = np.asarray(sequence, dtype=np.int32)
    tour_pts = coords[seq_arr]
    exact_cost = float(np.linalg.norm(tour_pts[1:] - tour_pts[:-1], axis=1).sum())

    full_demands = np.concatenate(([0.0], demands)).astype(np.float32)
    image, meta = create_viar_image(
        coords,
        full_demands,
        capacity,
        size=size,
        padding=padding,
    )
    run_sanity_checks(image, meta, size=size, padding=padding)

    return idx, depot, customers, demands, seq_arr, exact_cost, image


def main():
    parser = argparse.ArgumentParser(
        description="Generate AM/POMO-style CVRP dataset with PyVRP HGS labels and 5-channel 128x128 images."
    )
    parser.add_argument("--num-instances", type=int, default=1000, help="Number of CVRP instances")
    parser.add_argument("--num-customers", type=int, default=100, help="Customers per instance (paper: 100)")
    parser.add_argument(
        "--capacity",
        type=float,
        default=None,
        help="Vehicle capacity Q (default: 30/40/50 for N=20/50/100, else 50)",
    )
    parser.add_argument(
        "--solve-seconds",
        type=float,
        default=0.5,
        help="PyVRP HGS time budget per instance in seconds (paper uses 10s)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Base random seed")
    parser.add_argument("--size", type=int, default=128, help="Image size (default: 128)")
    parser.add_argument("--padding", type=int, default=4, help="Canvas padding (default: 4)")
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, min(12, (os.cpu_count() or 4) - 2)),
        help="Number of parallel worker processes for PyVRP",
    )
    parser.add_argument(
        "--output-dir",
        default="data_cvrp100",
        help="Directory to write instances.npz, channels_dataset.npy, and plots",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Save plots without opening interactive matplotlib windows",
    )
    args = parser.parse_args()

    capacity = (
        float(args.capacity)
        if args.capacity is not None
        else DEFAULT_CAPACITIES.get(args.num_customers, 50.0)
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"Generating {args.num_instances} CVRP{args.num_customers} instances (Q={capacity}, "
        f"PyVRP={args.solve_seconds}s/inst, workers={args.workers})..."
    )
    t0 = time.perf_counter()

    tasks = [
        (
            idx,
            args.num_customers,
            capacity,
            args.solve_seconds,
            args.seed + idx,
            args.size,
            args.padding,
        )
        for idx in range(args.num_instances)
    ]

    depots = np.empty((args.num_instances, 2), dtype=np.float32)
    locations = np.empty((args.num_instances, args.num_customers, 2), dtype=np.float32)
    demands = np.empty((args.num_instances, args.num_customers), dtype=np.float32)
    capacities = np.full((args.num_instances,), capacity, dtype=np.float32)
    costs = np.empty((args.num_instances,), dtype=np.float32)
    seq_list = [None] * args.num_instances

    channels_path = output_dir / "channels_dataset.npy"
    if channels_path.exists():
        try:
            channels_path.unlink()
        except PermissionError:
            pass

    use_memmap = False
    try:
        channels = np.lib.format.open_memmap(
            channels_path,
            mode="w+",
            dtype=np.float32,
            shape=(args.num_instances, 5, args.size, args.size),
        )
        use_memmap = True
    except OSError:
        channels = np.empty((args.num_instances, 5, args.size, args.size), dtype=np.float32)

    completed = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for idx, depot, cust, dem, seq_arr, exact_cost, image in pool.map(
            solve_cvrp_pyvrp, tasks, chunksize=4
        ):
            depots[idx] = depot
            locations[idx] = cust
            demands[idx] = dem
            seq_list[idx] = seq_arr
            costs[idx] = exact_cost
            channels[idx] = image
            completed += 1
            if completed % 100 == 0 or completed == args.num_instances:
                elapsed = time.perf_counter() - t0
                print(
                    f"  Solved & rendered {completed}/{args.num_instances} "
                    f"(mean cost so far: {costs[:completed].mean():.4f} | {elapsed:.1f}s)"
                )

    if use_memmap:
        channels.flush()
    else:
        np.save(channels_path, channels)

    seq_lengths = np.asarray([len(s) for s in seq_list], dtype=np.int32)
    max_seq_len = int(seq_lengths.max())
    sequences = np.full((args.num_instances, max_seq_len), -1, dtype=np.int32)
    for idx, seq_arr in enumerate(seq_list):
        sequences[idx, : len(seq_arr)] = seq_arr

    npz_path = output_dir / "instances.npz"
    np.savez(
        npz_path,
        depot=depots,
        locations=locations,
        demands=demands,
        capacities=capacities,
        sequences=sequences,
        seq_lengths=seq_lengths,
        costs=costs,
    )

    total_time = time.perf_counter() - t0
    print(
        f"Done in {total_time:.1f}s! Mean expert cost: {costs.mean():.4f} | "
        f"Saved '{npz_path}' and '{channels_path}' ({channels.shape})."
    )

    # Sanity-check plot on instance 0
    coords0 = np.vstack((depots[0].reshape(1, 2), locations[0]))
    demands0 = np.concatenate(([0.0], demands[0])).astype(np.float32)
    img0, meta0 = create_viar_image(coords0, demands0, capacity, size=args.size, padding=args.padding)
    visualize_scaling_sanity_check(
        coords0,
        demands0,
        capacity,
        img0,
        meta0,
        "instance_0000",
        size=args.size,
        padding=args.padding,
        save_path=output_dir / "sanity_check_scaled_128x128.png",
        show=not args.no_show,
    )

    # Paper-style 5-channel figure on one random instance
    rand_rng = np.random.default_rng(args.seed)
    rand_idx = int(rand_rng.integers(0, args.num_instances))
    rand_img = np.array(channels[rand_idx], dtype=np.float32, copy=True)
    print(f"Visualizing random datapoint [{rand_idx}] (expert cost={costs[rand_idx]:.4f})")
    show_five_channels(
        rand_img,
        f"instance_{rand_idx:04d}",
        save_path=output_dir / f"random_sample_instance_{rand_idx:04d}_5channels.png",
        show=not args.no_show,
    )


if __name__ == "__main__":
    main()
