#!/usr/bin/env python3
"""
DeepGlobe -> SAM-Road++ graph preprocessing.

This is a CUSTOM DeepGlobe adapter. The official SAM-Road++ repository
expects graph annotations, keypoint masks, and road masks, but it does not
provide native DeepGlobe support or a DeepGlobe mask->graph converter.

DeepGlobe filenames are matched as <INT>_sat.* -> <INT>_mask.*.\n\nFor every image/mask pair this script creates:

    output/
    ├── road_masks/
    │   └── <id>.png
    ├── keypoint_masks/
    │   └── <id>.png
    ├── graphs/
    │   └── <id>_gt_graph.p
    ├── skeletons/                 # optional
    │   └── <id>_skeleton.png
    └── overlays/                  # optional
        └── <id>_graph_overlay.jpg  # edges follow skeleton pixels

The graph pickle is an undirected adjacency dictionary:

    {
        (row, col): [(row, col), ...],
        ...
    }

Install:
    pip install numpy opencv-python scikit-image

Example:
    python preprocess_deepglobe.py ^
        --images "D:/DeepGlobe/train/images" ^
        --masks "D:/DeepGlobe/train/masks" ^
        --output "D:/DeepGlobe/samroad_processed" ^
        --save-skeletons ^
        --save-overlays

Linux example:
    python preprocess_deepglobe.py \
        --images /data/deepglobe/train/images \
        --masks /data/deepglobe/train/masks \
        --output /data/deepglobe/samroad_processed \
        --save-skeletons \
        --save-overlays

IMPORTANT:
The generated graph is inferred from the DeepGlobe binary mask. It is not
an original DeepGlobe graph annotation. Always inspect the graph overlays
before training.
"""

from __future__ import annotations

import argparse
import pickle
import re
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from skimage.morphology import skeletonize


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
MASK_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}

# 8-connected skeleton neighborhood.
NEIGHBOR_OFFSETS = [
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),           (0, 1),
    (1, -1),  (1, 0),  (1, 1),
]


# ============================================================================
# File handling
# ============================================================================

def find_mask_for_image(image_path: Path, mask_dir: Path) -> Path | None:
    """Find the DeepGlobe mask corresponding to an image.

    DeepGlobe naming convention:
        <INT>_sat.jpg  ->  <INT>_mask.jpg

    Example:
        123_sat.jpg  ->  123_mask.jpg
    """

    stem = image_path.stem

    # Primary DeepGlobe matching rule:
    # remove "_sat" from the image name and replace it with "_mask".
    if stem.lower().endswith("_sat"):
        image_id = stem[:-4]
        candidates = [
            mask_dir / f"{image_id}_mask.jpg",
            mask_dir / f"{image_id}_mask.jpeg",
            mask_dir / f"{image_id}_mask.png",
            mask_dir / f"{image_id}_mask.tif",
            mask_dir / f"{image_id}_mask.tiff",
        ]

        for candidate in candidates:
            if candidate.exists():
                return candidate

    # Fallback for unusual extensions/capitalization:
    # compare the ID before "_sat" with the ID before "_mask".
    image_id = re.sub(r"_sat$", "", stem, flags=re.IGNORECASE)

    for p in sorted(mask_dir.iterdir()):
        if not p.is_file() or p.suffix.lower() not in MASK_EXTENSIONS:
            continue

        mask_id = re.sub(r"_mask$", "", p.stem, flags=re.IGNORECASE)

        if mask_id == image_id:
            return p

    return None


def load_binary_mask(path: Path) -> np.ndarray:
    """Load any non-zero mask pixel as road."""

    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

    if mask is None:
        raise RuntimeError(f"Could not read mask: {path}")

    return mask > 0


# ============================================================================
# Road-mask cleanup
# ============================================================================

def remove_small_components(
    mask: np.ndarray,
    min_component_area: int,
) -> np.ndarray:
    """
    Remove tiny disconnected road components.

    min_component_area=0 disables this cleanup.
    """

    if min_component_area <= 0:
        return mask.astype(bool)

    binary = mask.astype(np.uint8)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary,
        connectivity=8,
    )

    cleaned = np.zeros_like(binary)

    for label in range(1, num_labels):
        area = stats[label, cv2.CC_STAT_AREA]

        if area >= min_component_area:
            cleaned[labels == label] = 1

    return cleaned.astype(bool)


# ============================================================================
# Skeleton utilities
# ============================================================================

def skeleton_neighbors(
    skeleton: np.ndarray,
    pixel: tuple[int, int],
) -> list[tuple[int, int]]:
    """Return all 8-connected skeleton neighbors of (row, col)."""

    r, c = pixel
    h, w = skeleton.shape
    result = []

    for dr, dc in NEIGHBOR_OFFSETS:
        rr = r + dr
        cc = c + dc

        if (
            0 <= rr < h
            and 0 <= cc < w
            and skeleton[rr, cc]
        ):
            result.append((rr, cc))

    return result


def compute_degree_map(skeleton: np.ndarray) -> np.ndarray:
    """Compute 8-neighbor degree for every skeleton pixel."""

    padded = np.pad(
        skeleton.astype(np.uint8),
        1,
        mode="constant",
    )

    # The output degree map must have exactly the same shape as the
    # original skeleton (H, W). Each shifted neighborhood slice is
    # therefore accumulated into an H x W array.
    degree = np.zeros_like(skeleton, dtype=np.uint8)

    for dr, dc in NEIGHBOR_OFFSETS:
        degree += padded[
            1 + dr : 1 + dr + skeleton.shape[0],
            1 + dc : 1 + dc + skeleton.shape[1],
        ]

    return degree


def find_endpoints_and_junctions(
    skeleton: np.ndarray,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """
    Endpoint:
        skeleton degree == 1

    Junction:
        skeleton degree >= 3
    """

    degree = compute_degree_map(skeleton)

    endpoint_pixels = [
        (int(r), int(c))
        for r, c in zip(
            *np.where(skeleton & (degree == 1))
        )
    ]

    junction_pixels = [
        (int(r), int(c))
        for r, c in zip(
            *np.where(skeleton & (degree >= 3))
        )
    ]

    return endpoint_pixels, junction_pixels


def connected_pixel_components(
    pixels: list[tuple[int, int]],
) -> list[list[tuple[int, int]]]:
    """8-connected components of an arbitrary set of pixels."""

    remaining = set(pixels)
    components = []

    while remaining:
        start = remaining.pop()

        queue = [start]
        component = [start]

        while queue:
            current = queue.pop()
            r, c = current

            for dr, dc in NEIGHBOR_OFFSETS:
                neighbor = (r + dr, c + dc)

                if neighbor in remaining:
                    remaining.remove(neighbor)
                    queue.append(neighbor)
                    component.append(neighbor)

        components.append(component)

    return components


def choose_component_representative(
    component: list[tuple[int, int]],
) -> tuple[int, int]:
    """
    Select an actual skeleton pixel closest to the component centroid.
    """

    points = np.asarray(component, dtype=np.float64)

    centroid = points.mean(axis=0)

    distances = np.sum(
        (points - centroid) ** 2,
        axis=1,
    )

    index = int(np.argmin(distances))

    return tuple(map(int, points[index]))


# ============================================================================
# Graph node construction
# ============================================================================

def build_node_regions(
    skeleton: np.ndarray,
) -> tuple[
    dict[int, set[tuple[int, int]]],
    dict[tuple[int, int], int],
]:
    """
    Build graph-node regions.

    Each endpoint is its own node region.

    All connected junction pixels are grouped into one node region.
    This prevents a single physical intersection from becoming several
    graph nodes.

    Returns:
        node_regions:
            node_id -> set of skeleton pixels belonging to that node

        pixel_to_node:
            skeleton pixel -> node_id for pixels belonging to node regions
    """

    endpoints, junctions = find_endpoints_and_junctions(skeleton)

    node_regions: dict[int, set[tuple[int, int]]] = {}
    pixel_to_node: dict[tuple[int, int], int] = {}

    next_node_id = 0

    # Endpoint nodes.
    for endpoint in endpoints:
        node_regions[next_node_id] = {endpoint}
        pixel_to_node[endpoint] = next_node_id
        next_node_id += 1

    # Junction components.
    junction_components = connected_pixel_components(junctions)

    for component in junction_components:
        node_id = next_node_id
        next_node_id += 1

        region = set(component)
        node_regions[node_id] = region

        for pixel in region:
            pixel_to_node[pixel] = node_id

    return node_regions, pixel_to_node


# ============================================================================
# Graph edge tracing
# ============================================================================

def trace_from_boundary(
    start_node_id: int,
    start_pixel: tuple[int, int],
    first_pixel: tuple[int, int],
    pixel_to_node: dict[tuple[int, int], int],
    skeleton: np.ndarray,
    visited_skeleton_edges: set[frozenset[tuple[int, int]]],
) -> int | None:
    """
    Follow a skeleton branch until another graph node is reached.

    Returns the destination node ID, or None if tracing terminates
    unexpectedly.
    """

    previous = start_pixel
    current = first_pixel

    first_edge = frozenset((previous, current))

    if first_edge in visited_skeleton_edges:
        return None

    visited_skeleton_edges.add(first_edge)

    while True:

        # We have reached another graph node.
        if current in pixel_to_node:
            destination = pixel_to_node[current]

            if destination != start_node_id:
                return destination

            return None

        neighbors = skeleton_neighbors(
            skeleton,
            current,
        )

        next_pixels = [
            p for p in neighbors
            if p != previous
        ]

        if not next_pixels:
            return None

        # A non-node skeleton pixel should normally have one forward
        # direction. If it has several, the junction detector missed
        # something; terminate this branch rather than inventing an edge.
        if len(next_pixels) != 1:
            return None

        next_pixel = next_pixels[0]

        edge = frozenset((current, next_pixel))

        if edge in visited_skeleton_edges:
            return None

        visited_skeleton_edges.add(edge)

        previous = current
        current = next_pixel


def find_node_boundary_pixels(
    node_region: set[tuple[int, int]],
    skeleton: np.ndarray,
) -> list[tuple[int, int]]:
    """
    Find pixels in a node region having at least one skeleton neighbor
    outside the node region.
    """

    boundary = []

    for pixel in node_region:
        neighbors = skeleton_neighbors(
            skeleton,
            pixel,
        )

        if any(neighbor not in node_region for neighbor in neighbors):
            boundary.append(pixel)

    return boundary


def build_graph_from_skeleton(
    skeleton: np.ndarray,
) -> dict[tuple[int, int], list[tuple[int, int]]]:
    """
    Convert a skeleton into an adjacency dictionary.

    The graph nodes are represented by (row, col) coordinates.

    Edges are traced along the skeleton between endpoints and junctions.
    """

    node_regions, pixel_to_node = build_node_regions(skeleton)

    # Add pure-cycle components that contain no endpoint/junction.
    # Such a component has no natural graph node. We introduce two
    # representative points so it is not silently discarded.
    skeleton_labels_count, skeleton_labels = cv2.connectedComponents(
        skeleton.astype(np.uint8),
        connectivity=8,
    )

    for label in range(1, skeleton_labels_count):
        component_pixels = [
            (int(r), int(c))
            for r, c in zip(
                *np.where(skeleton_labels == label)
            )
        ]

        if not component_pixels:
            continue

        has_graph_node = any(
            pixel in pixel_to_node
            for pixel in component_pixels
        )

        if has_graph_node:
            continue

        # Pure cycle. Choose two separated skeleton pixels.
        p0 = component_pixels[0]

        p1 = max(
            component_pixels,
            key=lambda p:
                (p[0] - p0[0]) ** 2 +
                (p[1] - p0[1]) ** 2,
        )

        node_id_a = max(node_regions.keys(), default=-1) + 1
        node_id_b = node_id_a + 1

        node_regions[node_id_a] = {p0}
        node_regions[node_id_b] = {p1}

        pixel_to_node[p0] = node_id_a
        pixel_to_node[p1] = node_id_b

    # Graph stored internally as sets to avoid duplicate edges.
    graph: dict[int, set[int]] = {
        node_id: set()
        for node_id in node_regions
    }

    visited_skeleton_edges: set[
        frozenset[tuple[int, int]]
    ] = set()

    # Trace every branch leaving every node region.
    for node_id, region in node_regions.items():

        boundary_pixels = find_node_boundary_pixels(
            region,
            skeleton,
        )

        for boundary_pixel in boundary_pixels:

            for first_pixel in skeleton_neighbors(
                skeleton,
                boundary_pixel,
            ):
                if first_pixel in region:
                    continue

                destination = trace_from_boundary(
                    start_node_id=node_id,
                    start_pixel=boundary_pixel,
                    first_pixel=first_pixel,
                    pixel_to_node=pixel_to_node,
                    skeleton=skeleton,
                    visited_skeleton_edges=visited_skeleton_edges,
                )

                if destination is None:
                    continue

                if destination == node_id:
                    continue

                graph[node_id].add(destination)
                graph[destination].add(node_id)

    # Convert node IDs to (row, col) coordinates.
    node_coordinates = {
        node_id: choose_component_representative(
            list(region)
        )
        for node_id, region in node_regions.items()
    }

    graph_coordinates: dict[
        tuple[int, int],
        list[tuple[int, int]]
    ] = {}

    for node_id, neighbors in graph.items():

        node_coord = node_coordinates[node_id]

        graph_coordinates[node_coord] = sorted(
            node_coordinates[n]
            for n in neighbors
        )

    return graph_coordinates


# ============================================================================
# Output generation
# ============================================================================

def create_keypoint_mask(
    image_shape: tuple[int, int],
    graph: dict[tuple[int, int], list[tuple[int, int]]],
    radius: int,
) -> np.ndarray:
    """Create a binary mask containing graph nodes."""

    keypoint_mask = np.zeros(
        image_shape,
        dtype=np.uint8,
    )

    for row, col in graph.keys():
        cv2.circle(
            keypoint_mask,
            (col, row),
            radius,
            255,
            -1,
        )

    return keypoint_mask


def save_graph(
    graph: dict[tuple[int, int], list[tuple[int, int]]],
    path: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "wb") as f:
        pickle.dump(
            graph,
            f,
            protocol=pickle.HIGHEST_PROTOCOL,
        )


def find_skeleton_path(
    skeleton: np.ndarray,
    start: tuple[int, int],
    end: tuple[int, int],
) -> list[tuple[int, int]] | None:
    """
    Find a pixel path between two graph nodes using ONLY skeleton pixels.

    This is used for visualization. The graph pickle still stores the
    original SAM-Road++ adjacency format; this function prevents the
    diagnostic overlay from drawing a misleading straight line between
    nodes when the actual road/skeleton curves.
    """
    if start == end:
        return [start]

    h, w = skeleton.shape

    # BFS on the 8-connected skeleton.
    queue = [start]
    head = 0
    parent: dict[tuple[int, int], tuple[int, int] | None] = {
        start: None
    }

    while head < len(queue):
        current = queue[head]
        head += 1

        if current == end:
            break

        r, c = current

        for dr, dc in NEIGHBOR_OFFSETS:
            rr = r + dr
            cc = c + dc

            if not (0 <= rr < h and 0 <= cc < w):
                continue

            neighbor = (rr, cc)

            if not skeleton[rr, cc]:
                continue

            if neighbor in parent:
                continue

            parent[neighbor] = current
            queue.append(neighbor)

    if end not in parent:
        return None

    path = []
    current = end

    while current is not None:
        path.append(current)
        current = parent[current]

    path.reverse()
    return path


def save_graph_overlay(
    image_path: Path,
    graph: dict[tuple[int, int], list[tuple[int, int]]],
    skeleton: np.ndarray,
    output_path: Path,
) -> None:
    """
    Draw the graph on the original RGB image.

    IMPORTANT:
        The old implementation used cv2.line() directly between the
        two graph-node coordinates. That draws a STRAIGHT line even when
        the actual road/skeleton between those nodes is curved.

        This version follows the actual skeleton pixels for every edge,
        so the red overlay represents the road-supported graph edge.

    Red   = graph edge following the skeleton
    Green = graph node
    """

    image = cv2.imread(
        str(image_path),
        cv2.IMREAD_COLOR,
    )

    if image is None:
        raise RuntimeError(
            f"Could not read image: {image_path}"
        )

    drawn_edges: set[frozenset[tuple[int, int]]] = set()

    # Edges: follow the actual skeleton instead of drawing a straight chord.
    for node, neighbors in graph.items():
        for neighbor in neighbors:
            edge_key = frozenset((node, neighbor))

            if edge_key in drawn_edges:
                continue

            drawn_edges.add(edge_key)

            path = find_skeleton_path(
                skeleton,
                node,
                neighbor,
            )

            if path is None:
                # This should not normally happen because graph edges are
                # generated from the skeleton. Do not invent a line.
                print(
                    f"  WARNING: no skeleton path for edge "
                    f"{node} -> {neighbor}; edge not drawn."
                )
                continue

            # Draw each skeleton segment.
            for (r1, c1), (r2, c2) in zip(path[:-1], path[1:]):
                cv2.line(
                    image,
                    (c1, r1),
                    (c2, r2),
                    (0, 0, 255),
                    2,
                    lineType=cv2.LINE_AA,
                )

    # Nodes.
    for row, col in graph.keys():
        cv2.circle(
            image,
            (col, row),
            4,
            (0, 255, 0),
            -1,
            lineType=cv2.LINE_AA,
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    cv2.imwrite(
        str(output_path),
        image,
    )


def save_skeleton(
    skeleton: np.ndarray,
    output_path: Path,
) -> None:

    output = (
        skeleton.astype(np.uint8) * 255
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    cv2.imwrite(
        str(output_path),
        output,
    )


# ============================================================================
# One image
# ============================================================================

def process_one(
    image_path: Path,
    mask_path: Path,
    output_root: Path,
    min_component_area: int,
    keypoint_radius: int,
    save_skeletons: bool,
    save_overlays: bool,
) -> tuple[int, int]:

    print(f"\nProcessing: {image_path.name}")

    mask = load_binary_mask(mask_path)

    cleaned_mask = remove_small_components(
        mask,
        min_component_area,
    )

    skeleton = skeletonize(
        cleaned_mask
    )

    graph = build_graph_from_skeleton(
        skeleton
    )

    stem = image_path.stem

    road_dir = (
        output_root / "road_masks"
    )
    keypoint_dir = (
        output_root / "keypoint_masks"
    )
    graph_dir = (
        output_root / "graphs"
    )

    road_dir.mkdir(
        parents=True,
        exist_ok=True,
    )
    keypoint_dir.mkdir(
        parents=True,
        exist_ok=True,
    )
    graph_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Cleaned binary road mask.
    cv2.imwrite(
        str(road_dir / f"{stem}.png"),
        cleaned_mask.astype(np.uint8) * 255,
    )

    # Graph keypoint mask.
    keypoint_mask = create_keypoint_mask(
        cleaned_mask.shape,
        graph,
        keypoint_radius,
    )

    cv2.imwrite(
        str(keypoint_dir / f"{stem}.png"),
        keypoint_mask,
    )

    # Graph adjacency pickle.
    graph_path = (
        graph_dir /
        f"{stem}_gt_graph.p"
    )

    save_graph(
        graph,
        graph_path,
    )

    # Optional diagnostic outputs.
    if save_skeletons:
        save_skeleton(
            skeleton,
            output_root /
            "skeletons" /
            f"{stem}_skeleton.png",
        )

    if save_overlays:
        save_graph_overlay(
            image_path,
            graph,
            skeleton,
            output_root /
            "overlays" /
            f"{stem}_graph_overlay.jpg",
        )

    num_nodes = len(graph)

    num_edges = (
        sum(
            len(neighbors)
            for neighbors in graph.values()
        )
        // 2
    )

    print(f"  Image size       : {mask.shape[1]} x {mask.shape[0]}")
    print(f"  Road pixels      : {int(cleaned_mask.sum())}")
    print(f"  Skeleton pixels  : {int(skeleton.sum())}")
    print(f"  Graph nodes      : {num_nodes}")
    print(f"  Graph edges      : {num_edges}")
    print(f"  Graph saved      : {graph_path}")

    return num_nodes, num_edges


# ============================================================================
# Dataset processing
# ============================================================================

def process_dataset(args: argparse.Namespace) -> None:

    image_dir = Path(args.images)
    mask_dir = Path(args.masks)
    output_root = Path(args.output)

    if not image_dir.exists():
        raise FileNotFoundError(
            f"Image directory does not exist:\n{image_dir}"
        )

    if not mask_dir.exists():
        raise FileNotFoundError(
            f"Mask directory does not exist:\n{mask_dir}"
        )

    images = sorted(
        p
        for p in image_dir.iterdir()
        if (
            p.is_file()
            and p.suffix.lower() in IMAGE_EXTENSIONS
        )
    )

    if args.max_images is not None:
        images = images[:args.max_images]

    if not images:
        raise RuntimeError(
            f"No images found in {image_dir}"
        )

    print("=" * 72)
    print("DeepGlobe -> SAM-Road++ preprocessing")
    print("=" * 72)
    print(f"Images       : {image_dir}")
    print(f"Masks        : {mask_dir}")
    print(f"Output       : {output_root}")
    print(f"Images       : {len(images)}")
    print(
        f"Min component: {args.min_component_area} pixels"
    )
    print(
        f"Keypoint r   : {args.keypoint_radius} pixels"
    )
    print("=" * 72)

    processed = 0
    missing_masks = []
    failed = []

    for index, image_path in enumerate(
        images,
        start=1,
    ):

        print(
            f"\n[{index}/{len(images)}]"
        )

        mask_path = find_mask_for_image(
            image_path,
            mask_dir,
        )

        if mask_path is None:

            print(
                f"  WARNING: no matching mask for "
                f"{image_path.name}"
            )

            missing_masks.append(
                image_path.name
            )

            continue

        try:

            process_one(
                image_path=image_path,
                mask_path=mask_path,
                output_root=output_root,
                min_component_area=(
                    args.min_component_area
                ),
                keypoint_radius=(
                    args.keypoint_radius
                ),
                save_skeletons=(
                    args.save_skeletons
                ),
                save_overlays=(
                    args.save_overlays
                ),
            )

            processed += 1

        except Exception as exc:

            print(
                f"  ERROR: {exc}"
            )

            failed.append(
                (
                    image_path.name,
                    str(exc),
                )
            )

    summary_path = (
        output_root /
        "preprocessing_summary.txt"
    )

    output_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8",
    ) as f:

        f.write(
            "DeepGlobe -> SAM-Road++ preprocessing\n"
        )
        f.write("=" * 60 + "\n")
        f.write(
            f"Images found: {len(images)}\n"
        )
        f.write(
            f"Processed: {processed}\n"
        )
        f.write(
            f"Missing masks: {len(missing_masks)}\n"
        )
        f.write(
            f"Failed: {len(failed)}\n"
        )

        if missing_masks:
            f.write("\nMissing masks:\n")

            for name in missing_masks:
                f.write(f"  {name}\n")

        if failed:
            f.write("\nFailed images:\n")

            for name, error in failed:
                f.write(
                    f"  {name}: {error}\n"
                )

    print("\n" + "=" * 72)
    print("DONE")
    print("=" * 72)
    print(f"Processed     : {processed}")
    print(
        f"Missing masks : {len(missing_masks)}"
    )
    print(f"Failed        : {len(failed)}")
    print(f"Summary       : {summary_path}")
    print("\nGenerated directories:")

    print(
        f"  {output_root / 'road_masks'}"
    )
    print(
        f"  {output_root / 'keypoint_masks'}"
    )
    print(
        f"  {output_root / 'graphs'}"
    )

    if args.save_skeletons:
        print(
            f"  {output_root / 'skeletons'}"
        )

    if args.save_overlays:
        print(
            f"  {output_root / 'overlays'}"
        )


# ============================================================================
# CLI
# ============================================================================

def parse_args() -> argparse.Namespace:

    parser = argparse.ArgumentParser(
        description=(
            "Convert DeepGlobe road masks into the "
            "road-mask/keypoint-mask/graph files "
            "needed by a custom SAM-Road++ DeepGlobe adapter."
        )
    )

    parser.add_argument(
        "--images",
        required=True,
        help=(
            "Directory containing DeepGlobe RGB images."
        ),
    )

    parser.add_argument(
        "--masks",
        required=True,
        help=(
            "Directory containing DeepGlobe road masks."
        ),
    )

    parser.add_argument(
        "--output",
        required=True,
        help=(
            "Directory in which processed files "
            "will be created."
        ),
    )

    parser.add_argument(
        "--min-component-area",
        type=int,
        default=50,
        help=(
            "Remove connected road components smaller "
            "than this many pixels. Default: 50. "
            "Use 0 to disable."
        ),
    )

    parser.add_argument(
        "--keypoint-radius",
        type=int,
        default=3,
        help=(
            "Radius of graph nodes in keypoint masks. "
            "Default: 3."
        ),
    )

    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help=(
            "Process only the first N images. "
            "Useful for testing."
        ),
    )

    parser.add_argument(
        "--save-skeletons",
        action="store_true",
        help="Save one-pixel skeleton images.",
    )

    parser.add_argument(
        "--save-overlays",
        action="store_true",
        help=(
            "Save graph overlays for visual validation."
        ),
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    process_dataset(args)


if __name__ == "__main__":
    main()
