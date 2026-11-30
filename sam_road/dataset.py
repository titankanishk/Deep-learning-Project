import numpy as np
import torch
from torch.utils.data import Dataset
import cv2
import math
import graph_utils
import rtree
import scipy
import pickle
import os
import addict
import json



def read_rgb_img(path):
    bgr = cv2.imread(path)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb

def cityscale_data_partition():
    # dataset partition
    indrange_train = []
    indrange_test = []
    indrange_validation = []

    for x in range(180):
        if x % 10 < 8 :
            indrange_train.append(x)

        if x % 10 == 9:
            indrange_test.append(x)

        if x % 20 == 18:
            indrange_validation.append(x)

        if x % 20 == 8:
            indrange_test.append(x)
    return indrange_train, indrange_validation, indrange_test


def spacenet_data_partition():
    # dataset partition
    with open('./spacenet/data_split.json','r') as jf:
        data_list = json.load(jf)
        # data_list = data_list['test'] + data_list['validation'] + data_list['train']
    # train_list = [tile_index for _, tile_index in data_list['train']]
    # val_list = [tile_index for _, tile_index in data_list['validation']]
    # test_list = [tile_index for _, tile_index in data_list['test']]
    train_list = data_list['train']
    val_list = data_list['validation']
    test_list = data_list['test']
    return train_list, val_list, test_list


def get_patch_info_one_img(image_index, image_size, sample_margin, patch_size, patches_per_edge):
    patch_info = []
    sample_min = sample_margin
    sample_max = image_size - (patch_size + sample_margin)
    eval_samples = np.linspace(start=sample_min, stop=sample_max, num=patches_per_edge)
    eval_samples = [round(x) for x in eval_samples]
    for x in eval_samples:
        for y in eval_samples:
            patch_info.append(
                (image_index, (x, y), (x + patch_size, y + patch_size))
            )
    return patch_info


def inject_false_positive_nodes(graph_points, pairs, connected, valid, road_mask, count, min_separation=16):
    """Add off-road points and valid negative topology queries to a patch sample."""
    candidate_yx = np.argwhere(road_mask < 32)
    if count <= 0 or not len(candidate_yx) or not len(pairs):
        return graph_points, pairs, connected, valid

    selected = []
    for candidate_idx in np.random.permutation(len(candidate_yx)):
        y, x = candidate_yx[candidate_idx]
        point = np.asarray([x, y], dtype=np.float32)
        if len(graph_points) and np.min(np.linalg.norm(graph_points - point, axis=1)) < min_separation:
            continue
        if selected and np.min(np.linalg.norm(np.asarray(selected) - point, axis=1)) < min_separation:
            continue
        selected.append(point)
        if len(selected) >= count:
            break
    if not selected:
        return graph_points, pairs, connected, valid

    start_idx = len(graph_points)
    graph_points = np.concatenate([graph_points, np.asarray(selected, dtype=np.float32)], axis=0)
    pairs = [list(map(tuple, sample_pairs)) for sample_pairs in pairs]
    connected = [list(sample_labels) for sample_labels in connected]
    valid = [list(sample_valid) for sample_valid in valid]
    for fp_idx in range(len(selected)):
        sample_idx = fp_idx % len(pairs)
        pad_idx = next((j for j, is_valid in enumerate(valid[sample_idx]) if not is_valid), None)
        if pad_idx is None:
            continue
        source_idx = pairs[sample_idx][0][0]
        pairs[sample_idx][pad_idx] = (source_idx, start_idx + fp_idx)
        connected[sample_idx][pad_idx] = False
        valid[sample_idx][pad_idx] = True
    return graph_points, pairs, connected, valid


def apply_rgb_shadow_occlusion(rgb_patch, road_mask_patch, prob=0.5, strength_min=0.50, strength_max=0.80):
    """Apply realistic building/canopy shadow darkening on RGB while keeping GT annotations untouched."""
    if prob <= 0.0 or np.random.random() >= prob:
        return rgb_patch

    h, w = rgb_patch.shape[:2]
    road_yx = np.argwhere(road_mask_patch > 127) if road_mask_patch is not None else np.empty((0, 2), dtype=np.int64)
    has_road = len(road_yx) > 0

    alpha_mask = np.ones((h, w), dtype=np.float32)
    num_shadows = int(np.random.randint(2, 5))
    for _ in range(num_shadows):
        if has_road and np.random.random() < 0.75:
            cy, cx = road_yx[np.random.randint(len(road_yx))]
        else:
            cy = int(np.random.randint(0, h))
            cx = int(np.random.randint(0, w))

        shape_mask = np.zeros((h, w), dtype=np.float32)
        if np.random.random() < 0.5:
            # Rotated rectangular building shadow across road corridors.
            rect_w = float(np.random.randint(10, 26))
            rect_h = float(np.random.randint(16, 48))
            angle = float(np.random.uniform(0.0, 180.0))
            box = cv2.boxPoints(((float(cx), float(cy)), (rect_w, rect_h), angle))
            cv2.fillPoly(shape_mask, [np.round(box).astype(np.int32)], 1.0)
            shape_mask = cv2.GaussianBlur(shape_mask, (5, 5), 1.2)
        else:
            # Irregular multi-lobe tree canopy shadow.
            for _ in range(int(np.random.randint(2, 4))):
                ox = int(cx + np.random.randint(-8, 9))
                oy = int(cy + np.random.randint(-8, 9))
                ax1 = int(np.random.randint(6, 15))
                ax2 = int(np.random.randint(6, 15))
                ang = float(np.random.uniform(0.0, 180.0))
                cv2.ellipse(shape_mask, (ox, oy), (ax1, ax2), ang, 0.0, 360.0, 1.0, -1)
            shape_mask = cv2.GaussianBlur(shape_mask, (7, 7), 2.0)

        lo = float(min(strength_min, strength_max))
        hi = float(max(strength_min, strength_max))
        drop_strength = float(np.random.uniform(lo, hi))
        alpha_mask *= (1.0 - drop_strength * np.clip(shape_mask, 0.0, 1.0))

    occluded = np.clip(rgb_patch.astype(np.float32) * alpha_mask[..., None], 0.0, 255.0)
    return occluded.astype(rgb_patch.dtype)


class GraphLabelGenerator():
    def __init__(self, config, full_graph, coord_transform):
        self.config = config
        # full_graph: sat2graph format
        # coord_transform: lambda, [N, 2] array -> [N, 2] array
        # convert to igraph for high performance
        self.full_graph_origin = graph_utils.igraph_from_adj_dict(full_graph, coord_transform)
        self.edge_endpoints = []
        self.edge_boxes = None
        if config.get("CURVED_EVIDENCE", False):
            raw_boxes = []
            for edge in self.full_graph_origin.es:
                p0 = np.asarray(self.full_graph_origin.vs[edge.source]["point"], dtype=np.float32)
                p1 = np.asarray(self.full_graph_origin.vs[edge.target]["point"], dtype=np.float32)
                self.edge_endpoints.append((p0, p1))
                raw_boxes.append([min(p0[0], p1[0]), min(p0[1], p1[1]), max(p0[0], p1[0]), max(p0[1], p1[1])])
            self.edge_boxes = np.asarray(raw_boxes, dtype=np.float32) if raw_boxes else np.zeros((0, 4), dtype=np.float32)
        # find crossover points, we'll avoid predicting these as keypoints
        self.crossover_points = graph_utils.find_crossover_points(self.full_graph_origin)
        # subdivide version
        # TODO: check proper resolution
        self.subdivide_resolution = 4
        self.full_graph_subdivide = graph_utils.subdivide_graph(self.full_graph_origin, self.subdivide_resolution)
        # np array, maybe faster
        self.subdivide_points = np.array(self.full_graph_subdivide.vs['point'])
        # kdtree for spherical query (used only during initialization)
        graph_kdtree = scipy.spatial.KDTree(self.subdivide_points)

        # pre-exclude points near crossover points
        crossover_exclude_radius = 4
        exclude_indices = set()
        for p in self.crossover_points:
            nearby_indices = graph_kdtree.query_ball_point(p, crossover_exclude_radius)
            exclude_indices.update(nearby_indices)
        self.exclude_indices = exclude_indices

        # Find intersection points, these will always be kept in nms
        itsc_indices = set()
        point_num = len(self.full_graph_subdivide.vs)
        for i in range(point_num):
            if self.full_graph_subdivide.degree(i) != 2:
                itsc_indices.add(i)
        self.nms_score_override = np.zeros((point_num, ), dtype=np.float32)
        self.nms_score_override[np.array(list(itsc_indices))] = 2.0  # itsc points will always be kept

        # Points near crossover and intersections are interesting.
        # they will be more frequently sampled
        interesting_indices = set()
        interesting_radius = 32
        # near itsc
        for i in itsc_indices:
            p = self.subdivide_points[i]
            nearby_indices = graph_kdtree.query_ball_point(p, interesting_radius)
            interesting_indices.update(nearby_indices)
        for p in self.crossover_points:
            nearby_indices = graph_kdtree.query_ball_point(np.array(p), interesting_radius)
            interesting_indices.update(nearby_indices)
        self.sample_weights = np.full((point_num, ), 0.1, dtype=np.float32)
        self.sample_weights[list(interesting_indices)] = 0.9
        # Release temporary init-only structures to save host RAM across 2k+ tiles.
        del self.full_graph_origin, self.crossover_points, graph_kdtree

    def orientation_patch(self, patch, rot_index=0):
        """Rasterize undirected GT edge tangents, ignoring ambiguous junction pixels."""
        if self.edge_boxes is None:
            raise RuntimeError("orientation index was not built; enable CURVED_EVIDENCE in the config")
        (x0, y0), (x1, y1) = patch
        height = width = int(self.config.PATCH_SIZE)
        angle_cos = np.zeros((height, width), dtype=np.float32)
        angle_sin = np.zeros((height, width), dtype=np.float32)
        counts = np.zeros((height, width), dtype=np.float32)
        qx0, qy0, qx1, qy1 = min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)
        if len(self.edge_boxes) > 0:
            overlaps = (
                (self.edge_boxes[:, 0] <= qx1) &
                (self.edge_boxes[:, 2] >= qx0) &
                (self.edge_boxes[:, 1] <= qy1) &
                (self.edge_boxes[:, 3] >= qy0)
            )
            intersecting_ids = np.nonzero(overlaps)[0]
        else:
            intersecting_ids = []
        for edge_id in intersecting_ids:
            p0, p1 = self.edge_endpoints[edge_id]
            direction = p1 - p0
            norm = float(np.linalg.norm(direction))
            if norm < 1e-6:
                continue
            theta = np.arctan2(direction[1], direction[0])
            value = (float(np.cos(2 * theta)), float(np.sin(2 * theta)))
            a = tuple(np.round(p0 - np.asarray([x0, y0])).astype(int))
            b = tuple(np.round(p1 - np.asarray([x0, y0])).astype(int))
            visible, a, b = cv2.clipLine((0, 0, width, height), a, b)
            if not visible:
                continue
            cv2.line(angle_cos, a, b, value[0], thickness=3, lineType=cv2.LINE_8)
            cv2.line(angle_sin, a, b, value[1], thickness=3, lineType=cv2.LINE_8)
            cv2.line(counts, a, b, 1.0, thickness=3, lineType=cv2.LINE_8)

        present = counts > 0
        angles = np.stack([angle_cos, angle_sin], axis=-1)
        mean_angles = np.zeros_like(angles)
        mean_angles[present] = angles[present] / counts[present, None]
        confidence = np.linalg.norm(mean_angles, axis=-1)
        theta = 0.5 * np.arctan2(mean_angles[..., 1], mean_angles[..., 0])
        tangents = np.stack([np.cos(theta), np.sin(theta)], axis=-1).astype(np.float32)
        valid = present & (confidence >= 0.75)

        # Match the image's CCW rotation augmentation in (x, y) coordinates.
        tangents = np.rot90(tangents, rot_index, axes=(0, 1)).copy()
        if rot_index == 1:
            tangents = tangents[..., [1, 0]] * np.asarray([1.0, -1.0], dtype=np.float32)
        elif rot_index == 2:
            tangents = -tangents
        elif rot_index == 3:
            tangents = tangents[..., [1, 0]] * np.asarray([-1.0, 1.0], dtype=np.float32)
        valid = np.rot90(valid, rot_index).copy()
        return tangents, valid

    def _query_box(self, box):
        qx0, qy0, qx1, qy1 = box
        if len(self.subdivide_points) == 0:
            return []
        pts = self.subdivide_points
        mask = (pts[:, 0] >= qx0) & (pts[:, 0] <= qx1) & (pts[:, 1] >= qy0) & (pts[:, 1] <= qy1)
        return np.nonzero(mask)[0].tolist()

    def patch_graph(self, patch, rot_index=0, context=128):
        """Return a local subdivided GT graph for on-policy node supervision."""
        (x0, y0), (x1, y1) = patch
        box = (x0 - context, y0 - context, x1 + context, y1 + context)
        old_indices = sorted(set(self._query_box(box)))
        if not old_indices:
            return np.zeros((0, 2), np.float32), np.zeros((0, 2), np.int64)
        old_to_new = {old: new for new, old in enumerate(old_indices)}
        points = self.subdivide_points[old_indices].astype(np.float32).copy()
        edges = []
        for old in old_indices:
            for neighbor in self.full_graph_subdivide.neighbors(old):
                if neighbor in old_to_new and old < neighbor:
                    edges.append((old_to_new[old], old_to_new[neighbor]))
        points -= np.asarray([x0, y0], dtype=np.float32)
        points = np.concatenate([points, np.ones((len(points), 1), dtype=np.float32)], axis=1)
        trans = np.asarray([[1, 0, -0.5 * self.config.PATCH_SIZE],
                            [0, 1, -0.5 * self.config.PATCH_SIZE], [0, 0, 1]], dtype=np.float32)
        rot = np.asarray([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], dtype=np.float32)
        points = points @ trans.T @ np.linalg.matrix_power(rot.T, rot_index) @ np.linalg.inv(trans.T)
        return points[:, :2].astype(np.float32), np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    
    def sample_patch(self, patch, rot_index = 0):
        (x0, y0), (x1, y1) = patch
        query_box = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
        patch_indices_all = set(self._query_box(query_box))
        patch_indices = patch_indices_all - self.exclude_indices

        # Use NMS to downsample, params shall resemble inference time
        patch_indices = np.array(list(patch_indices))
        if len(patch_indices) == 0:
            # print("==== Patch is empty ====")
            # this shall be rare, but if no points in side the patch, return null stuff
            sample_num = self.config.TOPO_SAMPLE_NUM
            max_nbr_queries = self.config.MAX_NEIGHBOR_QUERIES
            fake_points = np.array([[0.0, 0.0]], dtype=np.float32)
            fake_sample = ([[0, 0]] * max_nbr_queries, [False] * max_nbr_queries, [False] * max_nbr_queries)
            return fake_points, [fake_sample] * sample_num

        patch_points = self.subdivide_points[patch_indices, :]
        
        # random scores to emulate different random configurations that all share a
        # similar spacing between sampled points
        # raise scores for intersction points so they are always kept
        nms_scores = np.random.uniform(low=0.9, high=1.0, size=patch_indices.shape[0])
        nms_score_override = self.nms_score_override[patch_indices]
        nms_scores = np.maximum(nms_scores, nms_score_override)
        nms_radius = self.config.ROAD_NMS_RADIUS
        
        # kept_indces are into the patch_points array
        nmsed_points, kept_indices = graph_utils.nms_points(patch_points, nms_scores, radius=nms_radius, return_indices=True)
        # now this is into the subdivide graph
        nmsed_indices = patch_indices[kept_indices]
        nmsed_point_num = nmsed_points.shape[0]


        sample_num = self.config.TOPO_SAMPLE_NUM  # has to be greater than 1
        sample_weights = self.sample_weights[nmsed_indices]
        # indices into the nmsed points in the patch
        sample_indices_in_nmsed = np.random.choice(
            np.arange(start=0, stop=nmsed_points.shape[0], dtype=np.int32),
            size=sample_num, replace=True, p=sample_weights / np.sum(sample_weights))
        # indices into the subdivided graph
        sample_indices = nmsed_indices[sample_indices_in_nmsed]
        
        radius = self.config.NEIGHBOR_RADIUS
        max_nbr_queries = self.config.MAX_NEIGHBOR_QUERIES  # has to be greater than 1
        nmsed_kdtree = scipy.spatial.KDTree(nmsed_points)
        sampled_points = self.subdivide_points[sample_indices, :]
        # [n_sample, n_nbr]
        # k+1 because the nearest one is always self
        knn_d, knn_idx = nmsed_kdtree.query(sampled_points, k=max_nbr_queries + 1, distance_upper_bound=radius)


        samples = []

        for i in range(sample_num):
            source_node = sample_indices[i]
            valid_nbr_indices = knn_idx[i, knn_idx[i, :] < nmsed_point_num]
            valid_nbr_indices = valid_nbr_indices[1:] # the nearest one is self so remove
            target_nodes = [nmsed_indices[ni] for ni in valid_nbr_indices]  

            ### BFS to find immediate neighbors on graph
            reached_nodes = graph_utils.bfs_with_conditions(self.full_graph_subdivide, source_node, set(target_nodes), radius // self.subdivide_resolution)
            shall_connect = [t in reached_nodes for t in target_nodes]
            ###

            pairs = []
            valid = []
            source_nmsed_idx = sample_indices_in_nmsed[i]
            for target_nmsed_idx in valid_nbr_indices:
                pairs.append((source_nmsed_idx, target_nmsed_idx))
                valid.append(True)

            # zero-pad
            for i in range(len(pairs), max_nbr_queries):
                pairs.append((source_nmsed_idx, source_nmsed_idx))
                shall_connect.append(False)
                valid.append(False)

            samples.append((pairs, shall_connect, valid))

        # Transform points
        # [N, 2]
        nmsed_points -= np.array([x0, y0])[np.newaxis, :]
        # homo for rot
        # [N, 3]
        nmsed_points = np.concatenate([nmsed_points, np.ones((nmsed_point_num, 1), dtype=nmsed_points.dtype)], axis=1)
        trans = np.array([
            [1, 0, -0.5 * self.config.PATCH_SIZE],
            [0, 1, -0.5 * self.config.PATCH_SIZE],
            [0, 0, 1],
        ], dtype=np.float32)
        # ccw 90 deg in img (x, y)
        rot = np.array([
            [0, 1, 0],
            [-1, 0, 0],
            [0, 0, 1],
        ], dtype=np.float32)
        nmsed_points = nmsed_points @ trans.T @ np.linalg.matrix_power(rot.T, rot_index) @ np.linalg.inv(trans.T)
        nmsed_points = nmsed_points[:, :2]
            
        # Add noise
        noise_scale = 1.0  # pixels
        nmsed_points += np.random.normal(0.0, noise_scale, size=nmsed_points.shape)

        return nmsed_points, samples
    

def test_graph_label_generator():
    if not os.path.exists('debug'):
        os.mkdir('debug')

    dataset = 'spacenet'
    if dataset == 'cityscale':
        rgb_path = './cityscale/20cities/region_166_sat.png'
        # Load GT Graph
        gt_graph = pickle.load(open(f"./cityscale/20cities/region_166_refine_gt_graph.p",'rb'))
        coord_transform = lambda v : v[:, ::-1]
    elif dataset == 'spacenet':
        rgb_path = 'spacenet/RGB_1.0_meter/AOI_2_Vegas_210__rgb.png'
        # Load GT Graph
        gt_graph = pickle.load(open(f"spacenet/RGB_1.0_meter/AOI_2_Vegas_210__gt_graph.p",'rb'))
        # gt_graph = pickle.load(open(f"spacenet/RGB_1.0_meter/AOI_4_Shanghai_1061__gt_graph_dense_spacenet.p",'rb'))
        
        coord_transform = lambda v : np.stack([v[:, 1], 400 - v[:, 0]], axis=1)
        # coord_transform = lambda v : v[:, ::-1]
    rgb = read_rgb_img(rgb_path)
    config = addict.Dict()
    config.PATCH_SIZE = 256
    config.ROAD_NMS_RADIUS = 16
    config.TOPO_SAMPLE_NUM = 4
    config.NEIGHBOR_RADIUS = 64
    config.MAX_NEIGHBOR_QUERIES = 16
    gen = GraphLabelGenerator(config, gt_graph, coord_transform)
    patch = ((x0, y0), (x1, y1)) = ((64, 64), (64+config.PATCH_SIZE, 64+config.PATCH_SIZE))
    test_num = 64
    for i in range(test_num):
        rot_index = np.random.randint(0, 4)
        points, samples = gen.sample_patch(patch, rot_index=rot_index)
        rgb_patch = rgb[y0:y1, x0:x1, ::-1].copy()
        rgb_patch = np.rot90(rgb_patch, rot_index, (0, 1)).copy()
        for pairs, shall_connect, valid in samples:
            color = tuple(int(c) for c in np.random.randint(0, 256, size=3))

            for (src, tgt), connected, is_valid in zip(pairs, shall_connect, valid):
                if not is_valid:
                    continue
                p0, p1 = points[src], points[tgt]
                cv2.circle(rgb_patch, p0.astype(np.int32), 4, color, -1)
                cv2.circle(rgb_patch, p1.astype(np.int32), 2, color, -1)
                if connected:
                    cv2.line(
                        rgb_patch,
                        (int(p0[0]), int(p0[1])),
                        (int(p1[0]), int(p1[1])),
                        (255, 255, 255),
                        1,
                    )
        cv2.imwrite(f'debug/viz_{i}.png', rgb_patch)

        
def graph_collate_fn(batch):
    keys = batch[0].keys()
    collated = {}
    for key in keys:
        if key == 'graph_points':
            tensors = [item[key] for item in batch]
            max_point_num = max([x.shape[0] for x in tensors])
            padded = []
            for x in tensors:
                pad_num = max_point_num - x.shape[0]
                padded_x = torch.concat([x, torch.zeros(pad_num, 2)], dim=0)
                padded.append(padded_x)
            collated[key] = torch.stack(padded, dim=0)
        elif key == 'gt_graph_points':
            tensors = [item[key] for item in batch]
            max_point_num = max(x.shape[0] for x in tensors)
            collated[key] = torch.stack([
                torch.cat([x, torch.zeros(max_point_num - x.shape[0], 2)], dim=0)
                for x in tensors
            ], dim=0)
        elif key == 'gt_graph_edges':
            tensors = [item[key] for item in batch]
            max_edge_num = max(x.shape[0] for x in tensors)
            collated[key] = torch.stack([
                torch.cat([x, torch.full((max_edge_num - x.shape[0], 2), -1, dtype=torch.int64)], dim=0)
                for x in tensors
            ], dim=0)
        else:
            collated[key] = torch.stack([item[key] for item in batch], dim=0)
    return collated



class SatMapDataset(Dataset):
    def __init__(self, config, is_train, dev_run=False, split=None):
        self.config = config
        
        assert self.config.DATASET in {'cityscale', 'spacenet'}
        if self.config.DATASET == 'cityscale':
            self.IMAGE_SIZE = 2048
            # TODO: SAMPLE_MARGIN here is for training, the one in config is for inference
            self.SAMPLE_MARGIN = 64

            rgb_pattern = './cityscale/20cities/region_{}_sat.png'
            keypoint_mask_pattern = './cityscale/processed/keypoint_mask_{}.png'
            road_mask_pattern = './cityscale/processed/road_mask_{}.png'
            gt_graph_pattern = './cityscale/20cities/region_{}_refine_gt_graph.p'
            
            train, val, test = cityscale_data_partition()

            # coord-transform = (r, c) -> (x, y)
            # takes [N, 2] points
            coord_transform = lambda v : v[:, ::-1]

        elif self.config.DATASET == 'spacenet':
            self.IMAGE_SIZE = 400
            self.SAMPLE_MARGIN = 0

            rgb_pattern = './spacenet/RGB_1.0_meter/{}__rgb.png'
            keypoint_mask_pattern = './spacenet/processed/keypoint_mask_{}.png'
            road_mask_pattern = './spacenet/processed/road_mask_{}.png'
            gt_graph_pattern = './spacenet/RGB_1.0_meter/{}__gt_graph.p'
            
            train, val, test = spacenet_data_partition()

            # coord-transform ??? -> (x, y)
            # takes [N, 2] points
            coord_transform = lambda v : np.stack([v[:, 1], 400 - v[:, 0]], axis=1)

        self.is_train = is_train

        if split is None:
            split = "train" if self.is_train else "validation"
        if split not in {"train", "validation", "test"}:
            raise ValueError(f"unknown dataset split: {split}")
        split_indices = {"train": train, "validation": val, "test": test}
        tile_indices = split_indices[split]
        self.split = split
        self.tile_indices = tile_indices
        
        self.lazy_image_load = bool(config.get("LAZY_IMAGE_LOAD", True))
        self._cached_tile_idx = -1
        self._cached_tile_data = None

        # Stores paths (when lazy) or images in memory.
        self.rgbs, self.keypoint_masks, self.road_masks = [], [], []
        self.rgb_paths, self.keypoint_mask_paths, self.road_mask_paths = [], [], []
        # For graph label generation.
        self.graph_label_generators = []

        ##### FAST DEBUG
        if dev_run:
            tile_indices = tile_indices[:4]
        ##### FAST DEBUG

        for tile_idx in tile_indices:
            print(f'loading tile {tile_idx}')
            rgb_path = rgb_pattern.format(tile_idx)
            road_mask_path = road_mask_pattern.format(tile_idx)
            keypoint_mask_path = keypoint_mask_pattern.format(tile_idx)

            # graph label gen
            # gt graph: dict for adj list, for cityscale set keys are (r, c) nodes, values are list of (r, c) nodes
            # I don't know what coord system spacenet uses but we convert them all to (x, y)
            gt_graph_adj = pickle.load(open(gt_graph_pattern.format(tile_idx),'rb'))
            if len(gt_graph_adj) == 0:
                print(f'===== skipped empty tile {tile_idx} =====')
                continue

            if self.lazy_image_load:
                if not (os.path.isfile(rgb_path) and os.path.isfile(road_mask_path) and os.path.isfile(keypoint_mask_path)):
                    raise FileNotFoundError(f'Missing image/mask files for tile {tile_idx}')
                self.rgb_paths.append(rgb_path)
                self.road_mask_paths.append(road_mask_path)
                self.keypoint_mask_paths.append(keypoint_mask_path)
            else:
                self.rgbs.append(read_rgb_img(rgb_path))
                self.road_masks.append(cv2.imread(road_mask_path, cv2.IMREAD_GRAYSCALE))
                self.keypoint_masks.append(cv2.imread(keypoint_mask_path, cv2.IMREAD_GRAYSCALE))
            graph_label_generator = GraphLabelGenerator(config, gt_graph_adj, coord_transform)
            self.graph_label_generators.append(graph_label_generator)
            
        
        self.sample_min = self.SAMPLE_MARGIN
        self.sample_max = self.IMAGE_SIZE - (self.config.PATCH_SIZE + self.SAMPLE_MARGIN)

        if not self.is_train:
            eval_patches_per_edge = math.ceil((self.IMAGE_SIZE - 2 * self.SAMPLE_MARGIN) / self.config.PATCH_SIZE)
            self.eval_patches = []
            for i in range(len(tile_indices)):
                self.eval_patches += get_patch_info_one_img(
                    i, self.IMAGE_SIZE, self.SAMPLE_MARGIN, self.config.PATCH_SIZE, eval_patches_per_edge
                )

    def __len__(self):
        if self.is_train:
            # Pixel seen in one epoch ~ 17 x total pixels in training set
            if self.config.DATASET == 'cityscale':
                return max(1, int(self.IMAGE_SIZE / self.config.PATCH_SIZE)) ** 2 * 2500
            elif self.config.DATASET == 'spacenet':
                return 84667
        else:
            return len(self.eval_patches)

    def _get_tile_arrays(self, img_idx):
        if not self.lazy_image_load:
            return self.rgbs[img_idx], self.keypoint_masks[img_idx], self.road_masks[img_idx]
        if self._cached_tile_idx != img_idx or self._cached_tile_data is None:
            rgb = read_rgb_img(self.rgb_paths[img_idx])
            kp = cv2.imread(self.keypoint_mask_paths[img_idx], cv2.IMREAD_GRAYSCALE)
            road = cv2.imread(self.road_mask_paths[img_idx], cv2.IMREAD_GRAYSCALE)
            self._cached_tile_idx = img_idx
            self._cached_tile_data = (rgb, kp, road)
        return self._cached_tile_data

    def __getitem__(self, idx):
        # Sample a patch.
        if self.is_train:
            img_idx = np.random.randint(low=0, high=len(self.graph_label_generators))
            begin_x = np.random.randint(low=self.sample_min, high=self.sample_max+1)
            begin_y = np.random.randint(low=self.sample_min, high=self.sample_max+1)
            end_x, end_y = begin_x + self.config.PATCH_SIZE, begin_y + self.config.PATCH_SIZE
        else:
            # Returns eval patch
            img_idx, (begin_x, begin_y), (end_x, end_y) = self.eval_patches[idx]
        
        # Crop patch imgs and masks
        rgb_full, kp_full, road_full = self._get_tile_arrays(img_idx)
        rgb_patch = rgb_full[begin_y:end_y, begin_x:end_x, :]
        keypoint_mask_patch = kp_full[begin_y:end_y, begin_x:end_x]
        road_mask_patch = road_full[begin_y:end_y, begin_x:end_x]

        # Augmentation
        rot_index = 0
        if self.is_train:
            rot_index = np.random.randint(0, 4)
            # CCW
            rgb_patch = np.rot90(rgb_patch, rot_index, [0,1]).copy()
            keypoint_mask_patch = np.rot90(keypoint_mask_patch, rot_index, [0, 1]).copy()
            road_mask_patch = np.rot90(road_mask_patch, rot_index, [0, 1]).copy()
        
        # Sample graph labels from patch
        patch = ((begin_x, begin_y), (end_x, end_y))
        # points are img (x, y) inside the patch.
        graph_points, topo_samples = self.graph_label_generators[img_idx].sample_patch(patch, rot_index)
        
        pairs, connected, valid = zip(*topo_samples)

        if self.is_train and self.config.get("NMS_GT_TRAINING_NODES", False):
            gt_graph_points, gt_graph_edges = self.graph_label_generators[img_idx].patch_graph(
                patch, rot_index, context=int(self.config.NEIGHBOR_RADIUS * 2)
            )

        if self.config.get("CURVED_EVIDENCE", False):
            orientation, orientation_valid = self.graph_label_generators[img_idx].orientation_patch(
                patch, rot_index
            )
        else:
            orientation = np.zeros((self.config.PATCH_SIZE, self.config.PATCH_SIZE, 2), dtype=np.float32)
            orientation_valid = np.zeros((self.config.PATCH_SIZE, self.config.PATCH_SIZE), dtype=bool)

        inject_fp_nodes = int(self.config.get("INJECT_FP_NODES", 0)) if self.is_train else 0
        graph_points, pairs, connected, valid = inject_false_positive_nodes(
            graph_points, pairs, connected, valid, road_mask_patch, inject_fp_nodes,
            float(self.config.get("ROAD_NMS_RADIUS", 16)),
        )

        rgb_shadow_prob = float(self.config.get("RGB_SHADOW_AUG_PROB", 0.0)) if self.is_train else 0.0
        rgb_shadow_min = float(self.config.get("RGB_SHADOW_STRENGTH_MIN", 0.50))
        rgb_shadow_max = float(self.config.get("RGB_SHADOW_STRENGTH_MAX", 0.80))
        rgb_patch = apply_rgb_shadow_occlusion(
            rgb_patch, road_mask_patch, prob=rgb_shadow_prob,
            strength_min=rgb_shadow_min, strength_max=rgb_shadow_max,
        )
        
        # rgb: [H, W, 3] 0-255
        # masks: [H, W] 0-1
        item = {
            'rgb': torch.tensor(rgb_patch, dtype=torch.float32),
            'keypoint_mask': torch.tensor(keypoint_mask_patch, dtype=torch.float32) / 255.0,
            'road_mask': torch.tensor(road_mask_patch, dtype=torch.float32) / 255.0,
            'orientation': torch.tensor(orientation, dtype=torch.float32),
            'orientation_valid': torch.tensor(orientation_valid, dtype=torch.bool),
            
            'graph_points': torch.tensor(graph_points, dtype=torch.float32),
            'graph_point_count': torch.tensor(len(graph_points), dtype=torch.int64),
            'pairs': torch.tensor(pairs, dtype=torch.int32),
            'connected': torch.tensor(connected, dtype=torch.bool),
            'valid': torch.tensor(valid, dtype=torch.bool),
        }
        if self.is_train and self.config.get("NMS_GT_TRAINING_NODES", False):
            item['gt_graph_points'] = torch.tensor(gt_graph_points, dtype=torch.float32)
            item['gt_graph_edges'] = torch.tensor(gt_graph_edges, dtype=torch.int64)
        return item


if __name__ == '__main__':
    test_graph_label_generator()
    # train, val, test = cityscale_data_partition()
    # print(f'cityscale train {len(train)} val {len(val)} test {len(test)}')
    # train, val, test = spacenet_data_partition()
    # print(f'spacenet train {len(train)} val {len(val)} test {len(test)}')
