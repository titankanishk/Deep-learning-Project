"""Three real SpaceNet tile checks for contribution modules (CPU only)."""

import pickle
import unittest
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from addict import Dict

EXTENSIONS_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = EXTENSIONS_DIR.parent
ROOT = PROJECT_ROOT / "sam_road"
for _p in (ROOT, EXTENSIONS_DIR, PROJECT_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import graph_utils
from dataset import GraphLabelGenerator, inject_false_positive_nodes
from model_roadplus import BilinearSamplerPlus, vectorized_curve_samples, vectorized_node_resampling
from node_diagnostics import node_set_discrepancy
from on_policy_nodes import build_on_policy_targets
from error_stratification import curvature_error_counts, junction_error_counts
from evaluate_deepglobe import _binary_metrics
TILES = ["AOI_2_Vegas_1001", "AOI_2_Vegas_1002", "AOI_2_Vegas_1003"]
CONFIG = Dict({
    "PATCH_SIZE": 256,
    "ROAD_NMS_RADIUS": 16,
    "ITSC_NMS_RADIUS": 8,
    "ITSC_THRESHOLD": 0.195,
    "ROAD_THRESHOLD": 0.341,
    "NEIGHBOR_RADIUS": 64,
    "MAX_NEIGHBOR_QUERIES": 16,
    "TOPO_SAMPLE_NUM": 128,
    "SNAP_TAU": 8,
    "AMBIGUITY_PX": 4,
    "CURVED_EVIDENCE": True,
})


class ContributionImageChecks(unittest.TestCase):
    def test_modules_on_three_spacenet_tiles(self):
        for tile in TILES:
            with self.subTest(tile=tile):
                road_path = ROOT / "spacenet" / "processed" / f"road_mask_{tile}.png"
                kp_path = ROOT / "spacenet" / "processed" / f"keypoint_mask_{tile}.png"
                graph_path = ROOT / "spacenet" / "RGB_1.0_meter" / f"{tile}__gt_graph.p"
                road = cv2.imread(str(road_path), cv2.IMREAD_GRAYSCALE)[:256, :256]
                keypoint = cv2.imread(str(kp_path), cv2.IMREAD_GRAYSCALE)[:256, :256]
                self.assertIsNotNone(road)
                self.assertIsNotNone(keypoint)

                scores = torch.from_numpy(np.stack([keypoint, road], axis=0).astype(np.float32) / 255.0)[None]
                candidate_rc = np.argwhere(road > 0)
                self.assertGreater(len(candidate_rc), 0)
                points = torch.tensor(candidate_rc[:12, ::-1].copy(), dtype=torch.float32)[None]
                argmax = vectorized_node_resampling(points, scores, radius=2, mode="argmax")
                softmax = vectorized_node_resampling(points, scores, radius=2, mode="softmax", temperature=0.1)
                self.assertEqual(tuple(argmax.shape), tuple(points.shape))
                self.assertTrue(torch.isfinite(softmax).all())
                self.assertTrue(torch.all(torch.linalg.vector_norm(softmax - points, dim=-1) <= 2.01))
                sampler = BilinearSamplerPlus(Dict({"PATCH_SIZE": 256, "RESAMPLE_MODE": "none"}))
                _, default_points, _ = sampler(torch.zeros(1, 2, 256, 256), points, scores, resample=True)
                self.assertTrue(torch.equal(default_points, points))

                pairs = [[(0, 0), (0, 0), (0, 0)]]
                connected = [[False, False, False]]
                valid = [[False, False, False]]
                fp_points, fp_pairs, fp_connected, fp_valid = inject_false_positive_nodes(
                    points[0].numpy(), pairs, connected, valid, road, 2, min_separation=8
                )
                self.assertGreaterEqual(len(fp_points), len(points[0]) + 1)
                self.assertTrue(any(v and not c for row_v, row_c in zip(fp_valid, fp_connected)
                                    for v, c in zip(row_v, row_c)))
                self.assertTrue(all(road[int(y), int(x)] < 32 for x, y in fp_points[len(points[0]):]))

                with graph_path.open("rb") as f:
                    graph = pickle.load(f)
                generator = GraphLabelGenerator(CONFIG, graph, lambda xy: np.stack([xy[:, 1], 400 - xy[:, 0]], axis=1))
                tangent, tangent_valid = generator.orientation_patch(((0, 0), (256, 256)))
                self.assertEqual(tangent.shape, (256, 256, 2))
                self.assertEqual(tangent_valid.shape, (256, 256))
                tangent_t = torch.from_numpy(tangent).permute(2, 0, 1)[None].requires_grad_()
                curve = vectorized_curve_samples(
                    points[:, :3], points[:, 3:6], scores[:, 1], tangent_t,
                    extend_length=8, num_points=150,
                )
                self.assertEqual(tuple(curve.shape), (1, 3, 150))
                self.assertTrue(torch.isfinite(curve).all())
                curve.sum().backward()
                self.assertIsNotNone(tangent_t.grad)

                gt_points, gt_edges = generator.patch_graph(((0, 0), (256, 256)), context=128)
                on_policy = build_on_policy_targets(
                    scores[0].numpy(), gt_points, gt_edges, CONFIG
                )
                self.assertEqual(on_policy[1].shape, (128, 16, 2))
                self.assertEqual(on_policy[2].shape, (128, 16))
                self.assertEqual(on_policy[3].shape, (128, 16))
                self.assertTrue(np.isfinite(on_policy[0]).all())

                discrepancy = node_set_discrepancy(
                    scores.permute(0, 2, 3, 1), points, CONFIG
                )
                self.assertTrue(all(np.isfinite(value) for value in discrepancy.values()))

                curvature = curvature_error_counts(road, road)
                self.assertTrue(all(value["fp"] == 0 and value["fn"] == 0 for value in curvature.values()))
                junctions = junction_error_counts(graph, graph)
                self.assertTrue(all(value["fp"] == 0 and value["fn"] == 0 for value in junctions.values()))

    def test_deepglobe_metrics_on_three_eval_images(self):
        image_dir = ROOT.parent / "data" / "deepglobe_roads" / "datasetdg" / "ROAD" / "eval"
        for image_path in sorted((image_dir / "images").glob("*_sat.jpg"))[:3]:
            with self.subTest(image=image_path.name):
                mask_path = image_dir / "masks" / f"{image_path.stem.removesuffix('_sat')}_mask.png"
                truth = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                truth = cv2.resize(truth, (truth.shape[1] // 2, truth.shape[0] // 2), interpolation=cv2.INTER_AREA) >= 128
                metrics = _binary_metrics(truth, truth)
                self.assertEqual(metrics["iou"], 1.0)
                self.assertAlmostEqual(metrics["cldice"], 1.0)
                self.assertAlmostEqual(metrics["skeleton_pseudo_f1_noisy"], 1.0)


if __name__ == "__main__":
    unittest.main()
