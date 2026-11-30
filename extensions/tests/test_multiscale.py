"""Unit and CUDA smoke tests for multi-scale TopoNet extensions."""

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
for _p in (ROOT, EXTENSIONS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from bridge_closure import (
    BRIDGE_FEATURE_DIM,
    BridgeClosureNet,
    apply_bridge_closures,
    extract_gated_bridge_candidates,
    label_bridge_candidates,
    sat2graph_to_xy,
    xy_to_sat2graph,
)
from dataset import apply_rgb_shadow_occlusion
from model_roadplus import SAMRoadplus, TopoNetPlus
from multiscale_toponet import (
    EndpointLocalContext,
    HighResStemSkip,
    MultiWidthBilinearCorridor,
    PairScaleFusion,
    ViTMidFeatureAdapter,
    apply_mask_gap_occlusion,
    decode_map_multiscale,
    soft_cldice_loss,
    soft_dice_loss,
)
from utils import load_config


CKPT_PATH = PROJECT_ROOT / "checkpoints" / "spacenet_vitb_256_e10.ckpt"


def _base_config(**overrides):
    cfg = load_config(str(ROOT / "experiments" / "configs" / "spacenet_samroadpp_baseline_full.yaml"))
    cfg.SAM_CKPT_PATH = None
    for k, v in overrides.items():
        cfg[k] = v
    return cfg


class MultiScaleTopoNetTests(unittest.TestCase):
    def test_zero_init_step0_equivalence_and_gradient_flow(self):
        torch.manual_seed(0)
        base_cfg = _base_config()
        ms_cfg = _base_config(
            MULTISCALE_PAIR_EVIDENCE=True,
            MULTISCALE_FINE_STRIDE=4,
            MULTISCALE_CORRIDOR=True,
            ENDPOINT_CONTEXT=True,
        )
        base_net = TopoNetPlus(base_cfg, 256).eval()
        ms_net = TopoNetPlus(ms_cfg, 256).eval()
        ms_net.load_state_dict(base_net.state_dict(), strict=False)

        pts = torch.tensor([[[20.0, 30.0], [50.0, 45.0], [90.0, 100.0]]])
        pt_feats = torch.randn(1, 3, 256)
        fine_feats = torch.randn(1, 3, 64, requires_grad=True)
        pairs = torch.tensor([[[[0, 1], [0, 2]]]], dtype=torch.long)
        valid = torch.tensor([[[True, True]]])
        mask_scores = torch.rand(1, 2, 256, 256)

        with torch.no_grad():
            base_logits, _ = base_net(pts, pt_feats, pts, pt_feats, pairs, valid, mask_scores)
            ms_logits, _ = ms_net(
                pts, pt_feats, pts, pt_feats, pairs, valid, mask_scores,
                fine_features=fine_feats, fine_features_o=fine_feats,
            )
        self.assertTrue(torch.allclose(base_logits, ms_logits, atol=1e-5))

        ms_net.train()
        # Step 1: res_proj layers receive immediate gradients; after 1 SGD step all modules receive grads.
        opt = torch.optim.SGD(ms_net.parameters(), lr=0.1)
        opt.zero_grad()
        logits, _ = ms_net(
            pts, pt_feats, pts, pt_feats, pairs, valid, mask_scores,
            fine_features=fine_feats, fine_features_o=fine_feats,
        )
        logits.sum().backward()
        self.assertGreater(ms_net.pair_scale_fusion.res_proj.weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(ms_net.ms_corridor.res_proj.weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(ms_net.endpoint_ctx.res_proj.weight.grad.abs().sum().item(), 0.0)
        opt.step()

        opt.zero_grad()
        logits2, _ = ms_net(
            pts, pt_feats, pts, pt_feats, pairs, valid, mask_scores,
            fine_features=fine_feats, fine_features_o=fine_feats,
        )
        logits2.sum().backward()
        self.assertGreater(ms_net.pair_scale_fusion.scale_gate.weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(ms_net.ms_corridor.conv[0].weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(ms_net.endpoint_ctx.mlp[0].weight.grad.abs().sum().item(), 0.0)
        self.assertIsNotNone(fine_feats.grad)

    def test_decode_map_multiscale_matches_sequential_map_decoder(self):
        cfg = _base_config(MULTISCALE_PAIR_EVIDENCE=True)
        model = SAMRoadplus(cfg).eval()
        emb = torch.randn(2, 256, 16, 16)
        with torch.no_grad():
            seq_out = model.map_decoder(emb)
            ms_out, feats = decode_map_multiscale(model.map_decoder, emb)
        self.assertTrue(torch.allclose(seq_out, ms_out, atol=1e-6))
        self.assertEqual(tuple(feats["8"].shape), (2, 128, 32, 32))
        self.assertEqual(tuple(feats["4"].shape), (2, 64, 64, 64))
        self.assertEqual(tuple(feats["2"].shape), (2, 32, 128, 128))

    def test_warm_start_from_spacenet_e10_checkpoint(self):
        if not CKPT_PATH.is_file():
            self.skipTest(f"Checkpoint not present: {CKPT_PATH}")
        cfg = load_config(str(ROOT / "experiments" / "configs" / "screen_ms_pair_corridor_ctx.yaml"))
        cfg.SAM_CKPT_PATH = str(CKPT_PATH)
        model = SAMRoadplus(cfg)
        self.assertIn("topo_net.pair_proj.weight", model.matched_param_names)
        self.assertIn("map_decoder.7.weight", model.matched_param_names)
        self.assertIn("image_encoder.neck.0.weight", model.matched_param_names)

    def test_cuda_mixed_precision_forward_backward_and_infer_path(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        tile_path = ROOT / "spacenet" / "RGB_1.0_meter" / "AOI_2_Vegas_1001__rgb.png"
        if not tile_path.is_file():
            self.skipTest(f"Tile missing: {tile_path}")

        img = cv2.cvtColor(cv2.imread(str(tile_path)), cv2.COLOR_BGR2RGB)[:256, :256]
        rgb = torch.from_numpy(img).float()[None].cuda()

        cfg = load_config(str(ROOT / "experiments" / "configs" / "screen_ms_vit_mid.yaml"))
        cfg.MULTISCALE_CORRIDOR = True
        cfg.ENDPOINT_CONTEXT = True
        cfg.SAM_CKPT_PATH = str(CKPT_PATH) if CKPT_PATH.is_file() else None
        model = SAMRoadplus(cfg).cuda()
        model.train()

        pts = torch.tensor([[[32.0, 32.0], [64.0, 36.0], [96.0, 80.0], [120.0, 120.0]]], device="cuda")
        pairs = torch.tensor([[[[0, 1], [0, 2], [0, 3]]]], device="cuda", dtype=torch.long)
        valid = torch.ones(1, 1, 3, device="cuda", dtype=torch.bool)

        with torch.amp.autocast("cuda", dtype=torch.float16):
            mask_logits, mask_scores, topo_logits, topo_scores, _, _, _, _, _ = model(rgb, pts, pairs, valid)
            loss = mask_logits.mean() + topo_logits.mean()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(topo_scores).all())
        loss.backward()

        model.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            m_scores, packed, orient = model.infer_masks_and_img_features(rgb)
            self.assertIsInstance(packed, dict)
            infer_scores = model.infer_toponet(
                packed, pts, pairs, valid, m_scores.permute(0, 3, 1, 2), orient
            )
        self.assertEqual(tuple(infer_scores.shape), (1, 1, 3, 1))
        self.assertTrue(torch.isfinite(infer_scores).all())
        self.assertIsNotNone(model.topo_net.last_scale_gate_mean)

    def test_hybrid_cldice_step0_parity_losses_and_cuda_fp16(self):
        # 1. Step-0 exact logit parity with baseline SAMRoadplus
        torch.manual_seed(0)
        base_cfg = _base_config()
        hyb_cfg = load_config(str(ROOT / "experiments" / "configs" / "screen_ms_hybrid_cldice.yaml"))
        hyb_cfg.SAM_CKPT_PATH = None

        base_m = SAMRoadplus(base_cfg).eval()
        hyb_m = SAMRoadplus(hyb_cfg).eval()
        hyb_m.load_state_dict(base_m.state_dict(), strict=False)

        rgb = torch.randint(0, 255, (1, 256, 256, 3), dtype=torch.float32)
        pts = torch.tensor([[[24.0, 32.0], [56.0, 48.0], [96.0, 96.0]]])
        pairs = torch.tensor([[[[0, 1], [0, 2]]]], dtype=torch.long)
        valid = torch.tensor([[[True, True]]])
        with torch.no_grad():
            bm_log, _, bt_log, *_ = base_m(rgb, pts, pairs, valid)
            hm_log, _, ht_log, *_ = hyb_m(rgb, pts, pairs, valid)
        self.assertTrue(torch.allclose(bm_log, hm_log, atol=1e-4))
        self.assertTrue(torch.allclose(bt_log, ht_log, atol=1e-4))

        # 2. Loss safety (empty + populated masks in fp16)
        empty = torch.zeros(1, 1, 64, 64)
        logits_zero = torch.full((1, 1, 64, 64), -5.0, dtype=torch.float16, requires_grad=True)
        self.assertTrue(torch.isfinite(soft_dice_loss(logits_zero, empty)))
        self.assertTrue(torch.isfinite(soft_cldice_loss(logits_zero, empty, iter_=3)))

        line_tgt = torch.zeros(1, 1, 64, 64)
        line_tgt[:, :, 28:34, 8:56] = 1.0
        cl_loss = soft_cldice_loss(logits_zero, line_tgt, iter_=3)
        self.assertTrue(torch.isfinite(cl_loss))
        self.assertGreater(float(cl_loss), 0.1)

        occ = apply_mask_gap_occlusion(torch.ones(2, 2, 64, 64), prob=1.0)
        self.assertLess(float(occ.min()), 0.2)

        # 3. Full gradient flow across every new module + CUDA fp16 inference check
        if not torch.cuda.is_available():
            return
        hyb_m = SAMRoadplus(hyb_cfg).cuda()
        hyb_m.train()
        batch = {
            "rgb": rgb.cuda(),
            "keypoint_mask": torch.zeros(1, 256, 256, device="cuda"),
            "road_mask": torch.ones(1, 256, 256, device="cuda") * 0.0,
            "graph_points": pts.cuda(),
            "pairs": pairs.cuda(),
            "valid": valid.cuda(),
            "connected": torch.tensor([[[True, False]]], device="cuda"),
            "graph_point_count": torch.tensor([3], device="cuda"),
        }
        batch["road_mask"][:, 28:34, 16:80] = 1.0
        batch["keypoint_mask"][:, 28:32, 20:24] = 1.0

        opt = torch.optim.SGD(hyb_m.parameters(), lr=0.05)
        for step in range(2):
            opt.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.float16):
                loss = hyb_m.training_step(batch, step)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            if step == 0:
                self.assertGreater(hyb_m.high_res_stem.proj_s4.weight.grad.abs().sum().item(), 0.0)
                self.assertGreater(hyb_m.high_res_stem.proj_s2.weight.grad.abs().sum().item(), 0.0)
                self.assertGreater(hyb_m.vit_mid_adapter.res_conv.weight.grad.abs().sum().item(), 0.0)
                self.assertGreater(hyb_m.vit_mid_extra_adapters["8"].res_conv.weight.grad.abs().sum().item(), 0.0)
                self.assertGreater(hyb_m.fine_spatial_adapter.conv.weight.grad.abs().sum().item(), 0.0)
                self.assertGreater(hyb_m.topo_net.pair_scale_fusion.res_proj.weight.grad.abs().sum().item(), 0.0)
                self.assertGreater(hyb_m.topo_net.endpoint_ctx.res_proj.weight.grad.abs().sum().item(), 0.0)
            opt.step()

        hyb_m.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            hyb_m.validation_step(batch, 0)
            m_scores, packed, orient = hyb_m.infer_masks_and_img_features(batch["rgb"])
            scores = hyb_m.infer_toponet(packed, pts.cuda(), pairs.cuda(), valid.cuda(), m_scores.permute(0, 3, 1, 2), orient)
        self.assertTrue(torch.isfinite(scores).all())

    def test_exp6_shadow_aug_road_focused_gaps_and_focal_fp16(self):
        # 1. RGB shadow augmentation safety and annotation preservation
        np.random.seed(42)
        rgb_in = np.full((64, 64, 3), 200, dtype=np.uint8)
        road_gt = np.zeros((64, 64), dtype=np.uint8)
        road_gt[28:36, :] = 255
        unchanged = apply_rgb_shadow_occlusion(rgb_in, road_gt, prob=0.0)
        self.assertTrue(np.array_equal(unchanged, rgb_in))

        shadowed = apply_rgb_shadow_occlusion(rgb_in, road_gt, prob=1.0)
        self.assertEqual(shadowed.dtype, np.uint8)
        self.assertEqual(shadowed.shape, rgb_in.shape)
        self.assertLess(float(shadowed.mean()), float(rgb_in.mean()))
        self.assertTrue(np.all(shadowed <= 255))

        # 2. Road-focused mask gap occlusion hits positive road pixels reliably
        torch.manual_seed(7)
        scores = torch.zeros(2, 2, 128, 128)
        scores[:, 1, 60:64, 16:112] = 0.9
        occ = apply_mask_gap_occlusion(scores, prob=1.0, num_holes=3, min_size=10, max_size=12, road_focused=True)
        for bi in range(2):
            road_strip = occ[bi, 1, 60:64, 16:112]
            self.assertLess(float(road_strip.min()), 0.25)

        # 3. Exp 6 config step-0 parity + CUDA fp16 training with Focal topo loss + RGB/mask invariance in eval
        exp6_cfg = load_config(str(ROOT / "experiments" / "configs" / "screen_ms_exp6.yaml"))
        exp6_cfg.SAM_CKPT_PATH = None
        self.assertEqual(float(exp6_cfg.KP_DICE_WEIGHT), 0.0)
        self.assertGreater(float(exp6_cfg.TOPO_FOCAL_GAMMA), 0.0)
        self.assertGreater(float(exp6_cfg.RGB_SHADOW_AUG_PROB), 0.0)
        self.assertTrue(bool(exp6_cfg.MASK_GAP_ROAD_FOCUSED))
        self.assertTrue(bool(exp6_cfg.SAVE_LAST_ONLY))

        torch.manual_seed(0)
        base_cfg = _base_config()
        base_m = SAMRoadplus(base_cfg).eval()
        exp6_m = SAMRoadplus(exp6_cfg).eval()
        exp6_m.load_state_dict(base_m.state_dict(), strict=False)

        rgb = torch.randint(0, 255, (1, 256, 256, 3), dtype=torch.float32)
        pts = torch.tensor([[[24.0, 32.0], [56.0, 48.0], [96.0, 96.0]]])
        pairs = torch.tensor([[[[0, 1], [0, 2]]]], dtype=torch.long)
        valid = torch.tensor([[[True, True]]])
        with torch.no_grad():
            bm_log, _, bt_log, *_ = base_m(rgb, pts, pairs, valid)
            e6_log, _, e6_tlog, *_ = exp6_m(rgb, pts, pairs, valid)
        self.assertTrue(torch.allclose(bm_log, e6_log, atol=1e-4))
        self.assertTrue(torch.allclose(bt_log, e6_tlog, atol=1e-4))

        if not torch.cuda.is_available():
            return
        exp6_m = SAMRoadplus(exp6_cfg).cuda().train()
        batch = {
            "rgb": rgb.cuda(),
            "keypoint_mask": torch.zeros(1, 256, 256, device="cuda"),
            "road_mask": torch.zeros(1, 256, 256, device="cuda"),
            "graph_points": pts.cuda(),
            "pairs": pairs.cuda(),
            "valid": valid.cuda(),
            "connected": torch.tensor([[[True, False]]], device="cuda"),
            "graph_point_count": torch.tensor([3], device="cuda"),
        }
        batch["road_mask"][:, 28:34, 16:80] = 1.0
        batch["keypoint_mask"][:, 28:32, 20:24] = 1.0

        opt = torch.optim.SGD(exp6_m.parameters(), lr=0.05)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            loss = exp6_m.training_step(batch, 0)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertGreater(exp6_m.high_res_stem.proj_s4.weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(exp6_m.topo_net.endpoint_ctx.res_proj.weight.grad.abs().sum().item(), 0.0)
        opt.step()

        exp6_m.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            exp6_m.validation_step(batch, 0)
            m_scores, packed, orient = exp6_m.infer_masks_and_img_features(batch["rgb"])
            out_scores = exp6_m.infer_toponet(
                packed, pts.cuda(), pairs.cuda(), valid.cuda(), m_scores.permute(0, 3, 1, 2), orient
            )
        self.assertTrue(torch.isfinite(out_scores).all())

    def test_model2_decoupled_road_head_isolation_step0_and_cuda_fp16(self):
        cfg = load_config(str(ROOT / "experiments" / "configs" / "model2_decoupled_head.yaml"))
        cfg.SAM_CKPT_PATH = None
        self.assertTrue(bool(cfg.DECOUPLED_ROAD_HEAD))
        self.assertTrue(bool(cfg.DETACH_ROAD_BASE))
        self.assertEqual(float(cfg.KP_DICE_WEIGHT), 0.0)
        self.assertAlmostEqual(float(cfg.RGB_SHADOW_STRENGTH_MIN), 0.20, places=4)
        self.assertAlmostEqual(float(cfg.RGB_SHADOW_STRENGTH_MAX), 0.40, places=4)

        torch.manual_seed(0)
        base_cfg = _base_config()
        base_m = SAMRoadplus(base_cfg).eval()
        m2 = SAMRoadplus(cfg).eval()
        m2.load_state_dict(base_m.state_dict(), strict=False)

        rgb = torch.randint(0, 255, (1, 256, 256, 3), dtype=torch.float32)
        pts = torch.tensor([[[24.0, 32.0], [56.0, 48.0], [96.0, 96.0]]])
        pairs = torch.tensor([[[[0, 1], [0, 2]]]], dtype=torch.long)
        valid = torch.tensor([[[True, True]]])
        with torch.no_grad():
            bm_log, _, bt_log, *_ = base_m(rgb, pts, pairs, valid)
            m2_log, _, m2_tlog, *_ = m2(rgb, pts, pairs, valid)
        self.assertTrue(torch.allclose(bm_log, m2_log, atol=1e-4))
        self.assertTrue(torch.allclose(bt_log, m2_tlog, atol=1e-4))

        # Step 0: decoupled road head res_head & topo_net receive immediate grads while KP bias is isolated from road_cldice
        m2.train()
        opt_cpu = torch.optim.SGD(m2.parameters(), lr=0.05)
        road_tgt = torch.zeros(1, 1, 256, 256)
        road_tgt[:, :, 40:46, 20:100] = 1.0
        opt_cpu.zero_grad()
        m_logits, _, t_logits, *_ = m2(rgb, pts, pairs, valid)
        road_cldice = soft_cldice_loss(m_logits[..., 1:2].permute(0, 3, 1, 2), road_tgt, iter_=3)
        road_cldice.backward(retain_graph=True)
        self.assertGreater(m2.decoupled_road_head.res_head.weight.grad.abs().sum().item(), 0.0)
        self.assertEqual(m2.map_decoder[7].bias.grad[0].abs().item(), 0.0)
        # Also backprop topo logits so vit_mid_adapter wakes from step 0 -> mid_res != 0
        t_logits.sum().backward()
        opt_cpu.step()

        # Step 1: gradients now propagate cleanly into HighResStemSkip & mid_proj_s4 while KP stays 0 for road_cldice
        opt_cpu.zero_grad()
        m_logits2, *_ = m2(rgb, pts, pairs, valid)
        road_cldice2 = soft_cldice_loss(m_logits2[..., 1:2].permute(0, 3, 1, 2), road_tgt, iter_=3)
        road_cldice2.backward()
        self.assertGreater(m2.high_res_stem.proj_s4.weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(m2.high_res_stem.proj_s2.weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(m2.decoupled_road_head.mid_proj_s4.weight.grad.abs().sum().item(), 0.0)
        self.assertEqual(m2.map_decoder[7].bias.grad[0].abs().item(), 0.0)

        if not torch.cuda.is_available():
            return
        m2 = SAMRoadplus(cfg).cuda().train()
        batch = {
            "rgb": rgb.cuda(),
            "keypoint_mask": torch.zeros(1, 256, 256, device="cuda"),
            "road_mask": torch.zeros(1, 256, 256, device="cuda"),
            "graph_points": pts.cuda(),
            "pairs": pairs.cuda(),
            "valid": valid.cuda(),
            "connected": torch.tensor([[[True, False]]], device="cuda"),
            "graph_point_count": torch.tensor([3], device="cuda"),
        }
        batch["road_mask"][:, 40:46, 20:100] = 1.0
        batch["keypoint_mask"][:, 40:44, 22:26] = 1.0
        opt = torch.optim.SGD(m2.parameters(), lr=0.05)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            loss = m2.training_step(batch, 0)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertGreater(m2.decoupled_road_head.res_head.weight.grad.abs().sum().item(), 0.0)
        opt.step()

        m2.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            m_scores, packed, orient = m2.infer_masks_and_img_features(batch["rgb"])
            out_scores = m2.infer_toponet(
                packed, pts.cuda(), pairs.cuda(), valid.cuda(), m_scores.permute(0, 3, 1, 2), orient
            )
        self.assertTrue(torch.isfinite(out_scores).all())

    def test_model1_bridge_closure_gate_symmetry_labeling_and_net(self):
        # Round-trip sat2graph <-> xy
        nodes_xy = np.array([
            [40.0, 100.0],   # 0: chain end deg=1
            [70.0, 100.0],   # 1: chain mid deg=2
            [100.0, 100.0],  # 2: broken stub deg=1
            [175.0, 100.0],  # 3: >64px gap stub deg=1 (75px from node 2)
            [210.0, 100.0],  # 4: deg=1
            [70.0, 140.0],   # 5: side node deg=2 connected to 1 and 6
            [100.0, 140.0],  # 6: deg=2 connected to 5 and 1
        ], dtype=np.float32)
        base_edges = np.array([[0, 1], [1, 2], [3, 4], [1, 5], [5, 6], [6, 1]], dtype=np.int64)
        adj = xy_to_sat2graph(nodes_xy, base_edges, img_size=400)
        rt_xy, rt_edges = sat2graph_to_xy(adj, img_size=400)
        self.assertEqual(len(rt_xy), len(nodes_xy))
        self.assertEqual(len(rt_edges), len(base_edges))

        road = np.zeros((400, 400), dtype=np.float32)
        kp = np.zeros((400, 400), dtype=np.float32)
        road[98:103, 35:215] = 230.0
        pairs, feats = extract_gated_bridge_candidates(
            nodes_xy, base_edges, road, kp, max_radius=96.0, detour_ratio=3.5
        )
        pair_set = {(int(u), int(v)) for u, v in pairs}
        self.assertIn((2, 3), pair_set)     # >64 px broken bridge captured
        self.assertNotIn((0, 2), pair_set)  # already connected cleanly (dist=60, path=60)
        self.assertNotIn((5, 6), pair_set)  # deg>=2 interior block excluded
        self.assertEqual(feats.shape[1], BRIDGE_FEATURE_DIM)

        # Verify invariance under node order swap (swap node 2 and 3 indices)
        perm = np.array([0, 1, 3, 2, 4, 5, 6], dtype=np.int64)
        inv = np.argsort(perm)
        pairs_swapped, feats_swapped = extract_gated_bridge_candidates(
            nodes_xy[perm], inv[base_edges], road, kp, max_radius=96.0, detour_ratio=3.5
        )
        idx_orig = [i for i, p in enumerate(pairs) if tuple(p) == (2, 3)][0]
        idx_swap = [i for i, p in enumerate(pairs_swapped) if tuple(p) == (2, 3)][0]
        self.assertTrue(np.allclose(feats[idx_orig], feats_swapped[idx_swap], atol=1e-5))

        # Ground-truth corridor labeling marks (2, 3) positive along GT straight road
        gt_nodes = np.array([[40.0, 100.0], [100.0, 100.0], [175.0, 100.0], [210.0, 100.0]], dtype=np.float32)
        gt_edges = np.array([[0, 1], [1, 2], [2, 3]], dtype=np.int64)
        gt_dict = xy_to_sat2graph(gt_nodes, gt_edges, img_size=400)
        labels = label_bridge_candidates(nodes_xy, pairs, gt_dict, img_size=400)
        self.assertEqual(float(labels[idx_orig]), 1.0)

        # BridgeClosureNet forward + backward + edge merge
        net = BridgeClosureNet()
        x = torch.tensor(feats, dtype=torch.float32)
        y = torch.tensor(labels, dtype=torch.float32)
        logits = net(x)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y)
        loss.backward()
        self.assertGreater(net.head.weight.grad.abs().sum().item(), 0.0)
        probs = torch.sigmoid(logits).detach().numpy()
        merged = apply_bridge_closures(base_edges, pairs, np.where(np.arange(len(probs)) == idx_orig, 0.9, 0.1), threshold=0.5)
        self.assertEqual(len(merged), len(base_edges) + 1)


if __name__ == "__main__":
    unittest.main()
