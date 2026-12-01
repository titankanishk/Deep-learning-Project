# DeepGlobe Road Extraction using Segment Anything Model 2 (SAM 2)

This repository provides an end-to-end pipeline to run, evaluate, and benchmark **Meta's SAM 2 (Segment Anything Model 2)** on the **DeepGlobe Road Extraction** satellite imagery dataset.

---

## 📂 Project Structure

```text
├── metadata.csv                     # Dataset mapping (image_id, split, sat_image_path, mask_path)
├── class_dict.csv                   # Class RGB mapping (road: 255,255,255; background: 0,0,0)
├── train/                           # 6,226 Satellite tiles (*_sat.jpg) and masks (*_mask.png)
├── valid/                           # 1,243 Validation satellite images
├── test/                            # 1,101 Test satellite images
├── run_sam2.py                      # Production CLI runner for SAM 2 inference & evaluation
├── sam2_road_extraction.ipynb       # Interactive Jupyter Notebook (Visualizations, Prompts, Colab)
├── run_project.ps1                  # PowerShell one-click setup & runner script
├── requirements.txt                 # Project dependencies
└── outputs/                         # Saved diagnostic plots & evaluation metrics (auto-created)
```

---

## 🚀 Quick Start

### 1. Environment Setup
The project uses the local `.venv` virtual environment:
```powershell
# Activate virtual environment
.\.venv\Scripts\Activate.ps1

# Install required dependencies
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### 2. Run Inference & Evaluation

#### A. Prompt-Guided Road Segmentation (Recommended)
Simulate interactive road labeling by sampling positive road points along the ground-truth road network and background points:
```powershell
python run_sam2.py --num_samples 5 --model sam2_t.pt --mode prompt
```

#### B. Single Image Diagnostic
Run on a specific DeepGlobe image ID (e.g. `100034`):
```powershell
python run_sam2.py --image_id 100034 --model sam2_t.pt
```

#### C. Automatic Mask Generation (Zero-Shot Everything)
```powershell
python run_sam2.py --mode auto --num_samples 3 --model sam2_t.pt
```

---

## 📊 Evaluation Metrics

The script computes standard satellite road segmentation metrics:
- **IoU (Intersection-over-Union / Jaccard Index)**: $\frac{|P \cap GT|}{|P \cup GT|}$
- **Dice Coefficient / F1-Score**: $\frac{2 |P \cap GT|}{|P| + |GT|}$
- **Precision**: Proportion of predicted road pixels that are actual roads.
- **Recall**: Proportion of ground-truth road network successfully detected.

All numerical results are exported automatically to:
```text
outputs/sam2_evaluation_summary.csv
```

---

## 🖼️ Diagnostic Plots

For each evaluated image, a 4-panel diagnostic figure is saved in `outputs/sample_<IMAGE_ID>_sam2_result.png`:
1. **Input Satellite Image + Prompts**: Green circles = road points (+), Red X's = background points (-).
2. **Ground Truth Binary Road Mask**.
3. **SAM 2 Predicted Road Mask**.
4. **Error Overlay Map**:
   - 🟩 **Green (True Positive)**: Correctly predicted roads.
   - 🟦 **Blue (False Positive)**: Background mistakenly predicted as road.
   - 🟥 **Red (False Negative)**: Ground truth road missed by SAM 2.

---

## 🔬 Model Variants

You can choose different SAM 2 model sizes using the `--model` flag:
- `sam2_t.pt` (**Tiny, ~38MB**): Recommended for CPU and rapid prototyping.
- `sam2_s.pt` (**Small, ~92MB**): Balanced accuracy and latency.
- `sam2_b.pt` (**Base, ~160MB**): Higher detail on narrow roads.
- `sam2_l.pt` (**Large, ~450MB**): Best spatial accuracy (requires GPU).
