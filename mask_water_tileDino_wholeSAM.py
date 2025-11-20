import torch
import torchvision
import cv2
import numpy as np
import os
import sys
import datetime
import json
import argparse
from pathlib import Path
from tqdm import tqdm
from PIL import Image

# 可視化用ライブラリ
import supervision as sv

# --- ライブラリのインポート確認 ---
try:
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
except ImportError:
    print("[Error] SAM 2 library not found. Please install it.")
    sys.exit(1)

try:
    import groundingdino.datasets.transforms as T
    from groundingdino.util.inference import load_model, predict
except ImportError:
    print("[Error] Grounding DINO library not found. Please install it.")
    sys.exit(1)

# ==============================================================================
# ★ モデル・レジストリ
# ==============================================================================
MODEL_REGISTRY = {
    "gdino": {
        "swin_t": {
            "config": "./grounding_dino/groundingdino/config/GroundingDINO_SwinT_OGC.py",
            "checkpoint": "./gdino_checkpoints/groundingdino_swint_ogc.pth"
        },
        "swin_b": {
            "config": "./grounding_dino/groundingdino/config/GroundingDINO_SwinB_cfg.py",
            "checkpoint": "./gdino_checkpoints/groundingdino_swinb_cogcoor.pth"
        }
    },
    "sam2": {
        "large": {
            "config": "configs/sam2.1/sam2.1_hiera_l.yaml",
            "checkpoint": "./checkpoints/sam2.1_hiera_large.pt"
        },
        "base": {
            "config": "configs/sam2.1/sam2.1_hiera_b+.yaml",
            "checkpoint": "./checkpoints/sam2.1_hiera_base_plus.pt"
        }
    }
}

# ==============================================================================
# ★ 設定 (CONFIG)
# ==============================================================================
CONFIG = {
    "model_name": "swin_b", 
    "sam2_type": "large",

    "sam2_prompt_type": "box",
    "multimask_output": True,
    
    # ★ 追加: SAM2への入力バッチサイズ (OOM回避用)
    "sam_batch_size": 256,

    "save_bbox_visualization": True,

    "white_prompt": "ground. sand. grass. rock. soil. dry land. sandbank. tree. branch. marker. machine. box. tripod. white grain. white sand.",
    "white_box_threshold": 0.30,
    "white_text_threshold": 0.25,

    "black_prompt": "river. water. liquid. lake. sea. pond. canal.",
    "black_box_threshold": 0.25,
    "black_text_threshold": 0.25,
    
    # "input_dir": "../data",
    # "input_dir": "/home/taiki/dataset/20251115_uji/1_03",
    # "input_dir": "/home/taiki/dataset/20251115_uji/1_04",
    # "input_dir": "/home/taiki/dataset/20251115_uji/1_05_oblique",
    "input_dir": "/home/taiki/dataset/20251115_uji/1_06_manual",

    "output_base_dir": "output_masks_global_sam",
    
    "device": "cuda" if torch.cuda.is_available() else "cpu",

    "tile_size": 2048,
    "overlap": 512,
    "iou_threshold": 0.4
}

def parse_args():
    parser = argparse.ArgumentParser(description="Global SAM2 Mask Generation with Tiled DINO")
    parser.add_argument("--model_name", type=str, default=CONFIG["model_name"], choices=MODEL_REGISTRY["gdino"].keys())
    parser.add_argument("--sam2_type", type=str, default=CONFIG["sam2_type"], choices=MODEL_REGISTRY["sam2"].keys())
    parser.add_argument("--input_dir", type=str, default=CONFIG["input_dir"])
    parser.add_argument("--output_dir", type=str, default=CONFIG["output_base_dir"])
    return parser.parse_args()

def get_model_paths(gdino_name, sam2_name):
    if gdino_name not in MODEL_REGISTRY["gdino"]:
        raise ValueError(f"Unknown GDINO model: {gdino_name}")
    if sam2_name not in MODEL_REGISTRY["sam2"]:
        raise ValueError(f"Unknown SAM2 model: {sam2_name}")
    
    gdino_conf = MODEL_REGISTRY["gdino"][gdino_name]
    sam2_conf = MODEL_REGISTRY["sam2"][sam2_name]
    
    paths = {
        "gdino_config": gdino_conf["config"],
        "gdino_checkpoint": gdino_conf["checkpoint"],
        "sam2_config": sam2_conf["config"],
        "sam2_checkpoint": sam2_conf["checkpoint"]
    }
    
    check_files = [paths["gdino_config"], paths["gdino_checkpoint"], paths["sam2_checkpoint"]]
    missing = [p for p in check_files if not os.path.exists(p)]
    if missing:
        print("\n[Error] Missing model files:")
        for m in missing: print(f"  - {m}")
        sys.exit(1)
        
    return paths

def init_models(paths, device):
    print(f"Initializing models on {device}...")
    gdino_model = load_model(paths["gdino_config"], paths["gdino_checkpoint"], device=device)
    sam2_model = build_sam2(paths["sam2_config"], paths["sam2_checkpoint"], device=device)
    sam2_predictor = SAM2ImagePredictor(sam2_model)
    return gdino_model, sam2_predictor

def box_cxcywh_to_xyxy(x):
    x_c, y_c, w, h = x.unbind(-1)
    b = [(x_c - 0.5 * w), (y_c - 0.5 * h),
         (x_c + 0.5 * w), (y_c + 0.5 * h)]
    return torch.stack(b, dim=-1)

def visualize_and_save(src_img, white_info, black_info, save_path):
    annotated_frame = src_img.copy()
    BOX_THICKNESS = 4
    TEXT_SCALE = 1.5
    TEXT_THICKNESS = 2
    BOX_ALPHA = 0.2  # 透明度の設定 (0.0〜1.0: 小さいほど透明)

    def draw_dets(info_list, color_box, color_text):
        # リストが空の場合は現在のフレームをそのまま返す
        if not info_list: return annotated_frame
        
        xyxy = np.array([d['box'] for d in info_list])
        conf = np.array([d['score'] for d in info_list])
        class_ids = np.zeros(len(xyxy), dtype=int)
        labels = [f"{d['label']} {d['score']:.2f}" for d in info_list]
        
        detections = sv.Detections(xyxy=xyxy, confidence=conf, class_id=class_ids)

        # --- 【追加部分】半透明の塗りつぶし処理 ---
        # 現在のフレームをコピーして作業用のシーンを作成
        scene = annotated_frame.copy()
        overlay = scene.copy()
        
        # sv.ColorオブジェクトからBGRタプルを取得 (.as_bgr())
        bgr_color = color_box.as_bgr()

        for box in xyxy:
            x1, y1, x2, y2 = box.astype(int)
            # オーバーレイ画像に塗りつぶした四角形を描画 (thickness=-1)
            cv2.rectangle(overlay, (x1, y1), (x2, y2), bgr_color, -1)
        
        # 元の画像とオーバーレイを合成 (半透明化)
        scene = cv2.addWeighted(overlay, BOX_ALPHA, scene, 1 - BOX_ALPHA, 0)
        # -------------------------------------------

        # 既存のアノテーター設定
        box_annotator = sv.BoxAnnotator(color=color_box, thickness=BOX_THICKNESS)
        label_annotator = sv.LabelAnnotator(
            color=color_box, text_color=color_text, 
            text_scale=TEXT_SCALE, text_thickness=TEXT_THICKNESS
        )
        
        # 合成した画像(scene)に対して枠線とラベルを描画
        # 注意: scene=scene とすることで、塗りつぶし済み画像の上に描画します
        frame = box_annotator.annotate(scene=scene, detections=detections)
        frame = label_annotator.annotate(scene=frame, detections=detections, labels=labels)
        
        return frame

    # 実行
    annotated_frame = draw_dets(white_info, sv.Color(0, 255, 0), sv.Color.BLACK)
    annotated_frame = draw_dets(black_info, sv.Color(0, 0, 255), sv.Color.WHITE)
    
    cv2.imwrite(str(save_path), annotated_frame)

# ---------------------------------------------------------
# 1. DINO on Crop (修正版)
# ---------------------------------------------------------
def get_dino_boxes_on_crop(gdino_model, crop_img_rgb, prompt, box_thresh, text_thresh, device):
    h, w = crop_img_rgb.shape[:2]
    if h == 0 or w == 0:
        return None, None, None

    transform = T.Compose([
        T.RandomResize([800], max_size=1333),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    
    pil_img = Image.fromarray(crop_img_rgb) 
    img_tensor, _ = transform(pil_img, None)
    img_tensor = img_tensor.to(device)

    boxes, logits, phrases = predict(
        model=gdino_model,
        image=img_tensor,
        caption=prompt,
        box_threshold=box_thresh,
        text_threshold=text_thresh,
        device=device,
        remove_combined=True
    )

    if len(boxes) == 0:
        return None, None, None

    # Norm -> Pixel Local
    boxes_cxcywh = boxes.to(device)
    boxes_xyxy_norm = box_cxcywh_to_xyxy(boxes_cxcywh)
    scale = torch.Tensor([w, h, w, h]).to(device)
    boxes_xyxy_pixel = boxes_xyxy_norm * scale

    # ★ 修正: logitsも明示的に device へ送る
    return boxes_xyxy_pixel, logits.to(device), phrases

# ---------------------------------------------------------
# 2. Tiled Detection Only (修正版)
# ---------------------------------------------------------
def detect_boxes_tiled(gdino_model, full_img_rgb, prompt, box_thresh, text_thresh, device):
    """
    タイリングしてDINOを実行し、Global NMS後のBoxを返す。
    ここではSAM2は呼ばない。
    """
    full_h, full_w = full_img_rgb.shape[:2]
    
    TILE_SIZE = CONFIG["tile_size"]
    OVERLAP = CONFIG["overlap"]
    stride = TILE_SIZE - OVERLAP
    
    global_boxes_list = []
    global_logits_list = []
    global_phrases_list = []

    # タイリングループ
    for y in range(0, full_h, stride):
        for x in range(0, full_w, stride):
            x_end = min(x + TILE_SIZE, full_w)
            y_end = min(y + TILE_SIZE, full_h)
            
            crop_img = full_img_rgb[y:y_end, x:x_end]
            
            local_boxes, local_logits, local_phrases = get_dino_boxes_on_crop(
                gdino_model, crop_img, prompt, box_thresh, text_thresh, device
            )
            
            if local_boxes is not None:
                offset = torch.Tensor([x, y, x, y]).to(device)
                global_boxes = local_boxes + offset
                
                global_boxes_list.append(global_boxes)
                global_logits_list.append(local_logits)
                global_phrases_list.extend(local_phrases)

    if not global_boxes_list:
        return None, None, None

    # ★ 修正: 結合時に明示的に .to(device) を行うことで安全性を確保
    all_boxes = torch.cat(global_boxes_list, dim=0).to(device)
    all_logits = torch.cat(global_logits_list, dim=0).to(device)
    
    # Global NMS (入力が両方ともCUDAならエラーは出ません)
    iou_thresh = CONFIG.get("iou_threshold", 0.5)
    keep_indices = torchvision.ops.nms(all_boxes, all_logits, iou_thresh)
    
    final_boxes = all_boxes[keep_indices]
    final_logits = all_logits[keep_indices]
    final_phrases = [global_phrases_list[i] for i in keep_indices.cpu().numpy()]
    
    return final_boxes, final_logits, final_phrases

# ---------------------------------------------------------
# 3. SAM2 Inference (Batched)
# ---------------------------------------------------------
def predict_masks_batched(sam2_predictor, boxes, image_shape):
    """
    SAM2の推論をバッチ処理で行う。
    predictorには既に画像がセットされている前提。
    """
    if boxes is None or len(boxes) == 0:
        return np.zeros(image_shape[:2], dtype=bool)

    h, w = image_shape[:2]
    total_masks = []
    
    batch_size = CONFIG.get("sam_batch_size", 32)
    num_boxes = len(boxes)
    
    print(f"    - Running SAM2 on {num_boxes} boxes (Batch size: {batch_size})...")

    # バッチ処理ループ
    for i in range(0, num_boxes, batch_size):
        batch_boxes = boxes[i : i + batch_size] # (B, 4)
        
        input_boxes = None
        input_points = None
        input_labels = None

        if CONFIG.get("sam2_prompt_type", "box") == "box":
            input_boxes = batch_boxes
        elif CONFIG["sam2_prompt_type"] == "point":
            cx = (batch_boxes[:, 0] + batch_boxes[:, 2]) / 2
            cy = (batch_boxes[:, 1] + batch_boxes[:, 3]) / 2
            centers = torch.stack([cx, cy], dim=1)
            input_points = centers.unsqueeze(1).cpu().numpy()
            input_labels = np.ones((input_points.shape[0], 1), dtype=np.int32)

        with torch.inference_mode():
            # predictはTensorを受け取る設計になっていることが多いが
            # バージョンによってはCPU numpyを要求する場合もあるので注意
            # ここでは公式実装に合わせてTensor(Device)のまま渡す
            masks, scores, _ = sam2_predictor.predict(
                point_coords=input_points,
                point_labels=input_labels,
                box=input_boxes,
                multimask_output=CONFIG["multimask_output"],
            )
        
        # Post-process batch
        if masks.ndim == 4:
            if masks.shape[1] > 1:
                best_idx = np.argmax(scores, axis=1)
                batch_masks = masks[np.arange(masks.shape[0]), best_idx, :, :]
            else:
                batch_masks = masks.squeeze(1)
        else:
            batch_masks = masks
            
        # 結合用にCPUへ
        total_masks.append(batch_masks) # numpy array or cpu tensor expected from predictor

    # 全バッチの結果を結合 (N, H, W)
    if not total_masks:
        return np.zeros((h, w), dtype=bool)
        
    all_masks_np = np.concatenate(total_masks, axis=0)
    # 画像全体でのOR演算 (いずれかのBoxでマスクならTrue)
    combined_mask = np.any(all_masks_np, axis=0)
    
    return combined_mask

# ---------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------
def main():
    args = parse_args()
    
    CONFIG["model_name"] = args.model_name
    CONFIG["sam2_type"] = args.sam2_type
    CONFIG["input_dir"] = args.input_dir
    CONFIG["output_base_dir"] = args.output_dir
    
    paths = get_model_paths(CONFIG["model_name"], CONFIG["sam2_type"])
    
    input_dir_name = Path(CONFIG["input_dir"]).name
    if not input_dir_name: # もし空の場合（rootなど）の保険
        input_dir_name = "data"

    timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    
    # 例: "../data/my_dataset" -> "my_dataset_20250101-120000"
    output_folder_name = f"{input_dir_name}_{timestamp}"
    
    final_output_path = Path(CONFIG["output_base_dir"]) / output_folder_name


    mask_output_path = final_output_path / "masks"
    bbox_output_path = final_output_path / "bbox_vis"
    
    mask_output_path.mkdir(parents=True, exist_ok=True)
    if CONFIG["save_bbox_visualization"]:
        bbox_output_path.mkdir(parents=True, exist_ok=True)
    
    with open(final_output_path / "experiment_log.json", "w") as f:
        json.dump({"timestamp": timestamp, "config": CONFIG, "paths": paths}, f, indent=4)

    try:
        gdino_model, sam2_predictor = init_models(paths, CONFIG["device"])
    except Exception as e:
        print(f"Init Error: {e}")
        import traceback
        traceback.print_exc()
        return

    if not os.path.exists(CONFIG["input_dir"]):
        print(f"Error: Input dir {CONFIG['input_dir']} not found.")
        return
        
    valid_exts = ('.jpg', '.jpeg', '.png', '.bmp', '.JPG', '.PNG')
    files = [f for f in os.listdir(CONFIG["input_dir"]) if f.endswith(valid_exts)]
    print(f"Found {len(files)} images processing on {CONFIG['device']}.")

    results_log = []

    with torch.inference_mode():
        for filename in tqdm(files):
            image_path = os.path.join(CONFIG["input_dir"], filename)
            base_name = os.path.splitext(filename)[0]
            
            save_path_mask = mask_output_path / (base_name + ".png")
            save_path_bbox = bbox_output_path / (base_name + "_bbox.jpg")
            
            result_entry = {"filename": filename, "status": "success"}

            try:
                src_img = cv2.imread(image_path)
                if src_img is None:
                    print(f"Warning: Failed to load {filename}")
                    continue
                
                full_img_rgb = cv2.cvtColor(src_img, cv2.COLOR_BGR2RGB)
                h, w = src_img.shape[:2]

                # 画像Embedding
                sam2_predictor.set_image(full_img_rgb)
                
                # --- Step 1: Detect Boxes (White & Black) ---
                # ※ DINO内部で checkpoint が動いても no_grad なら許容される
                boxes_white, logits_white, phrases_white = detect_boxes_tiled(
                    gdino_model, full_img_rgb,
                    CONFIG["white_prompt"], CONFIG["white_box_threshold"], CONFIG["white_text_threshold"],
                    CONFIG["device"]
                )

                boxes_black, logits_black, phrases_black = detect_boxes_tiled(
                    gdino_model, full_img_rgb,
                    CONFIG["black_prompt"], CONFIG["black_box_threshold"], CONFIG["black_text_threshold"],
                    CONFIG["device"]
                )

                # --- Step 2: Generate Masks (Batched SAM) ---
                mask_white = predict_masks_batched(sam2_predictor, boxes_white, full_img_rgb.shape)
                mask_black = predict_masks_batched(sam2_predictor, boxes_black, full_img_rgb.shape)

                # --- Visualization Prep ---
                info_white = []
                if boxes_white is not None:
                    for i, b in enumerate(boxes_white.cpu().numpy()):
                        info_white.append({"label": phrases_white[i], "score": float(logits_white[i]), "box": b})
                
                info_black = []
                if boxes_black is not None:
                    for i, b in enumerate(boxes_black.cpu().numpy()):
                        info_black.append({"label": phrases_black[i], "score": float(logits_black[i]), "box": b})

                if CONFIG["save_bbox_visualization"]:
                    visualize_and_save(src_img, info_white, info_black, save_path_bbox)

                # --- Step 3: Combine Masks ---
                final_mask = np.zeros((h, w), dtype=np.uint8)
                
                if np.any(mask_white):
                    final_mask[mask_white] = 255
                if np.any(mask_black):
                    final_mask[mask_black] = 0

                cv2.imwrite(str(save_path_mask), final_mask)
                
                result_entry["detections_white"] = len(info_white)
                result_entry["detections_black"] = len(info_black)
                
            except Exception as e:
                print(f"Failed {filename}: {e}")
                import traceback
                traceback.print_exc()
                result_entry["status"] = f"error: {str(e)}"
            
            # Cache Clear
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            results_log.append(result_entry)
    
    with open(final_output_path / "results_summary.json", "w") as f:
        json.dump(results_log, f, indent=4)
        
    print(f"Done. Outputs: {final_output_path}")

if __name__ == "__main__":
    main()