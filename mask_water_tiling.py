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
    # sys.path.append("./GroundingDINO") 
    from groundingdino.util.inference import load_model, load_image, predict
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
# ★ 設定 (CONFIG) - 閾値を個別に設定できるように変更
# ==============================================================================
CONFIG = {
    "model_name": "swin_b", 
    "sam2_type": "large",

    "sam2_prompt_type": "box", # "box" or "point"
    "multimask_output": True,

    # 可視化画像を保存するかどうか
    "save_bbox_visualization": True,

    # --- White (Land) Settings ---
    "white_prompt": "ground. sand. grass. rock. soil. dry land. sandbank. tree. branch. marker. machine. box. tripod",
    "white_box_threshold": 0.30,   # 白用の Box 閾値
    "white_text_threshold": 0.25,  # 白用の Text 閾値

    # --- Black (Water) Settings ---
    "black_prompt": "river. water. liquid. lake. sea. pond. canal.",
    "black_box_threshold": 0.25,   # 黒用の Box 閾値
    "black_text_threshold": 0.25,  # 黒用の Text 閾値
    
    # "input_dir": "../data",
    # "input_dir": "/home/taiki/dataset/20251115_uji/1_03",
    "input_dir": "/home/taiki/dataset/20251115_uji/1_04",
    
    "output_base_dir": "output_masks_local_select",
    
    "device": "cuda" if torch.cuda.is_available() else "cpu",

    "tile_size": 2048,
    "overlap": 1024,
    "ignore_margin": 256,
}

def parse_args():
    parser = argparse.ArgumentParser(description="Local Mask Generation")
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
    
    check_files = [
        paths["gdino_config"], 
        paths["gdino_checkpoint"], 
        paths["sam2_checkpoint"]
    ]
    
    missing = [p for p in check_files if not os.path.exists(p)]
    if missing:
        print("\n[Error] Missing model files:")
        for m in missing: print(f"  - {m}")
        sys.exit(1)
        
    return paths

def init_models(paths, device):
    print(f"Initializing models on {device}...")
    print(paths["sam2_config"], paths["sam2_checkpoint"])
    gdino_model = load_model(paths["gdino_config"], paths["gdino_checkpoint"], device=device)
    sam2_model = build_sam2(paths["sam2_config"], paths["sam2_checkpoint"], device=device)
    sam2_predictor = SAM2ImagePredictor(sam2_model)
    return gdino_model, sam2_predictor

def box_cxcywh_to_xyxy(x):
    x_c, y_c, w, h = x.unbind(-1)
    b = [(x_c - 0.5 * w), (y_c - 0.5 * h),
         (x_c + 0.5 * w), (y_c + 0.5 * h)]
    return torch.stack(b, dim=-1)

# 【変更点】引数に box_thresh, text_thresh を追加
def detect_and_get_mask(gdino_model, sam2_predictor, tensor_img, shape_hw, prompt, box_thresh, text_thresh, device):
    h, w = shape_hw
    
    # --- 1. Grounding DINO Predict ---
    # 引数で渡された閾値を使用
    boxes, logits, phrases = predict(
        model=gdino_model,
        image=tensor_img,
        caption=prompt,
        box_threshold=box_thresh,
        text_threshold=text_thresh,
        device=device
    )

    if len(boxes) == 0:
        return None, []

    # DINOの出力 boxes は (cx, cy, w, h) の正規化座標 (0~1)
    scale_tensor = torch.Tensor([w, h]).to(device)

    # SAM2への入力用変数
    input_boxes = None
    input_points = None
    input_labels = None

    # --- 2. Prompt Typeによる分岐 ---
    if CONFIG.get("sam2_prompt_type", "box") == "box":
        # === BOX モード ===
        boxes_xyxy = box_cxcywh_to_xyxy(boxes)
        boxes_pixel = boxes_xyxy * torch.Tensor([w, h, w, h])
        input_boxes = boxes_pixel.to(device)
        
    elif CONFIG["sam2_prompt_type"] == "point":
        # === POINT モード ===
        centers_normalized = boxes[:, :2].to(device)
        centers_pixel = centers_normalized * scale_tensor
        input_points = centers_pixel.unsqueeze(1).cpu().numpy()
        input_labels = np.ones((input_points.shape[0], 1), dtype=np.int32)

    # --- 3. SAM 2 Predict ---
    masks, scores, _ = sam2_predictor.predict(
        point_coords=input_points,
        point_labels=input_labels,
        box=input_boxes,
        multimask_output=CONFIG["multimask_output"],
    )

    # --- 4. 後処理 ---
    if masks.ndim == 4:
        masks = masks.squeeze(1)
    
    combined_mask = np.any(masks, axis=0)
    
    # --- 5. 可視化用情報の作成 ---
    detections_info = []
    boxes_xyxy = box_cxcywh_to_xyxy(boxes)
    boxes_pixel_cpu = (boxes_xyxy * torch.Tensor([w, h, w, h])).cpu().numpy()
    
    for i, box in enumerate(boxes_pixel_cpu):
        detections_info.append({
            "label": phrases[i],
            "score": float(logits[i]),
            "box": box
        })

    return combined_mask, detections_info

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

    # --- 2. Black (Water): Blue ---
    if black_info:
        xyxy = np.array([d['box'] for d in black_info])
        conf = np.array([d['score'] for d in black_info])
        class_ids = np.zeros(len(xyxy), dtype=int)
        
        labels = [f"{d['label']} {d['score']:.2f}" for d in black_info]
        
        detections = sv.Detections(
            xyxy=xyxy, 
            confidence=conf, 
            class_id=class_ids
        )
        
        blue_color = sv.Color(r=0, g=0, b=255)
        
        box_annotator = sv.BoxAnnotator(
            color=blue_color,
            thickness=BOX_THICKNESS
        )
        
        label_annotator = sv.LabelAnnotator(
            color=blue_color,
            text_color=sv.Color.WHITE,
            text_scale=TEXT_SCALE,
            text_thickness=TEXT_THICKNESS,
            text_position=sv.Position.CENTER
        )
        
        annotated_frame = box_annotator.annotate(scene=annotated_frame, detections=detections)
        annotated_frame = label_annotator.annotate(scene=annotated_frame, detections=detections, labels=labels)

    cv2.imwrite(str(save_path), annotated_frame)

# ---------------------------------------------------------
# 1. NMS (Non-Maximum Suppression) の実装
# ---------------------------------------------------------
def apply_nms(boxes_xyxy, logits, iou_threshold=0.5):
    """
    重複するBounding Boxを除去する。
    boxes_xyxy: (N, 4) Tensor, pixel coordinates
    logits: (N,) Tensor, scores
    """
    keep_indices = torchvision.ops.nms(boxes_xyxy, logits, iou_threshold)
    return keep_indices

# ---------------------------------------------------------
# 2. クロップ(または単体画像)に対する推論処理
#    (NMS導入 + Multimask対応)
# ---------------------------------------------------------
from PIL import Image
import groundingdino.datasets.transforms as T
def detect_on_crop(gdino_model, sam2_predictor, crop_img_rgb, prompt, box_thresh, text_thresh, device):
    """
    1つの画像パッチ（Crop）に対して DINO + SAM2 を実行する。
    """
    h, w = crop_img_rgb.shape[:2]
    
    # 画像の前処理（GroundingDINO用: PIL -> Tensor変換）
    transform = T.Compose([
        T.RandomResize([800], max_size=1333),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    
    pil_img = Image.fromarray(crop_img_rgb) 
    img_tensor, _ = transform(pil_img, None)
    img_tensor = img_tensor.to(device)

    # --- A. Grounding DINO Predict ---
    boxes, logits, phrases = predict(
        model=gdino_model,
        image=img_tensor,
        caption=prompt,
        box_threshold=box_thresh,
        text_threshold=text_thresh,
        device=device
    )

    if len(boxes) == 0:
        return None, []

    # ★★★ 【修正点】ここで明示的に device に転送する ★★★
    boxes = boxes.to(device)
    logits = logits.to(device)

    # --- B. NMS (Box処理) ---
    # cxcywh (norm) -> xyxy (pixel)
    boxes_xyxy_norm = box_cxcywh_to_xyxy(boxes)
    
    # ここでのエラーが解消されます (CUDA * CUDA になるため)
    boxes_xyxy_pixel = boxes_xyxy_norm * torch.Tensor([w, h, w, h]).to(device)
    
    # NMS 適用 (IoU閾値 0.5 で重複削除)
    keep_idxs = apply_nms(boxes_xyxy_pixel, logits, iou_threshold=0.5)
    
    # フィルタリング
    boxes_norm_filtered = boxes[keep_idxs] 
    boxes_pixel_filtered = boxes_xyxy_pixel[keep_idxs]
    logits_filtered = logits[keep_idxs]
    phrases_filtered = [phrases[i] for i in keep_idxs.cpu().numpy()]

    # --- C. Prompt Type 分岐 ---
    input_boxes = None
    input_points = None
    input_labels = None

    if CONFIG.get("sam2_prompt_type", "box") == "box":
        input_boxes = boxes_pixel_filtered # (N, 4)
        
    elif CONFIG.get("sam2_prompt_type") == "point":
        scale_tensor = torch.Tensor([w, h]).to(device)
        # Boxの中心点を計算 (Norm座標から計算)
        centers_normalized = boxes_norm_filtered[:, :2].to(device)
        centers_pixel = centers_normalized * scale_tensor
        input_points = centers_pixel.unsqueeze(1).cpu().numpy() # (N, 1, 2)
        input_labels = np.ones((input_points.shape[0], 1), dtype=np.int32)

    # --- D. SAM 2 Predict (Multimask = True) ---
    sam2_predictor.set_image(crop_img_rgb)
    
    masks, scores, _ = sam2_predictor.predict(
        point_coords=input_points,
        point_labels=input_labels,
        box=input_boxes,
        multimask_output=CONFIG["multimask_output"], # True
    )
    
    # --- E. ベストなマスクの選択 ---
    # masks: (N, 3, H, W) or (N, 1, H, W)
    if masks.ndim == 4:
        if masks.shape[1] > 1:
             # argmaxでベストスコアのインデックスを取得
            best_mask_indices = np.argmax(scores, axis=1) # (N,)
            # ファンシーインデックスで抽出
            final_masks = masks[np.arange(masks.shape[0]), best_mask_indices, :, :] # (N, H, W)
        else:
            final_masks = masks.squeeze(1)
    else:
        final_masks = masks

    # 統合マスク作成
    combined_mask = np.any(final_masks, axis=0) # (H, W) bool

    # 可視化用情報の作成
    detections_info = []
    # CPUに戻して保存用リストを作成
    boxes_pixel_cpu = boxes_pixel_filtered.cpu().numpy()
    
    for i, box in enumerate(boxes_pixel_cpu):
        detections_info.append({
            "label": phrases_filtered[i],
            "score": float(logits_filtered[i]),
            "box": box
        })

    return combined_mask, detections_info


# ---------------------------------------------------------
# 3. 画像分割 (Tiling) 処理のメイン関数
# ---------------------------------------------------------
def predict_with_tiling(gdino_model, sam2_predictor, full_img_bgr, prompt, box_thresh, text_thresh, device):
    """
    画像をタイル分割して推論し、結果をマージする。
    修正: 画像の端にあるTileではマージン削除を行わず、検出結果をそのまま採用する。
    """
    full_h, full_w = full_img_bgr.shape[:2]
    full_img_rgb = cv2.cvtColor(full_img_bgr, cv2.COLOR_BGR2RGB)
    
    # --- Tiling 設定 ---
    TILE_SIZE = CONFIG["tile_size"]
    OVERLAP = CONFIG["overlap"]
    IGNORE_MARGIN = CONFIG["ignore_margin"]

    stride = TILE_SIZE - OVERLAP
    
    # 結果格納用
    full_mask_accumulator = np.zeros((full_h, full_w), dtype=bool)
    all_detections = []

    # スライディングウィンドウ
    for y in range(0, full_h, stride):
        for x in range(0, full_w, stride):
            x_end = min(x + TILE_SIZE, full_w)
            y_end = min(y + TILE_SIZE, full_h)
            
            x_start = x
            y_start = y
            
            crop_img = full_img_rgb[y_start:y_end, x_start:x_end]
            if crop_img.size == 0: continue
            
            # 推論実行
            mask_crop, info_crop = detect_on_crop(
                gdino_model, sam2_predictor, crop_img, 
                prompt, box_thresh, text_thresh, device
            )
            
            if mask_crop is not None:
                # ==========================================================
                # --- 【修正】アーティファクト除去ロジックの改善 ---
                # 画像の端（Edge）にあるTileかどうかを判定
                # ==========================================================
                is_top_edge = (y_start == 0)
                is_bottom_edge = (y_end == full_h)
                is_left_edge = (x_start == 0)
                is_right_edge = (x_end == full_w)

                # いずれかの端に接しているタイルであれば「Edge Tile」とみなす
                is_edge_tile = is_top_edge or is_bottom_edge or is_left_edge or is_right_edge

                # ----------------------------------------------------------
                # 変更点: Edge Tileの場合はマージン処理をスキップする
                # （端の検出を最大限尊重するため）
                # ----------------------------------------------------------
                if not is_edge_tile:
                    h_crop, w_crop = mask_crop.shape
                    valid_mask = np.ones((h_crop, w_crop), dtype=bool)
                    
                    # 内部タイル（画像の真ん中あたり）の場合のみ、
                    # 重なり部分のアーティファクトを防ぐためにマージンを削る
                    if y_start > 0:
                        valid_mask[:IGNORE_MARGIN, :] = False
                    if y_end < full_h:
                        valid_mask[-IGNORE_MARGIN:, :] = False
                    if x_start > 0:
                        valid_mask[:, :IGNORE_MARGIN] = False
                    if x_end < full_w:
                        valid_mask[:, -IGNORE_MARGIN:] = False
                    
                    # マスクの積をとる
                    mask_crop = np.logical_and(mask_crop, valid_mask)
                
                # ==========================================================

                # マスクを元の位置に戻す (logical_or で結合)
                full_mask_accumulator[y_start:y_end, x_start:x_end] = \
                    np.logical_or(full_mask_accumulator[y_start:y_end, x_start:x_end], mask_crop)
                
                # バウンディングボックス座標のオフセット補正
                for info in info_crop:
                    local_box = info["box"] 
                    global_box = local_box + np.array([x_start, y_start, x_start, y_start])
                    
                    new_info = info.copy()
                    new_info["box"] = global_box
                    all_detections.append(new_info)

            # メモリ解放
            del crop_img, mask_crop

    del full_img_rgb
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return full_mask_accumulator, all_detections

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
        return

    if not os.path.exists(CONFIG["input_dir"]):
        print(f"Error: Input dir {CONFIG['input_dir']} not found.")
        return
        
    valid_exts = ('.jpg', '.jpeg', '.png', '.bmp', '.JPG', '.PNG')
    files = [f for f in os.listdir(CONFIG["input_dir"]) if f.endswith(valid_exts)]
    print(f"Found {len(files)} images.")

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
                
                # --- Step 1: White Prompt (Land) - Tiling ---
                mask_white, info_white = predict_with_tiling(
                    gdino_model, sam2_predictor, src_img,
                    CONFIG["white_prompt"], 
                    CONFIG["white_box_threshold"], 
                    CONFIG["white_text_threshold"],
                    CONFIG["device"]
                )

                # --- Step 2: Black Prompt (Water) - Tiling ---
                mask_black, info_black = predict_with_tiling(
                    gdino_model, sam2_predictor, src_img,
                    CONFIG["black_prompt"], 
                    CONFIG["black_box_threshold"], 
                    CONFIG["black_text_threshold"],
                    CONFIG["device"]
                )
                
                # 可視化の保存
                if CONFIG["save_bbox_visualization"]:
                    visualize_and_save(src_img, info_white, info_black, save_path_bbox)

                # Step 3: Combine Masks
                h, w = src_img.shape[:2]
                final_mask = np.zeros((h, w), dtype=np.uint8)
                
                if mask_white is not None:
                    final_mask[mask_white] = 255
                if mask_black is not None:
                    final_mask[mask_black] = 0

                cv2.imwrite(str(save_path_mask), final_mask)
                
                result_entry["detections_white"] = len(info_white)
                result_entry["detections_black"] = len(info_black)
                
                # ★変更点2: 変数を明示的に解放
                del src_img, mask_white, mask_black, info_white, info_black, final_mask

            except Exception as e:
                print(f"Failed {filename}: {e}")
                import traceback
                traceback.print_exc()
                result_entry["status"] = f"error: {str(e)}"
            
            # ★変更点3: 画像1枚ごとにキャッシュをクリア (最も重要)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            results_log.append(result_entry)
    
    with open(final_output_path / "results_summary.json", "w") as f:
        json.dump(results_log, f, indent=4)
        
    print(f"Done. Outputs: {final_output_path}")

if __name__ == "__main__":
    main()