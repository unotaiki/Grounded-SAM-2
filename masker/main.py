import os
import sys
import datetime
import json
import argparse
import cv2
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm

# 分割したモジュールのインポート
from modules.config import CONFIG, MODEL_REGISTRY
from modules.models import get_model_paths, init_models
from modules.detector import detect_boxes_tiled
from modules.segmenter import predict_masks_batched
from modules.mask_utils import visualize_and_save
from modules.utils import box_cxcywh_to_xyxy

def parse_args():
    parser = argparse.ArgumentParser(description="Global SAM2 Mask Generation with Tiled DINO")
    parser.add_argument("--model_name", type=str, default=CONFIG["model_name"], choices=MODEL_REGISTRY["gdino"].keys())
    parser.add_argument("--sam2_type", type=str, default=CONFIG["sam2_type"], choices=MODEL_REGISTRY["sam2"].keys())
    parser.add_argument("--input_dir", type=str, default=CONFIG["input_dir"])
    parser.add_argument("--output_dir", type=str, default=CONFIG["output_base_dir"])
    return parser.parse_args()

def main():
    args = parse_args()
    
    # 設定の更新
    config = CONFIG.copy()
    config["model_name"] = args.model_name
    config["sam2_type"] = args.sam2_type
    config["input_dir"] = args.input_dir
    config["output_base_dir"] = args.output_dir
    
    # モデルパス取得と初期化
    paths = get_model_paths(MODEL_REGISTRY, config["model_name"], config["sam2_type"])
    
    # 出力ディレクトリ準備
    input_dir_name = Path(config["input_dir"]).name
    timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    output_folder_name = f"{input_dir_name}_{timestamp}"
    final_output_path = Path(config["output_base_dir"]) / output_folder_name

    mask_output_path = final_output_path / "masks"
    bbox_output_path = final_output_path / "bbox_vis"
    mask_output_path.mkdir(parents=True, exist_ok=True)
    if config["save_bbox_visualization"]:
        bbox_output_path.mkdir(parents=True, exist_ok=True)
    
    with open(final_output_path / "experiment_log.json", "w") as f:
        json.dump({"timestamp": timestamp, "config": config, "paths": paths}, f, indent=4)

    try:
        gdino_model, sam2_predictor = init_models(paths, config["device"])
    except Exception as e:
        print(f"Init Error: {e}")
        return

    if not os.path.exists(config["input_dir"]):
        print(f"Error: Input dir {config['input_dir']} not found.")
        return
        
    valid_exts = ('.jpg', '.jpeg', '.png', '.bmp', '.JPG', '.PNG')
    files = [f for f in os.listdir(config["input_dir"]) if f.endswith(valid_exts)]
    print(f"Found {len(files)} images processing on {config['device']}.")

    results_log = []

    with torch.inference_mode():
        for filename in tqdm(files):
            image_path = os.path.join(config["input_dir"], filename)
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

                # --- SAM2 Embedding ---
                sam2_predictor.set_image(full_img_rgb)
                
                # --- Step 1: Detect Boxes ---
                # White
                boxes_white, logits_white, phrases_white = detect_boxes_tiled(
                    gdino_model, full_img_rgb,
                    config["white_prompt"], config["white_box_threshold"], config["white_text_threshold"],
                    config
                )
                # Black
                boxes_black, logits_black, phrases_black = detect_boxes_tiled(
                    gdino_model, full_img_rgb,
                    config["black_prompt"], config["black_box_threshold"], config["black_text_threshold"],
                    config
                )

                # --- Step 2: Generate Masks ---
                mask_white = predict_masks_batched(sam2_predictor, boxes_white, full_img_rgb.shape, config)
                mask_black = predict_masks_batched(sam2_predictor, boxes_black, full_img_rgb.shape, config)

                # --- Step 3: Visualization & Saving ---
                if config["save_bbox_visualization"]:
                    info_white = [{"label": phrases_white[i], "score": float(logits_white[i]), "box": b} 
                                  for i, b in enumerate(boxes_white.cpu().numpy())] if boxes_white is not None else []
                    info_black = [{"label": phrases_black[i], "score": float(logits_black[i]), "box": b} 
                                  for i, b in enumerate(boxes_black.cpu().numpy())] if boxes_black is not None else []
                    
                    visualize_and_save(src_img, info_white, info_black, save_path_bbox)

                # Combine Masks
                final_mask = np.zeros((h, w), dtype=np.uint8)
                if np.any(mask_white): final_mask[mask_white] = 255
                if np.any(mask_black): final_mask[mask_black] = 0

                cv2.imwrite(str(save_path_mask), final_mask)
                
                result_entry["detections_white"] = len(boxes_white) if boxes_white is not None else 0
                result_entry["detections_black"] = len(boxes_black) if boxes_black is not None else 0
                
            except Exception as e:
                print(f"Failed {filename}: {e}")
                result_entry["status"] = f"error: {str(e)}"
            
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            results_log.append(result_entry)
    
    with open(final_output_path / "results_summary.json", "w") as f:
        json.dump(results_log, f, indent=4)
        
    print(f"Done. Outputs: {final_output_path}")

if __name__ == "__main__":
    main()