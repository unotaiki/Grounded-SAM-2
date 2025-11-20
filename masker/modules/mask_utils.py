import numpy as np
import supervision as sv
import cv2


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