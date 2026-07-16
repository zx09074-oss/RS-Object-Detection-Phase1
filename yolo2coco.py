import os
import json
import cv2
from tqdm import tqdm

# === 路径配置 ===
DATA_ROOT = '/root/autodl-tmp/data'
SAVE_DIR = '/root/autodl-tmp/data/annotations'
if not os.path.exists(SAVE_DIR): os.makedirs(SAVE_DIR)

# 25个类别（严格对应你的 dataset.yaml 顺序）
CLASSES = [
    'HM', 'LQS', 'QHS', 'MS', 'A1_SU-35', 'A2_C-130', 'A3_C-17', 'A4_C-5', 
    'A5_F-16', 'A6_TU-160', 'A7_E-3', 'A8_B-52', 'A9_P-3C', 'A10_B-1B', 
    'A11_E-8', 'A12_TU-22', 'A13_F-15', 'A14_KC-135', 'A15_F-22', 'A16_FA-18', 
    'A17_TU-95', 'A18_KC-10', 'A19_SU-34', 'A20_SU-24', 'FSC'
]

def convert(mode='train'):
    img_dir = os.path.join(DATA_ROOT, 'images', mode)
    lbl_dir = os.path.join(DATA_ROOT, 'labels', mode)
    
    res = {
        "images": [],
        "annotations": [],
        "categories": [{"id": i, "name": name} for i, name in enumerate(CLASSES)]
    }
    
    ann_id, img_id = 0, 0
    if not os.path.exists(img_dir):
        print(f"警告：找不到目录 {img_dir}，跳过...")
        return

    file_list = [f for f in os.listdir(img_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    
    for file_name in tqdm(file_list, desc=f"Converting {mode}"):
        img_path = os.path.join(img_dir, file_name)
        img = cv2.imread(img_path)
        if img is None: continue
        h, w, _ = img.shape
        
        res["images"].append({
            "file_name": file_name,
            "height": h,
            "width": w,
            "id": img_id
        })
        
        txt_name = os.path.splitext(file_name)[0] + '.txt'
        txt_path = os.path.join(lbl_dir, txt_name)
        
        if os.path.exists(txt_path):
            with open(txt_path, 'r') as f:
                for line in f.readlines():
                    data = line.strip().split()
                    if len(data) < 5: continue
                    cls_id = int(data[0])
                    cx, cy, bw, bh = map(float, data[1:])
                    
                    # YOLO归一化中心坐标 -> COCO像素左上角坐标
                    abs_w = bw * w
                    abs_h = bh * h
                    x_min = (cx * w) - (abs_w / 2)
                    y_min = (cy * h) - (abs_h / 2)
                    
                    res["annotations"].append({
                        "segmentation": [],
                        "area": abs_w * abs_h,
                        "iscrowd": 0,
                        "image_id": img_id,
                        "bbox": [x_min, y_min, abs_w, abs_h],
                        "category_id": cls_id,
                        "id": ann_id
                    })
                    ann_id += 1
        img_id += 1

    with open(os.path.join(SAVE_DIR, f'{mode}.json'), 'w') as f:
        json.dump(res, f)

if __name__ == '__main__':
    convert('train')
    convert('val')
    print(f"\n🎉 转换完成！赵翔，高质量JSON已生成在: {SAVE_DIR}")
