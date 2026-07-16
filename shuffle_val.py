import os
import shutil
import random

data_path = '/root/autodl-tmp/data'
os.chdir(data_path)

# 1. 先把现有的 val 里的所有文件挪回 train (恢复完整数据集)
for f in os.listdir('images/val'):
    shutil.move(os.path.join('images/val', f), os.path.join('images/train', f))
for f in os.listdir('labels/val'):
    shutil.move(os.path.join('labels/val', f), os.path.join('labels/train', f))

# 2. 重新获取所有训练集图片并随机打乱
train_imgs = sorted([f for f in os.listdir('images/train') if f.lower().endswith(('.jpg', '.png', '.jpeg'))])
random.seed(42) # 固定随机种子，保证高质量可复现性
random.shuffle(train_imgs)

# 3. 随机抽取 10% (440张) 移动到 val 文件夹
val_count = 440
moved_count = 0
for f in train_imgs[:val_count]:
    shutil.move(os.path.join('images/train', f), os.path.join('images/val', f))
    label_name = os.path.splitext(f)[0] + '.txt'
    train_label_path = os.path.join('labels/train', label_name)
    if os.path.exists(train_label_path):
        shutil.move(train_label_path, os.path.join('labels/val', label_name))
        moved_count += 1

print(f"🎉 随机划分完成！成功将 {moved_count} 张图片及其对应标注随机移动到 val 文件夹！")
