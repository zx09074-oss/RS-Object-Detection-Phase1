from mmdet.apis import init_detector, inference_detector
from mmdet.utils import register_all_modules
from mmdet.visualization import DetLocalVisualizer
import mmcv
import os

# 1. 注册所有模块，这一步是为了让代码能认出论文里独有的 FFTResNet 骨干网络
register_all_modules()

config_file = 'configs/DenoDetV2/DenoDetV2_1x_SARDet_100k.py'
checkpoint_file = 'checkpoints/best_coco_bbox_mAP_epoch_12.pth'
img_path = '2.png'

# 2. 初始化模型
print('正在加载模型，请稍候...')
model = init_detector(config_file, checkpoint_file, device='cuda:0')

# 3. 推理图片
print('模型正在识图中...')
result = inference_detector(model, img_path)

# 4. 可视化检测结果并保存
if not os.path.exists('results'):
    os.makedirs('results')

visualizer = DetLocalVisualizer.get_instance('denodet_v2_vis')
visualizer.dataset_meta = model.dataset_meta

img = mmcv.imread(img_path)
img = mmcv.imconvert(img, 'bgr', 'rgb')

visualizer.add_datasample(
    'result',
    img,
    data_sample=result,
    draw_gt=False,
    wait_time=0,
    out_file='results/1_result.png'
)
print('---' * 10)
print('🎉 赵翔，检测成功了！ 🎉')
print('结果图片保存在: results/1_result.png')
print('---' * 10)
