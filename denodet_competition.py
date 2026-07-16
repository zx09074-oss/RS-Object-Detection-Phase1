_base_ = './DenoDetV2_1x_SARDet_100k.py'

num_classes = 25
metainfo = {
    'classes': (
        'HM', 'LQS', 'QHS', 'MS', 'A1_SU-35', 'A2_C-130', 'A3_C-17', 'A4_C-5', 
        'A5_F-16', 'A6_TU-160', 'A7_E-3', 'A8_B-52', 'A9_P-3C', 'A10_B-1B', 
        'A11_E-8', 'A12_TU-22', 'A13_F-15', 'A14_KC-135', 'A15_F-22', 'A16_FA-18', 
        'A17_TU-95', 'A18_KC-10', 'A19_SU-34', 'A20_SU-24', 'FSC'
    ),
    'palette': [(220, 20, 60)] * 25
}

model = dict(
    bbox_head=dict(num_classes=num_classes)
)

data_root = '/root/autodl-tmp/data/'

# 1. 训练集数据加载器
train_dataloader = dict(
    batch_size=4,
    num_workers=4,
    dataset=dict(
        type='CocoDataset',
        data_root=data_root,
        metainfo=metainfo,
        ann_file='annotations/train.json',
        data_prefix=dict(img='images/train/'),
        filter_cfg=dict(filter_empty_gt=True)
    )
)

# 2. 验证集数据加载器
val_dataloader = dict(
    dataset=dict(
        type='CocoDataset',
        data_root=data_root,
        metainfo=metainfo,
        ann_file='annotations/val.json',
        data_prefix=dict(img='images/val/')
    )
)

# 3. 核心：必须在 val_dataloader 定义之后才能赋值给 test_dataloader
test_dataloader = val_dataloader

# 4. 评测指标（开启 classwise 打印 25 类单科成绩）
val_evaluator = dict(
    type='CocoMetric',
    ann_file=data_root + 'annotations/val.json',
    metric='bbox',
    classwise=True
)
test_evaluator = val_evaluator

load_from = 'checkpoints/best_coco_bbox_mAP_epoch_12.pth'
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=12, val_interval=1)
