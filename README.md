# YOLOv8x-Swin Transformer 道路裂缝检测

本项目基于 YOLOv8x，结合轻量化 Swin Transformer、动态损失加权和基于聚类的加权非极大值抑制（KMNMS），用于检测车载图像中的裂缝、坑洞、修补裂缝和修补坑洞。

## 快速运行

使用 Python 3.11，在项目根目录依次执行以下命令。

```powershell
# 安装依赖
python -m pip install -r requirements.txt

# 使用 训练图训练一轮
python train.py --epochs 1 --batch 1 --imgsz 640 --output runs/aug_demo

# 使用训练生成的权重检测另一张图片
python infer.py --weights runs/aug_demo/last.pt --source examples/inference/01881.jpg --output runs/aug_demo/prediction.json
```

检测结果保存在 `runs/aug_demo/prediction.json`。替换 `--source` 后的路径即可检测其他图片。



## 项目结构

```text
├── configs/
│   └── yolov8x_swin.yaml       # 模型结构配置
├── paper_core/
│   ├── swin.py                 # 轻量化 Swin Transformer
│   ├── dynamic_weighting.py    # 动态损失加权
│   ├── obj_aux_loss.py         # 检测损失计算
│   ├── kmnms.py                # 聚类加权后处理
│   ├── kmnms_cpp.cpp           # C++ 后处理实现
│   └── kmnms_native.py         # C++ 调用接口
├── examples/                   # 示例数据
├── tools/                      # 数据增强及模块测试
├── vendor/                     # Ultralytics 基础框架
├── train.py                    # 训练入口
├── infer.py                    # 推理入口
├── app.py                      # 训练及推理流程
├── requirements.txt
├── README.md
└── LICENSE
```

## 版本与许可

基于 Ultralytics 8.0.205，代码采用 [AGPL-3.0](LICENSE)。
