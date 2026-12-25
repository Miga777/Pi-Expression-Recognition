# 树莓派人脸表情识别系统

用 USB 摄像头采集视频，在树莓派本地完成单人脸检测和七类表情分类。主屏显示检测框、表情标签和分数条，另可通过 I²C 把结果同步到 0.96 英寸 OLED。没有树莓派时，也可以用带摄像头的电脑运行桌面版。

**Python · OpenCV DNN · NumPy · ONNX · SSD1306**

~~~mermaid
flowchart TD
    A["USB 摄像头"] --> B["YuNet 人脸检测"]
    B --> C{"有可用的人脸区域？"}
    C -->|有| D["扩边裁剪与 CLAHE 亮度增强"]
    D --> E["MobileFaceNet 七分类"]
    E --> F["最近五帧投票"]
    C -->|无| G["清空历史，显示 No Face"]
    F --> H["OpenCV 预览窗口"]
    G --> H
    F --> I["可选 OLED"]
    G --> I
~~~

## 让显示结果更稳定

- **光照变化**　检测框四周各扩展 20%，裁剪到图像边界。仅在 LAB 的亮度通道做 CLAHE，再将图像缩放到 112 × 112、转为 RGB 并归一化到 −1 至 1。
- **标签跳动**　最近五帧内，同一类别至少出现三次就采用该类别，只平均属于该类别的分数。没有多数时显示当前预测。例如连续帧为「开心、开心、中性、开心、中性」，第五帧仍显示开心。人脸消失后清空历史。
- **外设刷新**　预览窗口逐帧更新，OLED 两次刷新至少间隔 0.3 秒。未连接屏幕或初始化失败时，主窗口仍可使用。

项目集成两个预训练模型。YuNet 的检测分数阈值为 0.85，NMS 阈值为 0.3。分类输出按模型索引依次对应愤怒、厌恶、恐惧、开心、中性、悲伤、惊讶。画面上的百分比是模型分类分数，无法据此判断一个人的真实心理状态。

## 快速开始

使用 Python 3.10 或更高版本，建议在虚拟环境中执行。桌面预览需要图形环境，请勿同时安装 headless 版 OpenCV。

~~~sh
python -m pip install -r requirements.txt
python fetch_models.py
python main.py --self-test
python main.py
~~~

首次下载需要联网。脚本从 OpenCV 官方模型仓库下载两个文件到 models 目录并校验 SHA-256。自检用合成图像运行两张网络，无需打开摄像头。正常启动后，在预览窗口按 **Q** 退出。视频帧仅在本机内存中处理，程序不保存或上传画面。

已有权重时，可跳过下载，将两个 ONNX 文件放在同一目录，再指定路径。例如在树莓派上执行以下命令。

~~~sh
python fetch_models.py --models /home/pi/models --check
python main.py --models /home/pi/models --camera 0 --size 320x240
~~~

## 在树莓派上接入 OLED

启用 I²C，确认当前用户有访问权限。示例采用总线 1、地址 0x3C、128 × 64 像素的 SSD1306。完成模型下载后运行以下命令。

~~~sh
python -m pip install luma.oled
python main.py --oled --size 320x240
~~~

摄像头默认编号为 0，可用 --camera 1 切换。程序默认请求 640 × 480，检测尺寸随实际视频帧调整。原课程报告记录了 320 × 240 配置下约 10–12 FPS 的表现，未对本仓库版本重新测速。侧脸、遮挡和强逆光会影响输出，多人画面也只处理一张脸。

## 代码与验证

| 文件 | 用途 |
| --- | --- |
| [main.py](main.py) | 相机采集、检测与分类、滑动窗口、预览和 OLED 输出 |
| [fetch_models.py](fetch_models.py) | 下载权重、校验完整性，支持离线检查 |
| [test_pipeline.py](test_pipeline.py) | 覆盖边界裁剪、小区域过滤、标签映射、五帧投票和损坏文件检查 |

执行 **python -m unittest -v** 可在无摄像头、无模型的环境下运行六项逻辑测试。硬件联调时可依次检查正脸入镜、离开画面后清空标签、重新入镜和 OLED 刷新。

## 模型来源

- [YuNet 2023mar](https://huggingface.co/opencv/face_detection_yunet) · MIT · face_detection_yunet_2023mar.onnx
- [MobileFaceNet 2022july](https://huggingface.co/opencv/facial_expression_recognition) · Apache-2.0 · facial_expression_recognition_mobilefacenet_2022july.onnx
- [OpenCV 表情类别索引](https://huggingface.co/opencv/facial_expression_recognition/blob/main/facial_fer_model.py) · 本项目采用扩边裁剪与亮度增强，未使用参考实现中的五点对齐。
