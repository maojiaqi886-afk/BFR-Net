# BFR-Net 代码使用说明

本目录是按论文方法描述整理的公开代码候选版本。主说明见 [README.md](README.md)。
目前尚未将它认定为历史实验的原始代码，也没有宣称重新训练得到论文中的指标。

## 已整理的内容

- `train.py`：自建数据集和YST共用的训练入口。
- `bfrnet/trainer.py`：训练模型、检测与辅助损失、每轮权重回调。
- `bfrnet/schedule.py`：论文中的FAR权重调度。
- `configs/train.yaml`：统一训练设置。
- `configs/yolo12n_*.yaml`：基线、BFSA、FAR、完整BFR-Net四种模型。
- `configs/datasets/*.example.yaml`：数据配置模板，需要核对真实类别编号和路径。
- `evaluate.py`：标准AP与逐类别AP，保存未舍入的结果。
- `evaluate_scales.py`：置信度0.25、COCOeval最大检测数100的尺度AP。
- `summarize_seeds.py`：均值、样本标准差和精确配对置换检验。
- `benchmark.py`：FP32、batch 6、20轮预热、50轮测量的服务器测速入口。
- `export_onnx.py`：640输入、batch 1、FP32、opset 12导出。
- `smoke_test.py`：模型前向、反向、损失组合和推理跳过FAR检查。
- `LICENSE`、`NOTICE.md`、`.gitignore`：许可证、来源说明、上传排除规则。

## 服务器安装和运行

推荐另建环境，不覆盖原始实验环境。Python使用3.11，论文报告版本为3.11.14。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.2.2 torchvision==0.17.2 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
python -m unittest discover -s tests -v
python smoke_test.py
```

先把模板复制为 `selfbuilt.local.yaml` 和 `yst.local.yaml`，填写真实路径，核对类别编号。
不能仅按论文表格的类别排列推断标注文件中的编号。训练命令：

```bash
python train.py --data configs/datasets/selfbuilt.local.yaml --weights weights/yolo12n.pt --name selfbuilt_bfr --seed 0
python train.py --data configs/datasets/yst.local.yaml --weights weights/yolo12n.pt --name yst_bfr --seed 0
```

其他主消融配置用 `--variant baseline`、`--variant bfsa` 或 `--variant far`。
随机种子重复实验分别使用0、1、2，数据划分始终不变。

## 仍缺的真实材料

1. 两个数据集实际使用的YAML、固定划分清单及类别编号顺序。
2. 两个最终实验的 `args.yaml`、`results.csv`、控制台日志和 `best.pt`（权重可先仅用于核验）。
3. 服务器完整框架源码/版本，以及真实环境导出 `pip freeze`。
4. 实际使用的预训练权重文件及来源，原始评估和测速脚本。

这些内容不能靠补写代码恢复。整理版在方法实现上作了修正，包括每轮FAR权重更新、
推理跳过FAR，以及只向检测总损失加入一次FAR损失。旧结果是否与修正后实现一致，
需要训练记录与新的运行验证。

可在**原始服务器训练环境**运行下面的收集命令，替换实际路径：

```bash
python collect_server_info.py --runs /path/to/selfbuilt_run /path/to/yst_run --data /path/to/selfbuilt.yaml /path/to/yst.yaml --weights /path/to/yolo12n.pt
```

生成的 `private_server_audit/` 仅用于私下核验，包含服务器路径，不直接上传GitHub。

原脚本指定 `optimizer=auto`，自动优化器可能覆盖 `lr0=0.01` 的实际取值。
目前保留了原脚本设置，没有擅自改成SGD或AdamW；请用训练日志确认后再定稿。
标准AP的置信度/NMS设置也尚未由原始测试脚本确认，不能与尺度AP的0.25阈值混用。

## 上传GitHub

上传整个本目录，不上传上一层工作目录。图片数据、权重、训练输出、私有数据路径
和虚拟环境已由 `.gitignore` 排除。当前尚未连接远程仓库或向GitHub发送内容。
发布前核对 [待办清单](docs/RELEASE_CHECKLIST.md)，加入真实仓库链接和论文引用信息。
继承的Ultralytics源代码保留AGPL-3.0许可证及来源信息。
