# MedVision

单机 CPU 上的医学影像模型训练平台。数据集进来，走完门禁、切分、训练、评估，到模型发布和在线推理，全流程在一个 FastAPI 应用里完成。

FastAPI + SQLite + PyTorch，前端就是三个静态文件，没有构建步骤，不要求 GPU。

![概览](docs/screenshots/overview.png)

## 为什么有这些限制

做这套东西之前，我先用一个"什么都能训"的通用训练器跑了一批医学数据集，出来的数字好看，但没法用。复盘下来问题不在模型，在四个没人管的地方：

1. **同一患者跨折**。那份儿科肺炎数据里，308 个患者贡献了 5,000 多张图。按图片随机切分，测试集里必然混着训练集见过的患者，指标虚高十几个点。
2. **重复图**。同一份公开数据里有 7,000 多张精确重复和离线增广副本，一部分落在训练测试边界上，等于泄题。
3. **指标口径**。HAM10000 里 67% 的样本是痣，全判"痣"准确率就有 67%，报表不难看，但 melanoma 一个都抓不到。
4. **没有发布下限**。任何跑完的模型都能标成"可用"。

所以这个平台真正做的不是"训练"，而是把人挡在门禁外、把数据洗干净、把口径钉死、把上线卡住。

## 功能

- 数据集注册：目录扫描 / zip / manifest.csv（`filepath,label,patient_id`），注册时做解码预检和内容哈希去重
- 患者级切分：70/15/15 按患者整组分配，切完自证（三折无交集、并集完备、患者零重叠）；**没有患者标识直接阻断**（错误码 E4110），宁可停也不给出一份不可信的切分
- 训练：resnet18 / resnet34 / mobilenet_v3_large，两阶段（冻结训头 → 小学习率全量微调），早停保最优权重
- 评估：accuracy / macro-F1 / AUC / 每类召回，强制同时报告多数类基线；类别失衡时主指标自动切换为 macro-F1
- 发布门：分类任务 accuracy ≥ 0.85 且 macro-F1 ≥ 0.80，阳性类召回单独设下限；达不到只能留在 candidate，不许进 production
- 模型卡（数据画像、切分门、训练配置、测试指标、基线对比）、权重包下载、在线推理、审计日志
- 登录：pbkdf2 口令哈希 + HMAC 签名 Cookie，API 默认拒绝，同 IP 连续失败锁定

## 统一数据中间层

四个外部数据集（儿科胸片、NIH 胸片、HAM10000 皮肤镜、ODIR-5K 眼底）的目录结构、位深、切分方式完全不同，各写一套加载逻辑既乱又容易出错。中间层把任意来源统一成一种契约：

```
data/unified/<名称>/
  images/        # 平铺，文件名为内容 md5 前 10 位 + 原名
  manifest.csv   # filepath, label, patient_id, width, height, md5, modality, source_split
  split.csv      # 官方切分或患者级随机切分
  profile.json   # 画像、清洗记录、泄漏检查、gate 结论
```

两条路线：`route=full` 走九道工序（16bit 降档、裁黑边、对比度规范化、精确去重、dHash 近重复、增广副本识别、跨类冲突检查），`route=ready` 直接使用官方切分、不动像素。落盘前 gate 不过就拒绝产出。

```bash
python scripts/build_unified.py --name pneumonia_cxr --kind directory \
    --path ~/datasets/chest_xray --modality xray --route full
```

## 实测结果

统一清洗 + 患者级切分之后，resnet18 / 224px / 8 epoch，单卡无 GPU：

| 数据集 | 任务 | 指标 | 基线 | 发布门 |
|---|---|---|---|---|
| 儿科肺炎 4,644 张 | 二分类 | acc 95.4%，AUC 0.997 | 72.5%（多数类） | 通过，production |
| HAM10000 9,931 张 | 7 分类 | acc 71.7%，macro-F1 0.528，AUC 0.894 | 67.0% | 未通过，candidate |
| ODIR-5K 4,650 张 | 8 分类 | acc 46.0%，macro-F1 0.469 | 44.7% | 未通过，candidate |
| NIH 胸片 3,274 张 | 二分类 | acc 67.3%，AUC 0.717 | 53.7% | 未通过，candidate |

三个外部集没到发布门，如实留在 candidate。HAM 的瓶颈是类别极不均衡（最稀少的类测试集只有 14 张）加 8 epoch 的预算；NIH 的标签是从放射报告里 NLP 挖出来的，本身带噪声，AUC 天花板就在 0.72 附近。数字是独立的审计脚本从磁盘原图重新算过的，不是训练代码自报（见 `scripts/audit_verify.py`）。

## 跑起来

```bash
pip install -r requirements.txt

cd backend
uvicorn main:app --host 127.0.0.1 --port 8200
# 打开 http://127.0.0.1:8200/
```

默认不开登录（本地开发）。要开就在环境变量里配：

```bash
export MV_AUTH_USER=admin
export MV_AUTH_PASSWORD=改成你的口令
export MV_SECRET=随便一串长随机数
```

回归测试：

```bash
python tests/test_unified.py
python tests/test_grouping_gate.py
```

导入数据集走网页，或者用脚本构建统一中间层后一键导入平台。CPU 8 核以上、内存 8G 就够跑 resnet18；20 核机器上 8 epoch 约 40–60 分钟（取决于数据量）。

## 目录

```
backend/
  imaging.py      # 注册、画像、门禁、去重（G0/G1）
  splitting.py    # 患者级切分与自证（G2）
  trainer.py      # 两阶段训练
  evaluate.py     # 指标、基线、混淆矩阵（G4）
  registry.py     # 模型卡、发布门（G5）
  unified.py      # 统一数据中间层
  auth.py         # 登录与会话
web/              # 单页前端，无构建
scripts/          # 数据构建、外部验证、独立审计
docs/SOP.md       # 九道门全链路说明，每条规矩对应代码里的错误码
```

## 已知问题

- 分割和检测只有枚举位，没有实现
- 前端缩略图按需读原图，数据集大了以后会慢，没做缩略图缓存
- 训练线程跑在后端进程里，进程死了训练一起死；日志落盘有三重试，但更稳妥的做法是拆成独立 worker
- ODIR 这种 8 分类眼底任务，resnet18 + 224px 明显不够，要往上走得换骨干加分辨率

## 数据来源

仓库不含任何数据与权重。实验用到的公开数据集：

- 儿科肺炎胸片（Kaggle，Kermany et al.）
- [HAM10000](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T)（CC BY-NC-SA 4.0）
- ODIR-5K（odir2019 grand challenge）
- NIH ChestX-ray14 子集（NIH 公开数据）

使用时请遵守各数据集自己的许可，医学数据不要上传到任何公开环境。

## License

MIT
