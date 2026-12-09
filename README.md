# Qwen2.5-1.5B × ESCI：搜索 sugg 场景的两阶段训练复现（SFT + DPO）

LoRA 微调 Qwen2.5-1.5B，在 Amazon ESCI 电商搜索数据上做 **SFT → DPO** 两阶段对齐，目标是「用户 query → 相关商品标题」的搜索联想（sug）生成，附 vLLM 部署压测、hit@5 评测与 Gradio 演示。

> 个人复现项目：复现开源两阶段对齐流程，并在搜索 sug 场景下验证效果。

## 状态

| 阶段                             | 状态  | 关键结果                                     |
| ------------------------------ | --- | ---------------------------------------- |
| 数据管线（ESCI → SFT / DPO）         | 已完成 | SFT 3 万条、DPO 1 万对（us locale，E/S/I 标签）    |
| SFT（LoRA）                      | 已完成 | loss 4.68 → 2.94，2 epoch，单卡 4090 约 50 分钟 |
| DPO                            | 进行中 | —                                        |
| vLLM 部署与压测                     | 计划中 | —                                        |
| hit@5 评测（base / SFT / SFT+DPO） | 计划中 | —                                        |
| Gradio 演示                      | 计划中 | —                                        |

## 设计决策（为什么这么做）

- **为什么用 ESCI**：电商搜索相关性的标准开源基准，标签分 Exact / Substitute / Irrelevant / Complement 四档，天然给出「相关 vs 不相关」的弱监督，不需要额外标注。
- **偏好对怎么来**：同一 query 下，`Exact` 标题作 chosen、`Irrelevant` 标题作 rejected——零标注成本构造 DPO 偏好对，这是整个项目最省事也最关键的一步。
- **为什么只留 us locale**：数据含 en/jp/es 三种语言，混合训练会让输出语言不确定；只留英文保证 query 与候选标题同语言。
- **为什么 LoRA 而不是全参**：1.5B 全参微调在单卡上既慢又容易过拟合小数据集；LoRA 把可训练参数压到 1% 量级，20GB 显存内可跑。
- **两阶段 prompt 必须一致**：DPO 的参考模型就是 SFT 产出的 checkpoint，若两阶段模板不同，参考模型面对的分布漂移会让 KL 约束失真、训练曲线莫名变差。

## 数据

原始数据不入库（1.8GB parquet），由脚本一键重建：

```bash
# 1. 下载 ESCI（HF 镜像）
export HF_ENDPOINT=https://hf-mirror.com
hf download --repo-type dataset tasksource/esci --local-dir data/esci-hf

# 2. 构造 SFT / DPO 样本
python scripts/build_sft_data.py    # → data/esci_sft.json
python scripts/build_dpo_data.py    # → data/esci_dpo.json
```

数据格式见 `docs/esci_sft_sample.json`（10 条）与 `docs/esci_dpo_sample.json`，无需下载全量即可预览。

## 快速开始

```bash
pip install -r requirements.txt
bash scripts/setup_llamafactory.sh          # 拉起训练环境并注册数据集
llamafactory-cli train configs/esci_sft.yaml
llamafactory-cli export configs/export_sft.yaml
llamafactory-cli train configs/esci_dpo.yaml
```

## 项目结构

```
scripts/     数据构造与探查脚本
configs/     SFT / DPO / 合并导出的训练配置
eval/        hit@5 评测与 vLLM 压测
demo/        Gradio 搜索联想演示
docs/        样例数据与图表
```

## Roadmap

- [x] 数据管线与数据探查
- [x] SFT 训练与效果验证
- [ ] DPO 训练
- [ ] vLLM 部署与压测
- [ ] 三版模型 hit@5 对比
- [ ] Gradio 演示

## License

MIT
