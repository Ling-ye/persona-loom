# 灰泽满 v29、v30 私有归档

2026 年 12 月 7 日，两个训练轮次的 LoRA、各自的训练与验证数据，以及工作台数据集历史备份发布到 Hugging Face 私有仓库。读取下列快照需要对应仓库的访问权限。完整提交号、权重和分区文件的 SHA-256 见[机器可读版本索引](haizeman-v29-v30.json)。

| 训练轮次 | LoRA 快照 | 数据集快照 | 训练 / 验证 |
| --- | --- | --- | --- |
| v29 | [d3853e15](https://huggingface.co/LingyeLingye/haizeman-qwen3-14b-lora/tree/d3853e15351edfd13e20127eb2d6f0fcc09146f2) | [7496c0e1](https://huggingface.co/datasets/LingyeLingye/haizeman-sft/tree/7496c0e1c75f0d23b3721faa9d151b6d343b0ea8) | 359 / 58 |
| v30 | [7fd4448b](https://huggingface.co/LingyeLingye/haizeman-qwen3-14b-lora/tree/7fd4448b4ca9be047cc14b8283f45444368fb316) | [2eb4e7c0](https://huggingface.co/datasets/LingyeLingye/haizeman-sft/tree/2eb4e7c0c8766c8c33dbb0c6239ed747c0983265) | 383 / 58 |

v29 从工作台的 v28 检查点继续训练，v30 从 v29 继续训练。两份适配器均可直接加载到相同底座。每个数据集快照包含 LLaMA-Factory 实际读取的文件、注册配置和工作台的审核版 JSONL。[固定的 Qwen3-14B 底座](https://huggingface.co/Qwen/Qwen3-14B/tree/40c069824f4251a91eefaf281ebe4c544efd3e18)

## 下载与恢复验证

- 按提交号重新下载两个模型与数据集，逐文件核验 SHA-256。确认模型内记录的数据集提交号与对应标签一致。
- 校验本地底座的 16 个登记文件后，使用回下载的适配器进行了离线推理。基模、v29、v30 分别回答相同的两道问题。两个适配器均能报出角色名与虚拟主播身份，并对绿冻弹幕给出预期回复。原有的两项独立 heldout 测评记录均为未通过，本次加载复核保留该记录。
- 从私有备份仓库回下载密文，使用单独保管的恢复密钥解密到新目录。验证了 40 个数据集版本的 353 个文件引用，包括 37 个工作台快照及 3 个引用外部文件的数据集。恢复后用工作台重新打开了 v29 和 v30 所绑定的数据。[加密工作台备份](https://huggingface.co/datasets/LingyeLingye/personaloom-workbench-backups/tree/aa6f3d4bb21a6766ea4aab186f43774d58a7c1a0)

重复发布、模型加载和备份恢复的命令见[归档操作说明](../hub-archives.md)。
