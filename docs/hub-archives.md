# 私有训练产物发布与恢复

Hugging Face 上按角色和底座建立私有模型仓库，按角色建立私有数据集仓库。每个训练轮次在两个仓库使用同名标签；模型的 `model-version.json` 还记录数据集提交号、父检查点、底座提交号、训练参数和已有测评结论。首次归档见[灰泽满 v29、v30 发布记录](releases/haizeman-v29-v30.md)。

数据集根目录的 `train.jsonl`、`validation.jsonl` 和 `dataset_info.json` 可以供 LLaMA-Factory 直接使用。`reviewed/` 保存工作台审核记录，保留样本 ID 和监督信息。模型包包含可加载的 PEFT 适配器和分词器。精确续训一个中途训练步还需要原训练环境、优化器和调度器状态。

## 发布一个训练版本

在项目 Python 环境中登录有写权限的 Hugging Face 账号。把下列参数替换为工作台角色 ID、模型版本 ID 和自己的仓库。输出目录存放逐文件校验回执与下载副本，宜设在已忽略的 `workspace/` 下。

```bash
python -m persona_loom.hub_archive --output workspace/releases/batch --tag v30 version \
  --role ROLE_ID --version MODEL_VERSION_ID \
  --dataset-repo OWNER/haizeman-sft --model-repo OWNER/haizeman-qwen3-14b-lora
```

命令先校验训练当时使用的数据和适配器，再提交数据集，随后把它的提交号写入模型包。按提交号下载并验证 SHA-256 后才创建标签。发布使用父提交约束；遇到已经存在的标签，会检查远端文件与本地是否一致。GitHub 版本索引记录回执中的提交号和校验值。

汇总本批回执时，可从中提取允许公开的版本字段，生成 GitHub 索引。

```bash
python scripts/index-hub-releases.py --output docs/releases/batch.json \
  workspace/releases/batch/v29.json workspace/releases/batch/v30.json workspace/releases/batch/BACKUP_TAG.json
```

## 在训练机复核下载的模型

在已安装 PyTorch、bitsandbytes、PEFT 和 Transformers 的训练环境中，可用同一组问题比较基模与两个回下载的适配器。请使用版本索引指定的本地底座。结果保存在本机。

```bash
PYTHONPATH=src HF_HUB_OFFLINE=1 python scripts/check-hub-adapters.py \
  --release-dir workspace/releases/batch --base /path/to/Qwen3-14B --tags v29 v30 \
  --prompt '第一次进直播间，怎么称呼你？' --output workspace/releases/batch/reload.json
```

## 备份与恢复工作台数据集历史

首批备份采用迁移前已验证的 `tar.xz`，内容为 `runs.sqlite` 和工作台管理的完整数据集快照。工具补齐索引中指向外部目录的已审核文件，保存原路径映射，然后使用 GnuPG AES-256 加密。请将本机恢复密钥另行存入自己的密码管理器或离线介质。

```bash
python -m persona_loom.hub_backup create --source BEFORE_COMPACTION.tar.xz \
  --original-home workspace/app --key workspace/backups/keys/history.key \
  --output workspace/backups/history.tar.gpg

python -m persona_loom.hub_archive --output workspace/releases/batch --tag BACKUP_TAG backup \
  --repo OWNER/personaloom-workbench-backups --encrypted workspace/backups/history.tar.gpg

python -m persona_loom.hub_backup restore --source DOWNLOADED/workbench.tar.gpg \
  --key workspace/backups/keys/history.key --output workspace/restored-history
```

恢复目标须为新目录。恢复会校验索引完整性和每个数据集文件的 SHA-256，再重定位数据集和冻结测评集引用。备份保留当时的任务与模型索引；独立运行旧任务还需要其运行目录、模型权重、原始影音等外部依赖。恢复出的完整数据集快照可以用 `persona-loom roles compact-datasets --home workspace/restored-history` 重新压缩。
