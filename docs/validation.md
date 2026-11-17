# 本机验证记录

初次整合验证日期：2026-11-14；工作台修订验证：2026-11-17。
Ubuntu 24.04 / WSL2，Python 3.12，RTX 5070 Ti 16GB。

## 工作台功能修订与合并前检查

2026-11-17 全量本地回归为 1272 passed、12 skipped，保留一个现有 MLflow / SQLAlchemy 弃用警告。
本轮覆盖配置文件优先读取、网页持久保存、结构化审核失败的有限重试、语义评测恢复，
以及按输入变更复用前序阶段、独立训练输出、拒收原因与回执失败汇总。

使用此前真实运行的隔离副本验证了 Gradio 修订操作，修改 epochs 后从训练预检开始，
前四阶段复用并自动选中新任务；仅修改预算保留评测待确认状态与原 adapter。
历史审核记录展示 4 个接纳样本、5 次候选拒收和 2 次回执失败，原任务没有改写。

网页在 WSL 的 127.0.0.1:7860 返回 HTTP 200，已核对新增控件。
此次 Windows 访问同一端口失败，Windows 与 WSL 的本机网络访问仍需单独处理。
本轮合并前检查不重新调用教师 API、训练模型或上传 Hugging Face。

## 初次整合已执行

- 全部 CPU 回归：1252 passed，12 skipped。跳过项为原有条件性／外部环境测试。
- 仅包含待提交文件的隔离副本：1238 passed，26 skipped；未随代码导出的本地数据验收项按条件跳过。
- 最后新增的整合层专项检查：23 passed（含限流重试上限和清单所引用文件的变化检测）。
- 离线契约闭环：本地资料采集、重复归组、精确证据跨度、冻结评测、
  原有逐轮生成和独立审核、试样计入总量、扩量恢复、无身份输入与划分检查。
- API 模拟：结构化缓存、拒绝、不完整结果、预算持久化、联网工具隔离。
- 工作台状态：重复领取／确认、过期确认、产物变化、PID 身份和服务重启恢复。
- HF 模拟：私有版本分支、已有仓库新版本、拒绝覆盖已有版本、父 commit 保护和回执恢复。
- 全新 .venv-app 安装成功，应用及训练环境的 pip check 通过。
- 本地 Gradio 页面在浏览器实际打开并确认密钥输入与会话存储入口。
- 历史 v9 LoRA 真实重载、按相同题目推理并对比，原使用指针和报告未改变。
- 仅含 LoRA 的 13 文件发布包已通过 Factory 真实重载；未上传远端。
- 迁移清单中的 3734 个历史元数据文件哈希一致。

## 真实 GPU 工程烟测

底座是本机 Qwen3.5-4B。使用 2 条训练和 1 条验证工程样本，cutoff 256、1 epoch。
这些是专门的合成工程测试资料，不是角色质量证据。

原生编码与标签检查通过；非量化 LoRA 一步预检：
峰值 allocated 9,482,296,320 bytes、reserved 9,825,157,120 bytes，
预检 loss 1.3311086893。正式原生 SFT 完成 1 个 optimizer step，
按验证损失选择 checkpoint-1，之后真实重载并完成 2 场推理。
协议在训练前冻结；先前冻结时机错误的失败烟测也保留，未掩盖失败。

本机回执在 workspace/unified-factory-smoke-v2：
preflight-lora-0、training、reload、protocol-heldout、evaluation-result、
historical-baseline、historical-comparison。复现入口：

    .venv-app/bin/python scripts/verify_factory_smoke.py workspace/new-smoke
    .venv-app/bin/python scripts/verify_historical.py workspace/new-smoke
    .venv-app/bin/python scripts/verify_release.py workspace/new-smoke

这些命令会实际占用 GPU 并写独立目录，不会更换历史模型指针。
verify_release 仅生成诊断发布包并重载，不上传 HF。

## 真实 API 与角色训练小规模验证

2026-11-15 至 16：真实 OpenAI API 生成并审核 2 段训练、2 段验证数据，
Qwen3.5-4B LoRA 训练与重载通过。本轮 16 场、历史模型同题 8 场的语义评分已完成；
角色效果未达自动质量门槛。本次最终 CPU 回归为 1265 passed、12 skipped。
见 [完整记录](history/2026-11-15-real-smoke.md)。

## 尚未执行的验收

- 真实联网发现与多轮数据扩量仍待完成，不能用离线契约测试代替。
- 真实 Hugging Face 上传：需要用户在发布页确认目标、版本、可见性及文件清单。
- 完整 200/40 角色训练与人物质量验收：工程烟测不能替代。
- QLoRA 的配置和回退路径已实现；本次空闲显存足够，真实训练使用 LoRA。
- 新电脑从零安装全部 CUDA 训练依赖未重建；使用现有固定 GPU 环境进行真实验证。

因此当前交付是已通过本机工程验证的整合实现，尚不能宣称全部在线产品验收完成。
