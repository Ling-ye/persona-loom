# 本机验证记录

验证日期：2026-11-14。Ubuntu 24.04 / WSL2，Python 3.12，RTX 5070 Ti 16GB。

## 已执行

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

## 尚未执行的验收

- 真实 OpenAI API：用户选择稍后在本地网页配置密钥；目前未发送真实教师请求。
- 真实 Hugging Face 上传：需要用户在发布页确认目标、版本、可见性及文件清单。
- 完整 200/40 角色训练与人物质量验收：工程烟测不能替代。
- QLoRA 的配置和回退路径已实现；本次空闲显存足够，真实训练使用 LoRA。
- 新电脑从零安装全部 CUDA 训练依赖未重建；使用现有固定 GPU 环境进行真实验证。

因此当前交付是已通过本机工程验证的整合实现，尚不能宣称全部在线产品验收完成。
