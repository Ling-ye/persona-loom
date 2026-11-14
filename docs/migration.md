# 统一工作台迁移记录

迁移分支：codex/unified-persona-loom。
PersonaLoom 起点提交：eebd272dae59fbf398e81ae2ea245f9d60ac21e7。
训练工具来源：Ling-ye/LlamaFactory 的 c5a02ea28435d9bb7105f6df69900270231df526。
实际引擎固定为上游 100e9a42c6c09f8f7849b70d60f3da445fb2024b。

迁移前登记了 1632 个已提交／未提交／未跟踪文件，并保存完整源码快照和原 Git 状态：
workspace/migration-unified-v1/source-before.tar.gz 与 inventory.json（本机留存，不上传）。
157 个 persona_data 源码文件迁到 src，原 tool/src 路径用相对符号链接兼容。
未提交的角色包、生成优化、审核代码与测试一起保留。
Teacher 仅新增可插拔后端身份和 OpenAI 回执，旧 Codex CLI 路径继续可用。
两处旧 CLI 测试改为去除 ANSI 样式后检查选项，兼容 GitHub 的彩色终端输出。

lf_tools、自有测试、依赖锁、配方和状态快照从训练仓库复制到主项目。
训练仓库原始代码和共享资产不删除。迁移检查核对了 3734 个历史报告／元数据文件，
所有内容哈希一致。当前 v9 模型指针保留“用户使用偏好，不是自动验收通过”的结论。
无身份提示预览和 closeout 诊断版本保留原文件，不合并其验收状态。

README 改为安装、首次训练、发布和操作指南。迁移前 README 全文保存在
docs/history/README-before-unification.md，原实验记录不丢弃。
历史配方保留原相对路径；旧命令仍从原工作区解析。它们是历史记录，
新工作台使用运行时生成的原生 YAML，不修改历史配方来伪造新运行。

模型权重、优化器、运行数据库、缓存、密钥和本机迁移快照排除在 Git 之外。
旧仓库已跟踪的数据仍保留；本次整合不把新运行数据库或整套共享资产加入代码提交。
迁移核对脚本为 scripts/verify_migration.py；检查忽略无业务内容的临时写入探针。
