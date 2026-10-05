# 渠道适配器 API v1

渠道（channel）是用户选择的平台类别；适配器（adapter）是接入实现；
来源（source）是具体账号、网页集合或导入文件。
目录中 implemented 仅表示有代码，live_verified 要由实际采集事件证明。

## 最小契约

适配器构造函数接收 Http 和 Source，并声明 api_version = 1：

- @classmethod describe() -> dict：包含 id、channel、api_version、version、status、
  inputs、capabilities、auth、environment、limitations、config_schema。
- check(source) -> dict：离线配置/依赖检查，返回 configured 或 missing_config；
  不能将配置正确标成已经联网验证。
- discover(source, cursor) -> DiscoveryPage：items 为 Reference；
  cursor 为可 JSON 序列化的下一页状态，None 表示本轮枚举结束。
- fetch(reference) -> RawDocument：保留原始字节、MIME、获取时间和响应元数据。
- normalize(raw) -> list[Document]：规范文档和带定位信息的片段；不直接写数据库。

Reference.metadata 可以存原生ID、标题或分页信息。Document.identity 应与抓取方式无关：
同一 X 帖文无论哪个适配器取得，使用 canonical() 得到的相同身份；
YouTube 使用 youtube:<video_id>。不同角色的存储隔离由核心引擎执行。

网页限速、重试和错误类型由 Http/AdapterError 统一管理。AdapterError 包含 code、
message、retryable；渠道失败不能中止其他来源。不得静默切换平台、读取浏览器凭据、
以摘要代替原文或将认证失败伪装成空数据。

## 外部插件注册

插件包的 pyproject.toml 添加：

```toml
[project.entry-points."persona_data.adapters"]
example = "your_package.adapter:ExampleAdapter"
```

注册表拒绝重名和不同 API 大版本。核心源码、数据库和生成器不需要为插件修改。
插件安装由用户负责；列举已安装插件不自动联网安装。
新增接入必须测试：分页/结束、重复结果、错误映射、正文与元数据解析、
明确的作者归属，以及跨渠道链接不能扩大已选范围。

## 资料用途

facts 和 style 是来源允许用途，不是所有段落的自动标签。
只有本人发言且有明确归属的证据才能进入风格画像；staff/third_party/unknown 不能直接变成
first_person。mixed 由提取和审核阶段逐条核对；自动字幕保留低置信度标记。
游戏台词、歌词、粉丝评论和未知说话人的片段不能混入本人风格。

JSONL 导入每行是 Document 字段，不是 messages 训练样本。未提供 URL 时以本地文件及行号
定位；用户提供网络 URL 时按该来源身份去重。原始材料来源是否可信仍需由角色配置明确。

## 非采集接口

教师后端实现 generate(prompt, PydanticSchema, search=False)，返回通过结构验证的对象。
网络发现调用可启用 search，证据提取、对话生成和审核必须关闭。
输出只能经核心引擎验证后入样本库，教师不能直接修改数据库。

导出使用独立 JSONL messages 格式。LLaMA-Factory 的 dataset_info 是兼容导出产物，
不能把训练框架 import 变成采集器的必需依赖。

## 上下文与数据集契约

`Segment` 可记录 `speaker`、`attribution`、`context`、`preceding_question`、
字幕时间 `start/duration` 和原文定位 `locator`。`preceding_question` 必须是文档已有的连续原文；
正文应同时保留问题与回答。短回复不会仅因少于固定字数而丢弃，但仍需明确人物归属和上下文。
多人访谈不要把采访者或其他受访者标成本人；未知说话人的自动字幕不能进入风格画像。

`published_at` 是资料发布时间。提取证据的 `event_time` 只记录原文明示的事件时间，
不能用发布时间推断事件发生时间。来源、原文片段及前后文一起保存，后续修改解释产生新证据 ID。

多个 JSONL 行来自同一次访谈时设置相同 `group_key`；独立帖子/访谈则保留不同身份和来源组。
新版本继承原文档的集合，新增近重复连接了不同集合时自动隔离相关组。
不要为提高样本数量把同一访谈拆成独立来源。

默认导出契约是 `dataset_io.DatasetRecord`（schema 2）。JSONL 只输出 `messages`，
其余信息保存在 `provenance.json`：origin、事实/风格证据 ID、可选资源、机器审核、
输入/输出语言及可选 token_count。`manifest.json` 提供哈希和数量，
`validation.json` 是自动数据检查结果，`coverage.json` 说明证据覆盖和缺口。
第三方适配器仍使用 API v1，无需依赖训练框架或为每个人物编写生成器。
