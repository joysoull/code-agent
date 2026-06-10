# S07 Skill Loading 设计说明

日期：2026-06-11

## Post-hoc 说明

这份文档用于补齐 `my-agent` S07 实现的 superpowers 设计流程记录。S07 代码已经在工作区中实现并通过测试；本文档不把它伪装成事前审批产物，而是把已采用的设计、取舍和验收标准写清楚，便于后续 review、回滚或继续演进。

## 目标

在 `my-agent` 中实现 `learn-claude-code/s07_skill_loading` 的两级技能加载机制：

- 启动时扫描 `skills/*/SKILL.md`，只把技能名称和一句话描述注入 system prompt。
- 运行时通过 `load_skill` 工具按名称加载完整 `SKILL.md` 内容。
- 保持 `AgentLoop` 和 `ToolRegistry` 的工具分发模型不变。
- 避免通过工具输入直接读取任意路径，降低路径遍历风险。

## 非目标

- 不实现 Claude Code 生产版的多来源 skills、MCP skills、plugin skills 或 conditional skills。
- 不实现完整 YAML 解析器和全部 frontmatter 字段。
- 不让子代理自动继承 `load_skill`；S07 的重点是父代理按需加载知识，子代理继续保持 S06 的精简上下文。
- 不改动 provider 接口和核心 agent loop。

## 方案取舍

### 方案 A：把技能目录扫描放进 CLI

优点是实现最快；缺点是扫描、解析和工具加载逻辑会集中在 `cli.py`，后续 S08/S09 继续扩展时边界会变差。

### 方案 B：新增 `core.skills` 和 `tools.skills`

这是采用方案。`core.skills` 负责扫描和构建注册表，`tools.skills` 只负责工具输入校验和按名称加载。它符合现有项目模式：核心状态放在 `core/`，具体工具放在 `tools/`，CLI 只做组装。

### 方案 C：引入 PyYAML 完整解析 frontmatter

优点是 YAML 兼容性更好；缺点是当前 `pyproject.toml` 没有 PyYAML，S07 只需要 `name` 和 `description` 两个简单字段，引入依赖超过教程所需范围。

推荐并采用方案 B，同时使用轻量 frontmatter 解析器，只支持本章需要的简单 `key: value` 形式。

## 架构

新增 `Skill` 数据类表示一个已发现的技能，包含 `name`、`description` 和完整 `content`。新增 `SkillRegistry` 作为唯一查找入口：启动时从 `skills/` 目录扫描 manifest，运行时只能按已注册名称加载内容。

新增 `LoadSkillTool` 作为普通 registry tool，`name = "load_skill"`，输入 schema 只接受 `name` 字符串。工具不接收文件路径，也不拼接用户传入路径；它只调用 `SkillRegistry.get(name)`。

CLI 在 `build_loop()` 中创建一个 `SkillRegistry.from_directory(root / "skills")`，把 `registry.catalog()` 放进父代理 system prompt，并把 `LoadSkillTool(skill_registry)` 注册到父代理工具列表。子代理工具列表保持 S06 的 5 个基础工具，不加入 `load_skill`。

## 数据流

启动时：

1. `build_loop()` 获取当前工作目录 `root`。
2. `SkillRegistry.from_directory(root / "skills")` 扫描一层子目录。
3. 每个包含 `SKILL.md` 的子目录被解析为一个 `Skill`。
4. `registry.catalog()` 生成 `- **name**: description` 格式目录。
5. 父代理 system prompt 包含目录和 `Use load_skill...` 指令。

运行时：

1. 模型从 system prompt 看到可用技能目录。
2. 需要完整说明时，模型调用 `load_skill`，输入为技能名称。
3. `ToolRegistry` 按名称分发到 `LoadSkillTool`。
4. 工具返回完整 `SKILL.md` 内容作为 tool result。
5. 后续模型轮次可以基于该 tool result 遵守技能说明。

## 错误处理

- `skills/` 目录不存在时，注册表为空，目录显示 `(no skills found)`。
- `SKILL.md` 没有 frontmatter 时，技能名回退到目录名，描述回退到正文第一行标题或第一行文本。
- frontmatter 没有 `name` 时，技能名回退到目录名。
- frontmatter 没有 `description` 时，描述回退到正文第一行。
- `load_skill` 缺少名称或名称为空时返回错误 `ToolResult`。
- `load_skill` 请求未知技能名时返回错误 `ToolResult`，不尝试读取文件路径。
- 重复技能名在构建注册表时抛出 `ValueError`，避免目录中出现不可预测覆盖。

## 测试策略

新增 `tests/test_skills.py` 覆盖：

- 从 `SKILL.md` frontmatter 读取 `name` 和 `description`。
- 无 frontmatter 时回退到目录名和正文标题。
- `LoadSkillTool` 返回完整 manifest 内容。
- 未知技能返回错误结果。

新增 `tests/test_cli_s07.py` 覆盖：

- `build_loop()` 注册 `load_skill`，默认工具数变为 8。
- 父代理 system prompt 包含 `Skills available:` 和技能目录。
- 测试通过 monkeypatch 替换 `AnthropicProvider`，避免真实网络调用。

保留全量测试作为回归验证，确保 S01-S06 行为未被 S07 破坏。

## 验收标准

S07 完成时：

- `my-agent` 默认父代理工具列表包含 `load_skill`，总数为 8。
- 启动目录中存在 `skills/code-review/SKILL.md` 时，system prompt 能列出 `code-review`。
- 调用 `load_skill` 只能通过注册表名称加载完整内容。
- 子代理不包含 `load_skill`。
- 全量 pytest 通过。
- README 记录 S07 能力和手动试用 prompt。
