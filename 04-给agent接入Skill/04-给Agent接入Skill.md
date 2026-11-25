# 第四章：给 Agent 接入技能 - Skill

在第三章，已经为 Agent 接入了工具，使得其有了调用工具的能力。但在我们的工作中，往往有一些任务是有一套固定的工作流程，我们希望agent是按照我们要求的工作流程来执行这个任务，当然，也可以在和agent描述这个需求的时候同时给它规定详细的任务步骤，但是如果每次执行任务的时候都要带上一套执行步骤的描述实在是有点繁琐，因此需要把工作技能固化到agent中，这就需要SKILL的能力。

## 引言 Introduction

**Skill 是什么？**

Agent Skill 是一组面向特定任务的工作流程。它通常以一个 `SKILL.md` 文件为入口，描述技能的用途、适用场景、执行步骤。

例如一个描述代码审查的 Skill 可以要求 Agent：先搜索项目中的源代码，再读取相关文件，检查错误处理和安全边界，最后按照优先级输出审查报告。

```text
用户目标
   ↓
识别任务类型
   ↓
加载对应 Skill
   ↓
按照 Skill 规划工具调用
   ↓
工具执行并返回结果
   ↓
生成符合 Skill 要求的结果
```

Skill 实际上就是一个大模型可以读取的文件，当agent发现用户想要实现的这个需求实际上是需要这组对应的skill流程来完成的时候，就会将其加载到上下文中一起发送给大模型，大模型就会根据这个执行步骤来完成需求。

## 一、Skill 的基本结构

### 1.1 一个最小 Skill 是什么

最小 Skill 至少需要一个 `SKILL.md` 文件。它应该说明四件事：

1. 这个 Skill 解决什么问题；
2. 什么情况下应该使用它；
3. 完成任务需要遵循哪些步骤；
4. 最终结果应该采用什么格式。

推荐的目录结构如下：

```text
skills/
└── code-review/
    └── SKILL.md
```

当 Skill 需要模板、示例或脚本时，可以继续增加目录：

```text
skills/
└── code-review/
    ├── SKILL.md
    └── templates/
        └── review-report.md
```

### 1.2 使用 SKILL.md 描述技能

`SKILL.md` 通常使用 YAML 元数据和 Markdown 正文来描述：

```markdown
---
name: code-review
description: 检查项目中的代码质量、错误处理、安全边界和可维护性。
---

# Code Review Skill

当用户要求检查、审查或评估代码时使用此 Skill。

## 工作流程

1. 搜索相关源代码文件；
2. 读取必要的文件；
3. 检查代码结构、错误处理和安全边界；
4. 只报告有依据的问题；
5. 按优先级输出审查结果。
```

元数据用于描述这个skill的用途，正文用于描述这个skill具体的任务步骤。

### 1.3 渐进式加载

当项目中有很多 Skill的时候，如果每次执行任务的时候，都在发送给大模型的上下文中带上所有的skill的内容，那消耗的token数量将会非常爆炸，有的skill可能在这次执行任务中根本用不到，但是还是占用了上下文的空间。这个时候每个skill开头的名称和描述就派上了用处：

```text
一开始：只读取每个 Skill的 名称和描述信息加载到上下文中
任务开始：由大模型判断哪一个skill是这次任务所需要的。
确认选择后：加载该 Skill 的完整 instructions
```

![Skill 的渐进式加载](assets/skill-loading.svg)

*图：先提供名称和描述，匹配任务后再读取正文；无需一次性加载全部技能。*

这种方式可以减少上下文占用，也让 Skill 的选择过程更加清晰。

## 二、设计一个工作空间 Skill

### 2.1 设计 `code-review` Skill

本章实现一个代码审查 Skill。用户输入下面的目标时，Agent 应该能够使用它：

```text
帮我检查这个项目的 Python 代码质量。
```

Skill 不负责直接读取文件，而是指导 Agent 使用第三章已有的文件工具：

```text
1. 使用 search_files 查找 Python 文件；
2. 使用 read_file 读取必要的文件；
3. 检查结构、异常处理、输入校验和安全边界；
4. 只报告能够从代码中确认的问题；
5. 按优先级输出报告。
```

### 2.2 定义 Skill 的适用场景

适用场景应该写得明确，避免模型在无关任务中加载 Skill：

```markdown
当用户要求检查、审查、评估或寻找代码问题时使用此 Skill。
```

如果用户只是询问某个 Python 语法，不需要加载完整的代码审查流程。

### 2.3 定义 Skill 的执行步骤

步骤要足够具体，但不要把工具的实现细节复制到 Skill 中。工具负责执行，Skill 负责安排顺序和判断结果：

```markdown
## 工作流程

1. 确定用户希望审查的目录或文件范围；
2. 使用 `search_files` 查找相关源代码；
3. 使用 `read_file` 读取必要文件；
4. 检查错误处理、输入校验、权限边界和可维护性；
5. 对每个问题给出依据，不要猜测不存在的行为；
6. 按优先级输出问题和改进建议。
```

### 2.4 定义 Skill 的输出格式

统一的输出格式能够让用户更容易阅读。

```markdown
## 输出格式

每个问题包含：

- 优先级：P0、P1、P2 或 P3；
- 文件路径和可核实的行号；
- 问题描述；
- 可能影响；
- 修改建议。
```

## 三、让 Harness 发现和加载 Skill

### 3.1 扫描工作区中的 Skill 目录

Harness 可以约定从工作区的 `skills/` 目录发现技能。每个子目录中的 `SKILL.md` 都是一个候选 Skill：

```text
workspace/
├── skills/
│   ├── code-review/SKILL.md
│   └── document-writing/SKILL.md
└── ...
```

### 3.2 解析 Skill 元数据

加载器需要将文件内容转换为结构化对象：

```python
@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    instructions: str
    path: Path
```

### 3.3 构造 Skill 注册表

Skill 注册表和第三章的 `ToolRegistry` 共享注册生命周期，但不共享领域职责：

```python
class NamedRegistry(Generic[T]):
    def register(self, item: T) -> None: ...
    def get(self, name: str) -> T | None: ...
    def all(self) -> list[T]: ...
    def names(self) -> frozenset[str]: ...

class ToolRegistry(NamedRegistry[Tool]):
    pass

class SkillRegistry(NamedRegistry[Skill]):
    def load(self, name: str) -> str: ...
```

代码中对应 `harness/registry.py` 的 `NamedRegistry`。它只做名称校验、重复检查、查找、枚举和摘要生成。`ToolRegistry` 继续由 `ToolExecutor` 和 `ToolPolicy` 负责权限与执行，`SkillRegistry` 由 `SkillLoader` 负责发现、由 `Skill` 负责按需读取正文。把执行策略放进共享父类会让两个领域产生不必要的耦合。

### 3.4 将可用 Skill 告诉模型

模型不需要看到所有 Skill 的完整正文，只需要将skill的名称和描述先发给模型即可。

```text
当前可用 Skill：
- code-review：检查项目中的代码质量和安全边界。
- document-writing：根据资料生成结构化文档。
```

模型选择 Skill 后，再加载对应skill正文发送给模型。

## 四、把 Skill 接入 Agent Loop

### 4.1 任务状态增加 Skill相关内容

第三章的 `TaskState` 可以增加 Skill 状态：

```python
@dataclass
class TaskState:
    goal: str
    messages: list[BaseMessage]
    active_skill: str | None = None
    skill_loaded: bool = False
    turns: int = 0
    tool_calls: int = 0
```

`active_skill` 表示当前任务使用的技能，`skill_loaded` 用于避免同一任务重复加载相同 Skill。

### 4.2 加载 Skill 指令到上下文

`load_skill`、`create_skill` 和 `update_skill` 都是工具定义，因此统一放在 `harness/tools/tools.py`。技能目录只保存 `Skill` 模型、扫描器和注册表，不再新增一套独立的 Skill Tool 文件夹。`load_skill` 用于加载指定的 Skill 内容：

```python
result = ToolMessage(
    content=f"已加载 Skill：{skill.name}\n\n{skill.instructions}",
    tool_call_id=call_id,
    name="load_skill",
)
state.messages.append(result)
```

以上是接入位置的示例代码，通过ToolMessage加载对应的工具执行结果。加载成功后再更新 `active_skill` 和 `skill_loaded`状态；失败时不修改状态。

正文随工具结果进入当前任务的历史消息，下一轮模型就能读取它。每个任务新建状态，因此不会污染下一次任务。

### 4.3 Skill 指导工具调用

例如加载了代码审查 Skill 后，模型会根据以下流程来进行工具调用：

```text
AIMessage：请求 search_files
ToolMessage：返回 Python 文件列表
AIMessage：请求 read_file
ToolMessage：返回源代码
AIMessage：按照 code-review Skill 输出审查报告
```

![Skill 指导下的 Agent Loop](assets/skill-agent-loop.svg)

*图：加载 Skill 后继续沿用原有工具循环。工具结果进入消息历史，模型可继续请求工具或输出最终回答。*

## 五、实现一个完整的 Skill

### 5.1 创建 `code-review/SKILL.md`

本章的示例文件如下：

```markdown
---
name: code-review
description: 检查项目中的代码质量、错误处理、安全边界和可维护性。
---

# Code Review Skill

当用户要求检查、审查或评估代码时使用此 Skill。

## 工作流程

1. 确定审查范围；
2. 使用 `search_files` 查找相关源代码；
3. 使用 `read_file` 读取必要文件；
4. 检查代码结构、错误处理、输入校验和安全边界；
5. 只报告有依据的问题；
6. 按优先级输出审查报告。

## 输出格式

每个问题包含优先级、文件路径和行号、问题描述、影响和修改建议。
```

### 5.2 注册代码审查 Skill

启动 Harness 时扫描 `skills/` 目录并注册 Skill：

```python
registry = SkillRegistry()
for skill in loader.discover(workspace / "skills"):
    registry.register(skill)
```

注册失败的 Skill 应记录错误并跳过，不能影响其他有效 Skill 的使用。为真正做到按需加载，发现阶段应只保留名称、描述和入口路径，完整正文在 `load_skill` 时读取；

## 六、让 Agent 从成功任务中积累技能 Skill Acquisition

**技能积累，就是把任务中已经奏效的方法由agent自己来提炼成 Skill，保存下来，后续任务中就能直接使用该方法，这样agent就能实现一种自进化。** 

### 6.1 任务成功后提炼经验

**任务成功只是技能积累的入口，不是创建条件。** Harness 先用可观察结果验证任务，再让模型从执行轨迹中提出候选方法。模型只能提出“是否可复用、是否新颖、适合创建还是更新”的建议，不能绕过验证直接写入。

```text
执行任务 → 验证成功 → 判断复用价值 → 提炼有效步骤 → 保存 Skill
```

这类问题可能一开始agent不知道该从何下手，用户也没有指出应该具体完成的步骤，可能连用户自己都有点不太清楚应该怎么完成这种任务，这时候agent就会根据自身的知识尝试不同的方法，最后达到成功的效果，那么这类工作就非常适合由agent去提炼成一个skill。

### 6.2 成功的任务不一定值得创建 Skill

读一次文件、回答一个简单问题，通常不值得保存为新技能。Agent 应根据成功任务的记录判断：

1. 这个方法是否适用于未来的同类任务？
2. 是否包含值得保留的操作顺序、验证方法或排错经验？
3. 哪些步骤有实际执行结果支持？
4. 已有 Skill 是否已经覆盖了这个方法？

多次尝试只是一个信号，不是自动创建条件。反复使用错误参数并没有产生新方法，就不需要生成技能。当前实现把这些判断收敛为 `decide_acquisition` 的确定性门控：任务必须正常完成，必须有至少一条可核实证据，方法必须跨任务可复用，不能被已有 Skill 覆盖，内容还必须通过安全和格式检查。

判断结果可以是三种：已有技能足够时跳过；已有技能缺少经过验证的步骤时更新；没有合适技能时创建。这三种决策都发生在任务成功之后。

![任务成功后提炼经验并积累技能](assets/skill-acquisition.svg)

*图：先验证任务结果，再判断复用价值。值得保留的方法经过校验和写入策略检查后保存，刷新技能目录，供后续任务按需加载。*

### 6.3 新增创建和更新 Skill 工具

在 `load_skill` 之外，`harness/tools/tools.py` 提供创建和更新技能两个工具，给 Agent 创建和更新 Skill 的能力。两个工具都属于写操作，必须加入 `ToolPolicy.require_confirmation`，并且只在积累门控通过后允许模型调用。

```python
create_skill(name: str, description: str, instructions: str)
update_skill(name: str, description: str, instructions: str,
             expected_version: str)
```

### 6.4 在原任务结束后接入提炼阶段

技能积累可以作为 Harness 的一个收尾阶段。它发生在正常任务循环结束之后，不需要修改第三章的工具消息协议。

```python
# 架构示意：这些辅助方法需要后续实现。
result = run_task(goal)

# 原循环必须保留执行记录，不能仅返回最终回答和轮数。
trace = get_task_trace(result)
verification = verify_task_result(goal, result, trace)

if result.status == "completed" and verification.passed:
    try:
        proposal = reflect_once(
            goal=goal,
            trace=trace,
            evidence=verification.evidence,
            existing_skills=registry.summaries(),
        )
        if proposal.action != "skip":
            validate_proposal(proposal, trace)
            # 检查重复内容、更新版本和写入确认策略。
            saved = persist_with_policy(proposal)
            if saved:
                registry.refresh()
    except SkillAcquisitionError as exc:
        record_acquisition_failure(exc)

return result
```

## 七、三个问题的重新技术分析

### 7.1 `tools.py` 应该放在哪里

`load_skill` 读取 Skill，`create_skill` 和 `update_skill` 修改 Skill 文件，它们都符合工具协议。把它们放在 `harness/tools/tools.py` 有三个好处：模型绑定只需要消费一个工具集合，权限确认和输出截断沿用 `ToolExecutor`，工具调用仍然以 `AIMessage.tool_calls` 和 `ToolMessage` 配对。`harness/skills` 只保留领域模型、发现和注册逻辑，避免技能目录承担执行入口。

工具文件不应直接动态导入任意 Python 模块。实现只接受已注册的 `SkillRegistry`，Skill 名称限制为单层目录名，目标目录固定在工作区的 `skills/` 下，创建和更新通过现有写入确认策略保护。

### 7.2 是否使用抽象注册器

应该使用一个小的 `NamedRegistry[T]`，但只抽象稳定的共同点。注册、查找、去重、枚举和摘要属于共同点，工具权限、工具执行、Skill 正文加载、版本并发控制都属于各自领域。推荐的依赖关系如下：

```text
NamedRegistry[T]
   ├── ToolRegistry      ── ToolPolicy / ToolExecutor
   └── SkillRegistry     ── SkillLoader / Skill.load_instructions
```

这比复制两个注册器更容易维护，也比让一个“万能注册器”了解工具和技能的全部生命周期更容易测试。后续如果注册对象需要版本、来源或启用状态，可以在 `NamedRegistry` 增加通用元数据；如果只对 Skill 生效，应留在 `SkillRegistry`。

### 7.3 成功验证如何触发技能积累

技能积累建议分成五道门：

1. **任务门**：`TaskResult.status == "completed"`，没有达到轮数、工具次数、取消或异常上限。
2. **结果门**：存在外部可观察的证据，例如测试通过、目标文件存在且内容匹配、查询结果满足约束，或用户明确确认结果正确。模型的“看起来完成了”不能单独作为证据。
3. **复用门**：方法描述的是可迁移的工作流程、判断规则、验证步骤或排错路径，而不是当前任务的文件名、账号、客户数据和一次性答案。
4. **新颖门**：与现有 Skill 做名称、摘要和正文检查。已有 Skill 已覆盖时跳过，只有经过验证的新步骤才进入更新候选。
5. **持久化门**：正文必须包含适用场景、步骤、验证方式和限制，不能包含密钥、个人数据、未验证结论或工作区外路径。创建和更新仍需写入确认。

`harness/skills/acquisition.py` 的 `decide_acquisition` 实现了前四道门和持久化前的安全门。它返回 `skip`、`create` 或 `update`，不直接写文件。真正的流程应保留 trace 和证据，调用一次反思模型生成候选，校验候选后再调用 `create_skill` 或 `update_skill`。这样“成功验证”是入口，而不是把所有成功任务自动变成记忆。

### 7.4 参考 Hermes 与其他 Agent 的共同取舍

公开的 Hermes Agent 采用可发现的技能目录和按需加载思路，技能内容以 Markdown 工作流为主，工具仍由运行时注册和执行。它强调通过任务轨迹总结可复用经验，但经验写入需要经过明确的教导或持久化路径。这个模式支持本章的“摘要先发现、正文后加载、验证后积累”。

Claude Code 的 `SKILL.md` 约定把技能的触发描述和详细步骤分开，并采用渐进式披露。OpenAI Codex 的 Skills 也采用目录元数据加入口文件的方式，只有命中任务时才读取完整指令。LangGraph、AutoGen 和 CrewAI 更强调工具或能力的注册、策略和执行分层，它们通常不会把工具函数和工作流文档混成一个注册对象。

因此本章采用三条可迁移结论：用目录和摘要完成发现，用工具协议完成加载和持久化，用独立验证器决定经验是否值得保存。Hermes 和这些 Agent 框架都没有把“任务成功”作为无条件写入记忆的充分条件。

可继续阅读：[Hermes Agent](https://github.com/NousResearch/hermes-agent)、[Claude Code Skills](https://docs.anthropic.com/en/docs/claude-code/skills)、[OpenAI Codex Skills](https://developers.openai.com/codex/skills/)、[LangGraph Tool Calling](https://langchain-ai.github.io/langgraph/how-tos/tool-calling/)。

## 本章小结

本章在工具系统的基础上引入了 Skill。工具是执行单个动作的能力，Skill 是完成一类任务的工作方法。通过 Skill 注册表、Skill 加载器和渐进式加载机制，Agent 可以根据用户目标选择合适的 Skill，根据指定工作流程来完成工作。

在此基础上，技能积累让 Agent 能够在任务成功并验证结果后，把已经奏效的方法提炼为新 Skill，或补充已有 Skill，这样让agent就拥有了自进化的一个能力，这作为一个个人任务助手来说是一个非常重要的能力，根据用户的使用习惯以及日常工作来使得自己更加适配用户的需求。

