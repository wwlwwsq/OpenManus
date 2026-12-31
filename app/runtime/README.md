# 长时运行 Agent 运行时（OpenManus · dev/long-run）

[![runtime tests](https://github.com/wwlwwsq/OpenManus/actions/workflows/runtime.yml/badge.svg?branch=dev/long-run)](https://github.com/wwlwwsq/OpenManus/actions/workflows/runtime.yml)

给 OpenManus 的 `ToolCallAgent.think()/act()` 外面套一个**单机常驻运行时**：状态存 SQLite，
daemon 一步一步推进；审批、人工输入、定时唤醒都落盘成 wait；进程被杀可以续跑；上下文长了自动压缩；全程可 `trace`。

Based on [OpenManus](https://github.com/FoundationAgents/OpenManus)（MIT，fork 自 commit `3309bf4`）。
上游 `main` 未改动，代码全部在 `app/runtime/` 与 `tests/runtime/`。

## 为什么要外挂一层

OpenManus 原版是一次性的请求-响应循环：

- `BaseAgent.run` 的 while 循环状态全在内存（`app/agent/base.py:137-153`），跑满 `max_steps` 就 `state=IDLE`、`current_step=0`（`:150-152`）；
- `Memory` 超过 100 条直接尾截断（`app/schema.py:175-181`），最早的任务描述被丢掉；
- `execute_tool` 没有任何审批（`app/agent/toolcall.py:183-192`）；
- `AskHuman` 是同步 `input()`（`app/tool/ask_human.py:20-21`），会卡死整个进程。

本运行时只复用 OpenManus 的「一次 think + act」：`think()` 原样调用 `ToolCallAgent.think()`，
`act` 由 `durable_act()` 重新实现（落盘、审批、回放）。

## 架构

```
python -m app.runtime.cli     submit / daemon / approve / answer / send / resume / trace / cancel
        │  读写同一个 SQLite 文件（WAL）
        ▼
  store.py  ──  runs / steps / tool_attempts / waits / events / checkpoints
        ▲
        │ claim_next_queued / fire_due_waits
   daemon.py ──► engine.run_step ──► ToolCallAgent.think()      （一次 LLM 调用）
                     │                    └─ 新增消息（含 next_step_prompt 注入）按 seq 落 steps
                     └─ durable_act ──► agent.execute_tool()
                            │  allow       写 pending intent → 执行 → done
                            │  ask         写 wait(approval) → run 变 waiting_approval
                            │  deny        写拒绝结果，工具不执行
                            └  ask_human   写 wait(input) → run 变 waiting_input
```

## run 状态

`queued` → `running` →（`queued` 继续下一步 | `waiting_approval` | `waiting_input` | `waiting_timer` | `paused_budget` | `finished` | `failed`）

`paused_interrupted`：崩溃后检测到有 `pending` 的工具执行记录，等人处理。
`cancelled`：`cancel` 之后。

## 崩溃语义（至少一次，不是 exactly-once）

- 执行工具**前**先写 `tool_attempts.status=pending`（intent 行）；执行完写 `done` + `result`。
- 进程重启时 `recover_stale_runs()` 把所有残留 `running` 的 run 回收：
  - 没有 pending → 回到 `queued`，照常重做（`steps` 已提交的部分不会重复）；
  - 有 pending → 停在 `paused_interrupted`，**不自动重放**；由人跑
    `resume <run_id> --retry-pending`（重试）或 `--skip-pending`（喂回「结果未知（进程中断），按人工选择跳过」的 tool 消息）。
- 已经 `done` / `denied` / `skipped` 的 tool_call 重新走到时只回放存储的 result，不会重复执行。
- 崩在 think 落盘之后、act 之前：`find_inflight_act` 找到最后一条 assistant 的 `tool_calls`，直接续 act，不再重新调 LLM。

## 表

| 表 | 作用 |
| --- | --- |
| `runs` | 目标、状态、phase（thinking/acting）、tokens 用量与预算、step 计数、max_steps |
| `steps` | 追加式消息史（user / assistant / tool），带 `seq`；`tool_call_id` 唯一，回放不重复追加 |
| `tool_attempts` | 每次工具调用的 intent 与结果：`pending_approval` / `approved` / `pending` / `done` / `denied` / `pending_input` / `skipped` |
| `waits` | 人 / 时间的等待：`approval` / `input` / `timer`，`status` pending→resolved/fired/cancelled |
| `events` | 审计时间线，`trace` 的数据源 |
| `checkpoints` | 压缩后的上下文快照（`upto_seq` + 压缩后的 messages JSON） |

## CLI

默认 db：`workspace/runtime/runs.db`（已被 `.gitignore` 忽略），可用 `--db` 改。
`python -m app.runtime` 是 `python -m app.runtime.cli` 的等价简写，下面统一写全名。

```bash
# 建 run（立刻排队，或定时唤醒）
python -m app.runtime.cli submit "帮我把工作区的 report.md 改短 200 字" --max-steps 20 --token-budget 50000
python -m app.runtime.cli submit "每天早上出日报" --at "2027-01-02 09:00"
python -m app.runtime.cli submit "5 分钟后开始" --in 300

# 常驻 daemon（空闲时 sleep，不调 LLM；--once 只跑一步；Ctrl+C 退出）
python -m app.runtime.cli daemon --poll 1.0
python -m app.runtime.cli daemon --poll 1.0 --mcp    # 额外允许 Manus 连接 MCP server（见下）

# 查看
python -m app.runtime.cli list
python -m app.runtime.cli status <run_id>
python -m app.runtime.cli waits [<run_id>]        # 列出 pending 的审批 / 提问 / 定时器
python -m app.runtime.cli trace <run_id> [--out trace.md]

# 处理等待
python -m app.runtime.cli approve <wait_id> yes           # 放行一次
python -m app.runtime.cli approve <wait_id> no --reason "命令太危险"
python -m app.runtime.cli answer <wait_id> "我的回答"      # 回答 ask_human
python -m app.runtime.cli send <run_id> "补充一句需求"     # 排队中/等待定时器的 run 追加用户消息；waiting_timer 会提前唤醒

# 崩溃后的人工决策
python -m app.runtime.cli resume <run_id> --retry-pending
python -m app.runtime.cli resume <run_id> --skip-pending
python -m app.runtime.cli cancel <run_id>
```

一次典型审批流：`daemon` 跑到 `python_execute` → run 变 `waiting_approval`（daemon 继续睡，不阻塞）→ `waits` 看到 wait → `approve <id> yes` → run 回 `queued` → daemon 下一步接着 act，已完成的工具调用只回放不重跑。

## 离线演示

不配 API key、不联网，用脚本化的假 LLM 和一个只记录代码文本的 `python_execute` 替身，
把「提交 → 审批等待 → 放行 → 续跑 → 结束 → trace」整条链路走一遍：

```bash
python -m app.runtime.demo                      # 默认写到 workspace/runtime/demo.db / demo_trace.md
python -m app.runtime.demo --db /tmp/d.db --out /tmp/trace.md
```

输出 5 行进度（`[2/5] daemon step 1 -> waiting_approval`、`[4/5] daemon 2 step(s) -> finished` 等）。
`python -m app.runtime.demo --help` 看参数。

## MCP 工具

默认不连 MCP：`Manus.think()` 在 `_initialized=False` 时会自动 `initialize_mcp_servers()`，
把 browser-use 子进程拉起来并把它的指令写进 memory（`app/agent/manus.py:197-203`）。需要 MCP
工具时给 daemon 加 `--mcp`：

```bash
python -m app.runtime.cli daemon --poll 1.0 --mcp
```

开启后 `app/runtime/agents.py` 的 `ManusFactory` 在 daemon 内按 run 缓存 Manus：首次 `think()`
连 browser-use 和 `config/mcp.json` 里的 server，后续步骤只把 `memory` 换成从 SQLite 重建的新列表，
不重复连接；run 进入等待（approval / input / paused）、结束、失败时 `run_daemon` 回调 `release`
断开，daemon 退出时 `aclose` 兜底。代价：等待后恢复或 daemon 重启会重连一次 MCP，server 的
instructions 可能再写一条 system 消息进 memory。

## 工具审批策略

默认（`app/runtime/policy.py`）：

- `python_execute`、`str_replace_editor` → `ask`（停成 wait，等人批）
- `ask_human` → 不走策略，永远变成 `input` 等待，不会调 `input()`
- 其它工具 → `allow`

覆盖：复制 `config/runtime.example.toml` 为 `config/runtime.toml`，改 `ask` / `deny`（或给 `allow` 进入白名单模式）。

## 上下文压缩

`app/runtime/compactor.py`，在每步结束时触发（`maybe_compact`）：

- 触发条件：估算 token（字符数 / 4）≥ `token_threshold`（默认 8000）；或 `max_messages > 0` 且消息数超过它。
- 规则：第一条消息（goal）钉住；最后 `keep_last_messages` 条（默认 12）保留原文；中间消息替换成一条系统摘要
  （`[记忆压缩] 较早的 N 条消息已省略；期间工具调用：…；此前最后一次助手输出：…`，确定性生成，不额外调 LLM）。
- 切点如果落在 tool 消息块中会回退到对应 assistant 消息，保证 `tool_calls` 与 tool 回复永远配对（`validate_pairs`）。
- 结果写入 `checkpoints`（记录 `upto_seq`）；之后 `load_context` = checkpoint 内的 messages + 之后的 steps。
  `steps` 原始记录不动，`trace` 仍能看到全量。

## 测试

```powershell
$env:PYTHONPATH = 'G:\My_Workspaces\Github_Learning_DW\OpenManus\repo'
& 'G:\My_Workspaces\Github_Learning_DW\OpenManus\repo\.venv\Scripts\python.exe' -m pytest 'G:\My_Workspaces\Github_Learning_DW\OpenManus\repo\tests\runtime' -q
```

全部用 `tests/runtime/fakes.py` 的 fake LLM / fake 工具，不需要 API key，不联网（`test_demo.py` 跑的是上面那套离线 demo）。
共 39 个测试，覆盖：单步落盘、next_step_prompt 注入、文本回复结束、max_steps、token 预算、崩溃续跑（子进程 `os._exit(9)`）、
pending 不重放、审批放行/拒绝、策略 deny、ask_human 输入等待、定时器到期唤醒、空闲零 LLM 调用、`send` 提前唤醒、
`resume --retry-pending/--skip-pending`、压缩后 goal 保留/配对有效/继续跑、trace 渲染、CLI、离线 demo、
`ManusFactory` 默认禁用 MCP / `--mcp` 缓存-释放、daemon 离开 queued 时释放 agent。

CI：`.github/workflows/runtime.yml`（[跑一次](https://github.com/wwlwwsq/OpenManus/actions/workflows/runtime.yml)）
在 Ubuntu × Python 3.12/3.13 上只装 runtime 测试需要的依赖，跑同一套测试和 `python -m app.runtime.demo`。
仓库原有的 Pre-commit checks（black / isort / autoflake）在每次 push 时也会检查全仓。

## 已知限制

- 单机单 daemon，无多节点租约；`running` 状态的残留判定假设同一时刻只有一个 daemon 在跑。
- 工具执行是「至少一次」语义，没有 exactly-once。
- 压缩摘要是确定性文本，不是 LLM 改写。
- 图像（base64）消息不落盘。
- `PlanningFlow` 与多智能体不在范围内；只覆盖 `Manus` / `ToolCallAgent` 这一条主路径。
- 默认 daemon（不带 `--mcp`）仍跳过 `Manus` 的 MCP 自动连接，不带 MCP 工具；`--mcp` 下 MCP 只在
  daemon 进程内按 run 缓存，等待后恢复或重启会重连，instructions 可能重复写进 memory。
- 没有独立 console script；命令是 `python -m app.runtime.cli`，或等价的 `python -m app.runtime`。
