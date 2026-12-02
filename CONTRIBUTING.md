# BoltOPs 贡献与提交规范

本规范用于新增算子、扩展公开接口、增加后端及优化已有实现。GitHub PR 和
GitLab MR 遵循同一要求，下文统称 PR。目标是让提交具备清晰的接口约定、
可复现的正确性与性能结果，并能随 wheel 正常交付。

## 1. 提交应包含什么

| 内容 | 新增算子 / 后端 | 扩展已有接口 / 功能 |
| --- | --- | --- |
| 实现 | kernel、调用封装、后端选择、必要配置 | 实现新增行为，保持原有调用兼容；不兼容变更需明确说明 |
| 公开接口 | 在对应算子子包导出，说明输入输出及限制 | 更新签名、参数说明、默认值及调用示例 |
| 正确性 | reference 对比、常见与边界用例 | 新行为测试、受影响原有路径的回归测试 |
| 性能 | 真实模型尺寸 bench、基线及实测数据 | 涉及执行路径、调度或性能时提供前后对比 |
| 文档与来源 | `docs/ops/`、README 算子表、版权与来源 | 更新受影响文档及第三方来源 |
| 打包 | 新子包和运行时资源进入 wheel | 新增子包 / 资源时检查打包声明 |

纯文档或工具改动只填写适用项，并在 PR 中说明不适用项。未完成验证可以先提交
Draft PR，转为待合并状态前需补齐结果；没有设备实测时应明确列出待验证项，
不能将收集成功或全部 skip 视为验证通过。

## 2. 实现、接口与目录

优先复用已有算子大类，例如 `gemm`、`fa`、`fused_moe`、`fla`；新增算子或接口
应放入对应大类。通用小算子统一放在 `boltops/generic/`。只有新增算子大类时，
才在 `boltops/` 下创建独立大类目录，不为每个小算子单独创建顶层目录。

以下 `<category>` 表示已有或确需新增的算子大类，`<backend>` 表示实际实现的
`triton` 或 `tilelang`，不要求同时提供两个后端。

```text
boltops/<category>/
  __init__.py                 # 公开 API 与默认后端选择
  <backend>/
    __init__.py
    <implementation>.py      # kernel 与 launch helper
    configs/                 # 必要时提供
    SOURCE.md                # 移植代码的来源说明
test/<category>/test_<feature>.py   # 也可沿用已有 test/test_<op>.py 布局
docs/ops/<category>.md
scripts/tune/                # 搜索 / 回写配置的离线调优入口
```

- 优先对齐 vLLM / SGLang 等调用方接口；在文档中记录对齐的版本或 commit、
  上游接口及有意保留的差异。没有对应接口时参考 HIPC / CUDA C。
- 从对应算子子包导出公开 API，例如 `from boltops.generic import attn_res`；
  更新该子包的 `__all__`。根包 `boltops` 只导出版本信息。
- 后端依赖采用延迟导入，避免导入算子包时强制加载未安装的可选后端。
  多实现并存时说明默认选择、分流条件和回退行为。
- 明确输入输出的 shape、dtype、layout / stride、设备要求、返回值、原地修改、
  可选参数及不支持的情况。扩展接口尽量保持默认行为兼容。
- 通用路径应覆盖声明支持的范围；特定 shape 或硬件的优化路径应有明确分流。
  复用已有公共工具，避免将离线调优搜索放入正常调用路径。
- 原创代码沿用仓库版权与 SPDX 文件头；移植代码保留原版权和许可证，
  在 `SOURCE.md` 或已有模块来源说明中记录仓库、路径、版本 / commit 及主要改动。

## 3. 正确性测试

正确性与性能测试复用仓库已有的 pytest / optest 测试体系。用例与 benchmark
放在 `test/`，复用已有 fixture 和自动发现机制，不新增平行测试框架或单独的
测试注册入口。本地可使用 pytest 验证相关用例，也可通过 optest 的 `acc` /
`per` / `all` 分别运行正确性、性能或两者；CI 的实际分工见第 6 节。

- 使用独立的 PyTorch reference 或可信上游实现对比，说明 `atol` / `rtol`
  等数值判定标准；量化算子说明 scale、量化格式和误差口径。
- 按声明支持的范围覆盖常见 shape、dtype、布局及边界情况，例如非 tile
  整除尺寸、最小尺寸、空输入、变长 / 分页输入；不适用的情况无需硬凑用例。
- 新增公开接口应通过公开入口验证；扩展已有功能时保留原有默认行为的回归覆盖。
- 修改调优配置、硬件 / shape 分流或增加后端时，验证命中条件、边界、不命中路径
  及回退行为，包括适用的缺失配置、其他 shape / dtype / 架构和工具链版本。
  对目标优化路径，必要时断言实际选中的实现或配置，避免仅验证输出相同却未进入
  新路径；不支持的输入应验证明确报错，而不是要求所有实现都提供通用回退。
- 仅对缺少依赖、设备或硬件能力等明确条件使用 skip，并写清原因。
  不得用宽泛异常捕获或放宽误差掩盖实现失败。

本地验证示例（使用 optest 时需提前安装，安装方式见 README）：

```bash
pip install -e ".[triton,dev]"   # TileLang 使用 ".[tilelang,dev]"
python -m pytest test/test_generic_attn_res.py -q
optest --op_name boltops --test_dir . --test_mode acc
optest --op_name boltops --test_dir . --test_mode all
```

将示例路径替换为本次涉及的测试。提交时分别记录以下覆盖的命令、环境、通过 /
失败 / skip / deselected 数量和未执行原因：

- 默认正确性用例，以及本次改动的回归用例。
- `slow` / 扩展网格：正确性可使用
  `python -m pytest test/test_generic_attn_res.py --runslow -m "not bench" -q`。
- 声明支持的目标架构及后端：列出哪些已实测、哪些尚未覆盖。

默认 CI 不执行 slow 网格，optest 成功或目标架构用例全部 skip 不代表完整支持
范围已验证。未执行的扩展用例应明确列出，不把默认用例结果写成全量验证。

## 4. 性能测试与结果

新增算子 / 后端应提供真实模型尺寸的性能用例；影响 kernel、调度、配置或
执行路径的修改，应提供改动前后的性能对比。只修改参数检查、文档等不影响
执行性能的内容时，可说明原因后将性能项标为不适用。

- 使用 `@pytest.mark.bench`，通过 `time_ms` fixture 计时：
  `ms = time_ms(run, bench_warmup, bench_repeat)`。新增用例不直接调用
  `do_bench`；具体契约以 [optest 性能规范](docs/optest_perf.md) 为准。
- shape 等关键参数使用 `pytest.mark.parametrize` 的标量参数，或含标量字段的
  dict / dataclass，确保它们能进入 CSV；dtype 可通过 `time_ms(..., dtype=...)`
  补充。计时区间外构造输入与 reference、执行正确性断言。
- optest 自动发现 bench，无需注册性能入口。仅在自动识别不满足需要时使用
  `PERF_OP` / `PERF_BACKEND(S)`；多后端按性能规范声明。
- 比较双方使用相同输入、dtype、计时范围、计时方式和统计量。说明测的是
  kernel 还是完整公开调用，是否包含量化、布局转换及临时内存分配。
  新增算子选择可信上游或 PyTorch 作为基线，并注明来源和版本。
- 基线和本次使用同一版本的测速代码及相同参数复测，记录测速框架 commit、
  optest 与 profiler 版本；两侧算子代码分别记录 commit。尤其修改公共计时
  工具、Graph 捕获或采样策略时，不直接比较由不同测速版本产生的历史 CSV。
  无法统一时注明差异、原因及比较局限，不将计时策略变化直接归为 kernel 收益。
- 不只报告最优 shape；列出代表性尺寸的结果及发现的退化。
  同时记录设备型号 / 架构、DTK、Python、PyTorch、Triton / TileLang 版本、
  对比 commit、运行命令、预热与重复预算。

性能验证使用已有 optest 入口：

```bash
optest --op_name boltops --test_dir . --test_mode per
```

本地调试子集可调用 optest 已有的底层入口，例如
`python scripts/run_operator_benchmarks.py --ops attn_res`。不另外编写性能收集
或结果转换接口。

新增用例需要确认对应 CSV 包含本次 case 的有效时延，而不只是 pytest 能运行。
默认 CSV 在 `optest_results/`。性能结果也需区分默认网格、slow / 扩展网格和
目标架构；额外 slow bench 可通过已有 pytest 入口加 `--bench --runslow -m bench`
执行，直接运行 pytest 时不会自动生成 optest CSV，应另附实测结果。
调优脚本放 `scripts/tune/`，随包发布的工具按已有
`boltops/tools/` 结构组织；调优搜索不接入 optest。

PR 中建议使用如下表格，时延统一为毫秒：

| case / shape / dtype | 基线 ms | 本次 ms | 加速比（基线 / 本次） | 说明 |
| --- | --- | --- | --- | --- |
| 填写实测 case | | | | |

## 5. 文档与打包

- 在 `docs/ops/` 中补充功能、接口、使用示例、支持范围、后端策略、
  正确性 / 性能测试命令和必要的性能结论。
- 新增公开算子或接口时，同步更新中英文 README 的算子列表和相关用法。
- 新增公开 API 时同步扩展 `test/test_package_smoke.py` 的公开导入 / 导出检查，
  在安装后的 wheel 环境验证，适用时补充缺少可选后端依赖仍可导入的检查。
- `pyproject.toml` 使用显式包列表：新增 Python 子包时更新
  `[tool.setuptools].packages`；新增运行时配置或资源时检查
  `[tool.setuptools.package-data]`。现有声明或 glob 已覆盖时无需修改配置文件，
  但仍需确认新文件确实进入 wheel。
- 涉及新增包 / 资源时，构建 wheel，检查产物包含实现与必要配置，并在干净环境、
  仓库目录外安装后验证公开导入及相关调用，防止 editable 安装掩盖漏打包。
  构建入口为 `./build_wheel.sh`。
- 提交必要的代码、测试、文档和正式配置。临时日志、压缩包、构建产物及一次性
  调试文件不混入提交；性能报告通过 PR 附件或有明确用途的文档提交。

## 6. PR / MR 提交说明

一个 PR 围绕一个明确目标组织，避免混入无关重构。建议使用
`feat(<op>): ...`、`fix(<op>): ...`、`perf(<op>): ...`、
`docs(<op>): ...` 等标题，例如 `feat(generic): add masked state scatter`。

按仓库模板填写：

1. **背景与行为**：解决什么场景，新增或改变了哪些调用行为。
2. **接口与实现**：公开 API、兼容性、后端分流、支持范围和上游来源。
3. **验证结果**：环境、准确命令及结果；说明失败 / skip 原因和待验证项。
4. **性能数据**：适用时给出可复现的基线、本次结果及退化说明。
5. **文档与交付**：关联文档、打包检查及已知限制。

按 [PR 模板](.github/pull_request_template.md) 填写，GitLab MR 也可参考同一内容，
不单独维护 GitLab 提交模板。不适用的项写明原因；所有测试结果必须来自实际执行，
不使用示例数据代替。

合并前完成相关正确性、性能及适用的打包验证，并检查 CI 结果：

- 当前 GitHub CI 先构建 wheel，在仓库目录外安装并通过 pytest 运行默认正确性
  用例（`-m "not slow"`，bench 默认跳过）；正确性通过后，再使用 optest `per`
  运行性能测试。因此，正确性 CI 使用 pytest 是既有流程的一部分。
- 外部 fork PR 使用内部 HCU Runner 前，需由具有仓库 Triage 或更高权限的
  协作者审查后添加 `ready hcu` 标签；批准绑定当次完整 commit SHA。之后每次
  推送（包括 rebase / Update branch）都需重新审查并重新添加标签。未获批准
  导致的阻塞或未运行，应与测试失败区分。具体流程见 [CI 说明](docs/ci/README.md)。
- GitLab 和 GitHub 的任务配置可能不同，以目标分支实际工作流为准。CI 通过不能
  代替本次改动未被默认任务覆盖的 slow 网格、目标架构或新分流路径验证。
  存量失败应提供基线复现结果，并说明与本次改动的关系。

## 7. 参考的开源贡献指南

本规范结合 BoltOPs 的现有接口、pytest、optest 和打包方式制定，参考了以下项目
的公开贡献指南与模板；这些项目的专用流程不作为 BoltOPs 的额外要求。

- [FlashInfer contributing guide](https://github.com/flashinfer-ai/flashinfer/blob/main/CONTRIBUTING.md)：
  kernel、API、测试、文档、包配置，以及优化前后的性能证据。
- [FlagGems contributing guide](https://github.com/flagos-ai/FlagGems/blob/master/CONTRIBUTING.md)：
  有明确目的的提交、测试、CI 与评审流程。
- [PyTorch PR template](https://github.com/pytorch/pytorch/blob/main/.github/PULL_REQUEST_TEMPLATE.md)：
  改动说明、测试计划、文档和性能结果检查项。
