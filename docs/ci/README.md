# CI 目录与文件职责

| 目录或文件 | 放置规则 |
|---|---|
| `.github/workflows/` | 只放 GitHub Actions 工作流 YAML，不放 shell 脚本；可复用工作流采用 `_` 前缀 |
| `.github/scripts/` | GitHub CI 专用的环境准备、构建包装、测试及发布脚本 |
| `scripts/ci/` | GitLab、GitHub 等平台共用的 CI 辅助工具 |
| `scripts/` 的其他目录 | 调优、benchmark 等项目通用工具 |
| `.github/scripts/_build_hcu_wheel.sh` | 本地开发与各 CI 共用的环境检查和 wheel 构建入口 |
| 根目录 `build_wheel.sh` | 旧命令兼容入口，转发到统一构建脚本 |
| `.agents/skills/build-hcu-wheel/SKILL.md` | 智能助手使用的构建操作说明 |
| `docs/ci/` | CI 架构、配置和迁移说明，不放执行脚本或构建产物 |
| `test/` | 正确性和性能测试用例 |

## 调用关系

```text
.github/workflows/ci.yml
  → .github/workflows/_build-test-wheel.yml
    → build（hygon-build）
      → python -m build --wheel（独立 Python 环境）
      → 上传 wheel artifact
    → correctness（hygon-bw1100-4card，按事件决定）
      → 下载对应 wheel、setup-env.sh、流水线内校验四卡
      → .github/scripts/test-correctness.sh
    → performance（hygon-bw1100-1card，PR，可并行）
      → .github/scripts/setup-env.sh
      → .github/scripts/test-performance.sh
        → scripts/ci/optest_to_junit.py
  → .github/workflows/_publish.yml（hygon-build，release/0.1.0 push）
    → .github/scripts/publish.sh
```

`.github/scripts/common.sh` 由需要 DTK 的 CI 脚本加载，负责公共初始化。`quality-gate.yml` 是独立的 PR 质量检查工作流。GitLab 保留在根目录的 `.gitlab-ci.yml`，使用同一个构建入口和报告工具。

`_build-test-wheel.yml` 接收各组 DTK、Python 和 Torch 版本，在 CPU build job 中构建并上传 wheel，再由四卡 correctness job 下载、安装并运行正确性测试，通过后由启用性能测试的组合在同一工作流中的 performance job 在单卡池独立执行性能测试。测试 job 都下载对应 wheel 并重新准备同一版本环境，ARC 负责设备分配，脚本不在 Pod 中调用 CIsmi 选卡。报告制品名称包含 DTK、Python 和 Torch 版本，避免各组上传冲突。实际硬件兼容性需要在 BW1100 上验证。

## 命名与维护

- 新增 GitHub 工作流和 CI 脚本使用小写短横线命名，如 `setup-env.sh`。
- `_build-test-wheel.yml` 和 `_publish.yml` 表示供其他工作流调用的配置；`_` 是约定，不是 GitHub 功能开关。
- 统一构建脚本保留既定名称 `.github/scripts/_build_hcu_wheel.sh`。
- CI 产物不放在脚本目录；wheel 使用 `output/`，性能日志使用 `optest_artifacts/`，按工作流上传为 artifact。
- 移动文件后，同步更新 GitHub/GitLab 引用和文档，不复制第二套实现。

## 版本配置

`ci.yml` 为 DTK26.04 和 DTK26.10 各构建一个纯 Python wheel。构建环境不安装 Torch，wheel 版本包含 DTK、构建时间和 Git 提交标识。

`release/0.1.0` 的同仓 PR 和 fork PR 都通过 `pull_request_target` 接收标签事件。具有 Triage 或更高权限的协作者审查提交后，在 PR 页面添加 `ready-hcu`。首次使用时可将仓库现有的 `ready hcu` 标签重命名为 `ready-hcu`。批准绑定打标签时的完整 head SHA，构建和测试将该提交与当时的 base SHA 合并后执行。

推送新提交、移除 `ready-hcu` 或关闭 PR 时，GitHub 会尝试取消该 PR 的在途运行。推送后如果旧标签仍在，需审查新提交、移除旧标签，再重新添加。完整重跑工作流时会重新检查 PR 是否开放、head SHA 是否一致及标签是否仍在。GitHub 可能为其它标签或取消事件记录跳过的运行。仓库适用的 GitHub Actions 事件策略须允许 `pull_request_target`。

PR 的正确性和性能测试运行 DTK26.04 / Python3.10 / Torch2.11.0 与 DTK26.10 / Python3.12 / Torch2.13.0 两组，每组安装对应的 Torch 并使用对应 DTK 的 wheel。正确性通过后执行性能测试。release/0.1.0 push 构建两个 wheel，并重新运行两组正确性和性能测试；每组构建、正确性及性能测试全部成功后，由对应的 `publish-2604` 或 `publish-2610` 发布。一组失败或取消不影响另一组发布。`ci-result` 汇总构建和已启用的测试结果。

在 Actions 的 **Run workflow** 中，可对所选分支或 tag 的提交手动运行两组构建和测试。构建的 wheel 可在本次运行的 **Artifacts** 中下载。

升级版本时，检查对应的 DTK/Python 容器及 HCU Torch/Triton/TileLang 包是否可用。不同 DTK 若需要不同版本，应拆开配置，不能只为减少重复而强行共用。发布任务的 Python3.12 容器只用于上传 wheel，不决定 wheel 的目标 Python 版本。

Torch 保持工作流传入的版本约束；NumPy 在 `common.sh` 按 Python 版本统一选择：Python3.10 使用 1.25.2，Python3.12 使用 1.26.4。正确性和性能测试复用此规则，不由 pip 自动升级到最新版；新增 Python 版本时需在公共脚本中配置对应 NumPy，否则报错。Triton、TileLang 和 apache-tvm-ffi 不写死版本。Triton 使用内网 HCU 索引。`setup-env.sh` 内嵌代码通过 `pip index versions --json` 查询内网 TileLang，选择匹配当前 DTK/Torch 的最新兼容构建，再把完整 HCU 版本交给 pip；普通依赖允许从阿里云源解析，FFI 版本由 TileLang 声明的范围决定，不提前安装公共源最新版。没有单独的 wheel 筛选脚本。内网缺少当前 Torch 的配套 TileLang 时明确失败；不回退到公共版、不跳过测试。安装后执行 `pip check`，校验 Triton/TileLang 的 DTK、Torch 构建标签，并在日志中输出实际版本。包源更新可能改变解析结果，失败时应核对配套包，不能通过移除 Torch 约束或强装不兼容依赖绕过。

发布任务调用 `_publish.yml`，传入镜像版本和构建产物的 DTK 标识。发布脚本读取镜像中的 `/opt/dtk/.info/rocm_version`，校验它与构建产物的 DTK 标识一致，再用 `CIUpload NIGHTLY --dtk_version` 上传 wheel。发布密码通过 `secrets.PYPI_PASSWORD` 传入。

学习、配置与切换步骤见 [GitHub Actions 迁移说明](github-actions-migration.md)。
