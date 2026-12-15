# 其余官方仓库核查与可运行部分复现报告

- 日期：2026-12-15
- 环境：服务器 148（Linux，Python 3.12.3，3×RTX 5090，CUDA toolkit 存在于 `/usr/local/cuda`），工作目录 `/dev/shm/tangzh_other_official`
- 本地归档：`C:\Users\tzh03\Downloads\repro\agentic-sim2real-repro\official_others\`
- 原则：未伪造 API key / HF token；所有阻塞均记录真实报错/现象。

## 总览

| 仓库 | 状态 | 关键事实 | 是否可完整复现 | 主要阻塞 |
|---|---|---|---|---|
| **GaP** (`graph-as-policy` + `open-robot-skills`) | 部分可复现（静态验证通过） | 含 4 个 vendored 子模块；`gap --help`、`gap registry list`、`gap skills check`（43 PASS）、`--validate-only`（0 errors）均真实运行通过；完整 `uv sync --extra quickstart` 失败于 `nvidia-curobo` 构建，sim 运行缺 viser/mujoco/libero/torch 等完整栈 | 静态验证可复现；端到端 sim 执行未复现 | ① cuRobo 构建报 `ModuleNotFoundError: No module named 'setuptools'`；② 完整栈需 torch/libero/mujoco/viser 等重型依赖；③ README 要求 `OPENROUTER_API_KEY`（或 Vertex/vLLM）与 gated SAM3 的 `HF_TOKEN`（本环境均未设置） |
| **RoboExpand** (`RoboExpand/RoboExpand`) | ❌ 无代码可复现 | 仓库 `HEAD=e5f3c60` 仅含 3 个文件：`README.md`、`LICENSE`、`assets/asset-scene.webp`；提交历史中有 `882de04 Add RoboExpand code placeholder`；无训练/推理/测试代码 | 否 | 官方仓库仅为占位 README，未发布任何代码（无 trajectory generalization / planning / tests / demo） |
| **Real2Worlds2Real** (`real2worlds2real`) | 部分可复现（CLI/schemas/doctor 通过，无离线测试套件） | 三个本地包安装成功（使用清华镜像）；`real2sim-harness --help`、`calibrated-scene-reconstruction --help`、`astra-station --help`、`astra-e2e schemas`、`chain/oversight/harness schemas`、`calibrated-scene-reconstruction schemas` 均运行成功；`real2sim-harness doctor` 输出 `blender: null`, `task_execution_ready: true`, `openai_api_key_set: false` | 轻量离线接口可复现；真实重建/策略流程未复现 | ① 仓库不含 pytest/离线测试文件；② 重建需 GPU 工作站 + Blender 4.5.15 LTS + Isaac Sim 5.1/Isaac Lab 2.3（独立 Python 3.11 环境/容器）；③ 需 ASTRA/OpenAI API key 或 Codex CLI 及模型授权；④ 策略任务目录（task directory、模拟器后端、真机 worker）不在发布范围内，需用户自备 |

---

## 1. GaP（https://github.com/graph-robots/graph-as-policy）+ open-robot-skills

### 已完成核查
- `git clone --recursive`（子模块：LIBERO-PRO、Variational-Automation-Benchmark、robosuite、robots_realtime；后两者嵌套子模块仍在拉取，已确认顶层 4 个子模块及 `robots_realtime` 主仓检出）。`HEAD=e572392cce48475d1ca4ba0f564d306e437a69cc`。
- 同级 clone `open-robot-skills`，`GAP_SKILLS_PATH` 指向它。
- 阅读 `README.md`、`pyproject.toml`、`examples/libero_quickstart/README.md`、`gap/cli/run.py`。`quickstart` meta-extra 在 gap 端含 `libero`（空别名）与 `open-robot-skills[quickstart]`（空），但 gap 基线依赖包含 `nvidia-curobo`（git）、`torch>=2.7`、`libero`、`robosuite`、`mujoco==3.6.0` 等重型依赖。
- 官方安装 `uv sync --extra quickstart` 尝试并失败；改用最小 venv（`pyyaml pydantic numpy msgpack msgpack-numpy scipy h5py opencv-python-headless trimesh`）+ `PYTHONPATH=gap-core/src:gap` 运行 CLI 做静态验证。

### 实际运行命令与输出（真实）
完整日志：`C:\Users\tzh03\Downloads\复现结果\Official_Others\gap_min_output2.txt`、`gap_check_output.txt`

1. `uv sync --extra quickstart`（`UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple`）：
   ```
   Using CPython 3.11.16
   Creating virtual environment at: .venv
   error: Failed to build `nvidia-curobo @ git+https://github.com/NVlabs/curobo.git@4ea77366ca48ee453e7df139e39fa6532af49f3b`
     cause: Call to `setuptools.build_meta.prepare_metadata_for_build_wheel` failed (exit status: 1)
       ModuleNotFoundError: No module named 'setuptools'
   ```
   尝试 `--no-install-package nvidia-curobo` 仍因同一构建元数据步骤失败。

2. 最小环境命令（入口 `gap.cli:main`）：
   - `gap --help` → 成功，列出 `{run,check,skills,tools,registry,generate,viz,trace-diff,benchmark,policy}`，rc=0。
   - `gap registry list` → 成功：
     ```
     PRIORITY  NAME               PATH                                              SOURCE  DIST               TOOLS  SKILLS  STATUS
     1         open-robot-skills  /dev/shm/tangzh_other_official/open-robot-skills  env     open-robot-skills  8      33      ok
     ```
   - `gap run examples/libero_quickstart/graph --sim libero_object_all_variance/0 --validate-only` →
     ```
     OK: 0 errors, 0 warning(s)
     [rc=0]
     ```
   - `gap run examples/libero_quickstart/graph_planner --validate-only` →
     ```
     [warning] subgraphs.grasp_sg.nodes.plan: could not introspect schema: union type hint for 'grasp_poses' must be T | None, got list[gap_core.types.Se3Pose] | gap_core.types.Se3Pose
     OK: 0 errors, 1 warning(s)
     [rc=0]
     ```
   - `gap skills check` → `43 bundle(s): 43 PASS, 0 WARN, 0 FAIL`（tools 的 venv 均显示 missing，提示 `gap skills install <name>`）。
   - `gap check` → 列出一批 READY 技能，其中 `[skill] transporting-objects: BLOCKED — blocked by: vlm ...`（需 connector 与 vlm bundle）。
   - 尝试实际 sim 执行 `gap run examples/libero_quickstart/graph --sim libero_object_all_variance/0 --no-video --trace-dir /tmp/gap_trace_test` →
     ```
     File ".../gap/gap/envs/libero_env.py", line 24, in <module>
       import viser.transforms as vtf
     ModuleNotFoundError: No module named 'viser'
     [rc=1]
     ```
     （这是最小依赖环境下的真实报错；补齐 viser 后仍会依次需要 mujoco/libero/robosuite/torch 等，且感知路径需 GroundingDINO + gated SAM3 权重 + VLM 提供商 key。）

### 是否可复现
- **静态验证可复现**：`--validate-only` 对示例 graph 给出 OK，`gap skills check` 全部 PASS。
- **端到端 quickstart 未复现**：卡在依赖安装（cuRobo 构建）与模型/API 凭据。

### 阻塞点
1. `uv sync --extra quickstart` 无法完成：`nvidia-curobo` 构建隔离缺 `setuptools`（上游 pybuild 声明问题）；即使绕过，还会拉取 torch/LIBERO/robosuite 等数 GB 依赖并可能编译 CUDA 扩展。
2. 实际运行需要 `OPENROUTER_API_KEY`（或 Vertex/vLLM 配置）与 `HF_TOKEN`（访问 gated `facebook/sam3` 权重，首次下载约 3.5 GB）。
3. 技能 bundle 的独立 venv（sam3、grounding-dino、vlm、curobo 等）尚未安装。

### 下一步
- 若需完整运行：在 Linux+GPU 机器上为 `nvidia-curobo` 补 `setuptools`（或在 `[tool.uv] extra-build-dependencies` 添加后重跑 `uv sync --extra quickstart`），设置 `HF_TOKEN` 与 OpenAI 兼容端点（可用本地 vLLM，设 `GAP_VLM_BASE_URL`/`GAP_VLM_MODEL`），执行 `gap skills install --all` 与 `gap skills check --download`，再跑 `MUJOCO_GL=egl uv run gap run examples/libero_quickstart/graph --sim libero_object_all_variance/0`。

---

## 2. RoboExpand（https://github.com/RoboExpand/RoboExpand）

### 已完成核查
- `git clone https://github.com/RoboExpand/RoboExpand.git`，`HEAD=e5f3c607080d9ac689055654d0e03f403098941c`。
- `git ls-tree -r --long HEAD` 仅列出：
  - `LICENSE`（11358 B，Apache-2.0）
  - `README.md`（7786 B）
  - `assets/asset-scene.webp`（992084 B）
- 仅有 `main` 分支，无 tag；提交历史：`882de04 Add RoboExpand code placeholder`、`1ea3671 Expand project README...`、后续仅 README/资产更新。
- README 描述论文 *RoboExpand: A Real2Sim2Real Data Engine with Agentic Reconstruction and Multi-View Video Generation*（arXiv:2611.36418），提到 reconstruction agent、trajectory generalization/replan（720/768 layouts）、multi-view video generation 等，但仓库未包含对应代码。

### 是否可复现
- **否**。没有任何可独立运行的 trajectory generalization / planning / tests / demo 入口，也没有脚本或依赖清单。

### 阻塞点
- 官方仓库只发布了占位 README 与 1 个展示图；代码、模型权重、数据、训练/评测脚本均未开源。

### 下一步
- 关注仓库更新或联系作者获取代码；在代码发布前无法复现，也无法评估其实现细节。

---

## 3. Real2Worlds2Real（https://github.com/real2worlds2real/real2worlds2real）

### 已完成核查
- `git clone`，`HEAD=e59869add74d33d11280e010f3d74f0dddeb3850`。
- 阅读根 `README.md`、`AGENTS.md`、`end_to_end/README.md`、`end_to_end/docs/reconstruction.md`、`policy_development/README.md`、`real2sim/docs/INSTALLATION.md` 与三个 `pyproject.toml`。
- 仓库结构：`real2sim/`（`real2sim_harness` + `calibrated_scene_reconstruction`）、`policy_development/`（`astra_station`）、`end_to_end/`（`astra_e2e`）、`examples/`（titanic、naiwa 等）。仓库内未发现 `test_*.py`/pytest 测试套件（仅有 `real2sim/scripts/isaac_physx_smoke.py`、`examples/titanic/source/smoke` 等需 Isaac Sim 的 smoke）。
- 在 Python 3.12 venv 中安装三个本地包（首次直连 pypi.org 超时，改用 `https://pypi.tuna.tsinghua.edu.cn/simple` 成功）。

### 实际运行命令与输出（真实）
完整日志：`C:\Users\tzh03\Downloads\repro\agentic-sim2real-repro\official_others\outputs\r2w2r_cli_output.txt`

```sh
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -q -i https://pypi.tuna.tsinghua.edu.cn/simple ./real2sim ./policy_development ./end_to_end
source env.sh
```

- `real2sim-harness --help` → 成功，子命令 `{task,deliver,doctor,extract-video,reopen-scene,generate,resume,cousins}`。
- `calibrated-scene-reconstruction --help` → 成功（`tool` 可选 `schemas`/`stage_s0` 等/`evolve`）。
- `calibrated-scene-reconstruction schemas` → 输出 `object_blender_run` 等 JSON schema。
- `astra-station --help` → 成功，子命令 `{bind,init,tools,status,heldout,prompt,handoff,exec,run,new-twin-task}`。
- `astra-e2e schemas` → 成功，顶层 keys `['request', 'module_plan', 'stages', 'delivery_record']`，`stages` 含 6 项：`['observations', 'real2sim', 'station_task', 'policy_development', 'sealed_evaluation', 'real_preparation']`。
- `python -m astra_e2e.chain schemas` → 成功（request JSON schema 开头已输出）。
- `python -m astra_e2e.oversight schemas` → 成功，keys `['intake', 'packet', 'report']`。
- `python -m astra_e2e.harness schemas` → 输出 `{"tools": [...]}`，含 `chain_init` 等工具定义（head 截断处为 BrokenPipe 属管道关闭，非程序错误）。
- `real2sim-harness doctor` → 真实输出：
  ```json
  {
    "python": "3.12.3",
    "blender": null,
    "blender_ready": false,
    "task_execution_ready": true,
    "openai_api_key_set": false,
    "chatgpt_plan_auth_dir": null,
    "chatgpt_plan_auth_present": false
  }
  ```

### 是否可复现
- **轻量离线部分可复现**：安装、所有 CLI 入口、schemas 生成、doctor 环境检查均成功。
- **重建/策略闭环未复现**：无离线测试套件，且实际重建依赖 Blender/Isaac/模型/凭证。

### 阻塞点（依据文档与 doctor）
1. **无离线 tests**：仓库不含 pytest 测试文件；验证命令就是 CLI/schemas/doctor。
2. **Blender 4.5.15 LTS 未安装**：`doctor` 显示 `blender: null, blender_ready: false`；重建生成与渲染需要 Blender。
3. **Isaac Sim 5.1 + Isaac Lab 2.3 未安装**：文档要求独立 Python 3.11 环境、容器镜像 `nvcr.io/nvidia/isaac-lab:2.3.0`（Kit/PhysX/RTX），用于物理/场景检查与 `isaac_physx_smoke.py`。
4. **ASTRA 模型/授权未配置**：`openai_api_key_set=false`、`chatgpt_plan_auth_present=false`；还涉及 Codex CLI（或 OpenAI API key）& 模型连接。
5. **任务目录未发布**：`policy_development` 只含任务无关框架，task specs、Isaac task backends、真机 worker 需用户自备；真机验证按设计始终为 pending（由人运行）。
6. 文档还提及 GPU 场景流水线需按 `real2sim/setup/*.sh` 构建 pinned Python 3.11 envs（含 CUDA 特定依赖）。

### 下一步
- 安装 Blender 4.5.15 LTS 并设置 `--blender`/PATH；准备 Isaac Lab 2.3 容器或本地安装与 `REAL2SIM_ISAAC_PROFILE=5.1`；配置 OpenAI/ASTRA 凭证；运行 `real2sim-harness doctor` 确认 `blender_ready=true`、`openai_api_key_set=true`；构建场景 pipeline pinned envs 后按 `end_to_end/docs/reconstruction.md` 执行 `astra-e2e init/plan/step/advance`。

---

## 归档文件
- 本报告：`C:\Users\tzh03\Downloads\复现结果\Official_Others\report.md`
- 汇总数据：`metrics.json`、`slides_summary.json`（同目录）
- 关键代码/文档/输出同步：`C:\Users\tzh03\Downloads\repro\agentic-sim2real-repro\official_others\`
  - `gap/`：README、pyproject.toml、`examples/libero_quickstart/`（workflow 与脚本）
  - `roboexpand/`：README、LICENSE
  - `r2w2r/`：README、env.sh、三份 pyproject、`end_to_end/README.md`、`end_to_end/docs/reconstruction.md`、`policy_development/README.md`、`real2sim/docs/INSTALLATION.md`
  - `outputs/`：真实命令输出日志、运行脚本、git 信息
- 未同步大型子模块/权重/模型；未执行 git push。
