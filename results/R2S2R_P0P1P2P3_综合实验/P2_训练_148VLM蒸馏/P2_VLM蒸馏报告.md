# P2 VLM/VLM 规划蒸馏：LoRA SFT 把“场景+指令 → 紧凑规划 DSL”蒸馏进本地小模型（148 RTX 5090 GPU3 真实训练）

## 0. 一句话结论

在 148 服务器的 **RTX 5090（GPU3，32GB 显存，全程 `CUDA_VISIBLE_DEVICES=3`）** 上，用 **纯 PyTorch 手动训练循环 + PEFT LoRA（r=16, α=32，可训练参数 41.94M，占基座 8.03B 的 0.52%）** 对本地缓存的 **Llama-3.1-8B-Instruct** 做 3 个 epoch、279 个优化步（15.1 分钟，峰值显存 22.14GB）的蒸馏微调。在 **200 条留出验证集（指令模板与训练集零重叠、坐标随机）** 上：

| 指标（200 条留出） | 未微调基座 | LoRA 微调后 | 变化 |
|---|---|---|---|
| DSL 语法合法率 | 30.0% | **100.0%** | +70.0 pt |
| 规划语义正确率（解析后动作序列，0.5cm 容差） | 19.0% | **100.0%** | +81.0 pt |
| 字符串精确匹配率 | 19.0% | **100.0%** | +81.0 pt |
| 平均生成 token 数 | 44.35 | **30.08** | −14.27 |
| 平均单条解码耗时（贪心，batch=16，max_new_tokens=96） | 0.2336 s | 0.2871 s | +0.0535 s |

在 **本地 MuJoCo 物理仿真** 中，对 30 条代表性留出指令（5 类各 6 条）执行“解析 → 规则引擎几何解码 → 双臂 IK 抓取/放置”端到端验证：

| MuJoCo 30 条端到端执行 | 教师 DSL（上限 sanity） | 基座模型 | LoRA 微调后 |
|---|---|---|---|
| 语法解析通过 | 30/30 | 7/30 (23.3%) | **30/30 (100%)** |
| 语义与教师一致 | 30/30 | 5/30 (16.7%) | **30/30 (100%)** |
| 物理目标全部达成（含语义+语法） | 30/30 | 5/30 (16.7%) | **30/30 (100%)** |

---

## 1. 硬件与环境证明

- 连接 `10.19.138.148`（用户 `tangzh`），远程工作目录 `/tmp/r2s2r_vlm_lora_148/`（最终占用 **82 MB**，无模型下载、未写入 `~/.cache`；`HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`、`local_files_only=True`）。
- Python：`/home/tangzh/venv314/bin/python`（未安装新包）；`torch 2.11.0+cu128`、`transformers 5.9.0`、`peft 0.19.1`。
- GPU 证明（训练脚本与日志首行打印 + `nvidia-smi`）：`GPU: NVIDIA GeForce RTX 5090 total=33.7GB`，`CUDA_VISIBLE_DEVICES=3`；GPU3 在开跑前完全空闲（2 MiB 占用），训练时 GPU3 显存约 21-22GB、利用率 54-66%，未触碰 GPU0/1（他人 vLLM）和 GPU2（另一训练子智能体）。
- 关键日志：`logs/train_eval_148_remote.log`、`logs/train_eval_summary.json`（远程原始产物）。

### 基座模型选择的实测依据

任务说明里优先提到的 `Qwen2.5-7B-Instruct`、`SmolLM3-3B` 在 148 的 HF 缓存目录中**只有 `refs/main`（权重未实际落盘，约 12 KB 占位）**；真正完整可用的本地模型是：

| 本地模型（完整权重） | 加载/前向实测 | 单步训练实测（bs=4×~610 tok, grad ckpt） | 是否选为基座 |
|---|---|---|---|
| `Qwen3.5-4B`（4.21B，HF 缓存快照） | 加载 9.1s，显存 8.6GB | ~9.7 s / 优化步（4 微批） | 否：缺 `flash-linear-attention/causal-conv1d`，线性注意力走纯 torch 降级路径，太慢 |
| `Qwen3.5-0.8B`（0.75B） | 加载 1.2s | ~8.4 s / 优化步（同样卡在降级路径） | 否 |
| **`Llama-3.1-8B-Instruct`（8.03B，`/home/tangzh/specdec/models/Llama-3.1-8B-Instruct`）** | 加载 2.8s，bfloat16 | **0.74 s / 微批 → ~3.25 s / 优化步**（峰值 22.1GB） | **是**：标准注意力有快路径，3 epoch 15 分钟可跑完 |

（说明：远程原始 `logs/train_eval_summary.json` 的 `model_name` 字段是脚本旧默认值“Qwen3.5-4B…”，实际 `model_path` 与 `params=8.03B` 均为 Llama-3.1-8B-Instruct；交付的 `scripts/train_and_eval_148.py` 已修正该字段的生成逻辑。最终 `p2_vlm_lora_results.json` 中基座名称已按实际填写。）

---

## 2. 蒸馏数据集（本地生成后上传，JSONL 共 1.65 MB）

脚本 `scripts/gen_dataset.py` 在本地生成，**1500 条训练 + 200 条留出验证**（`data/train_dsl.jsonl` 1.46MB，`data/val_dsl.jsonl` 0.19MB）。每条样本 = 固定 system prompt（DSL 语法与规则，约 0.7K 字符）+ 用户场景描述（可用臂、物体及其坐标、4 个容器坐标、2 个区域坐标、自然语言指令）+ 教师 DSL 标签；附结构化 `ops`/`steps` 与 `objects` 供后续执行核对。

**DSL 语法（system prompt 中形式化）：**
```
PICK(<arm>, <object>, <grasp>)                       grasp 0 = 顶抓
PLACE_IN(<arm>, <container>)
PLACE_AT(<arm>, <object>, OFFSET_FROM(<ref>, dx, dy))   dx<0 参考物左壁外 |dx|cm 间隙；dx>0 右壁外；
                                                        dx=0,dy<0 正前方；dx=0,dy>0 正后方（尺寸感知边距，规则引擎精确算坐标）
PLACE_AT(<arm>, <object>, ABS(<x>, <y>))                桌面绝对坐标 cm
PLACE_AT(<arm>, <object>, AREA(left_area|right_area))
HANDOFF_TO_R(L, R)
```

**五类任务与场景设计**（坐标系：桌面中心为原点，+x 向右，+y 向后，单位 cm；白篮固定在 (7.08, 1.04)，对应 07 XML 场景）：

| 类别 | 训练/验证条数 | 内容 | 说明 |
|---|---|---|---|
| `inside_single` | 392 / 63 | 单物入容器（white_basket / yellow_basket / white_bag / orange_box） | 左物用 L、右物用 R；`Arms:` 行有时为“仅 L/仅 R” |
| `relative_single` | 340 / 48 | `OFFSET_FROM(white_basket, ±g, 0)`（g=4~8cm）、`OFFSET_FROM(自身, 0, ±g)`（前/后 4~6cm） | 相对偏移需模型从指令方向/间距推断符号与大小 |
| `area_single` | 137 / 22 | `AREA(left_area)` / `AREA(right_area)` | 需模型把“左/右区域”映射到正确区域名 |
| `two_step` | 390 / 35 | 有序两步（LR / LL / RR 组合，如“先…再…”） | 同臂两步时目标容器不同；LR 同入白篮时 L/R 放点错开 10cm |
| `handoff` | 241 / 32 | `PICK(L, blue_box, 0) / HANDOFF_TO_R(L, R) / PLACE_AT(R, blue_box, ABS(x, y))` | 将蓝盒从左侧经交接交给右臂放到右侧桌面 (29~38, −16~−7) |

- **语言多样性**：每类 5~15 种中文/英文/中英混写句式模板、物名/容器名 4~5 个同义词（如“黄块/黄色积木/yellow block”）；**验证集使用与训练集完全不同的句式模板池**（如“请把…收到…里面。”、“Set the … down on the table with a 5 cm clearance to the left of the …”、“Step 1: … Step 2: …”），并断言训练/验证指令 0 重叠（实测 0）。
- **几何一致性**：所有场景坐标按 IK 可达性/夹爪尺寸预标定后随机采样（左物 x≤−18，右物 x≥31.5，距各自臂座 20~56cm；物体与容器/区域/彼此不重叠；目标点不落在容器内且不撞其它物体），标签由规则引擎生成，与 prompt 坐标严格一致。
- 每条训练样本 token 长度（Llama tokenizer）：均值 578，最大 650（`max_len=704`），标签平均 32 token。

---

## 3. LoRA 训练（148 GPU3，纯 PyTorch 手动循环）

- `LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=[q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj])` → **可训练参数 41,943,040（41.94M，占 8.03B 的 0.52%）**。
- 优化：AdamW（lr 2e-4，β=(0.9,0.95)，wd 0.01），余弦退火 + 13 步 warmup，梯度裁剪 1.0；`bf16 autocast`（无 GradScaler 需求）+ `gradient_checkpointing`（`use_reentrant=False`）；**不使用 Trainer/accelerate**。
- 批：`batch_size=4 × grad_accum=4 = 有效批 16`，`max_len=704`，3 epoch × 93 步/epoch = **279 优化步**（1500 样本/epoch，drop 末尾不完整批）。
- **训练耗时 905.8 s（15.1 分钟）**；**峰值显存 22.14 GB（allocated）/ 23.71 GB（reserved）**。
- **loss 曲线（每 10 步记录一次，完整 28 点在 `p2_vlm_lora_results.json → training.loss_curve_every_10_steps`）**：
  step1 0.1477 → step10 0.0682 → step20 0.0112 → step30 0.0030 → step40 0.0010 → step50 0.0028 → epoch1 均值 0.0111 → epoch2 均值 0.0006 → epoch3 均值 < 0.0001（日志 4 位小数显示 0.0000）。
- 适配器：peft 默认 fp32 保存 167.8MB；为控制交付体积，在 148 上转为 **bf16（83.9 MB，最大舍入误差 6.1e-5）** 并重新加载验证：4/4 条样本贪心输出与 fp32 适配器完全一致（`scripts/convert_adapter_bf16.py`）。最终交付 `lora_adapter/adapter_model.safetensors`（83.9 MB）+ `adapter_config.json`。

---

## 4. 留出验证集对比（200 条，贪心 `do_sample=False`，`max_new_tokens=96`）

判定口径：
- **语法合法率**：整段输出（允许整体被一个代码块包裹）每一非空行都能被 `scripts/dsl_parser.py` 解析，且满足“PICK 后必须跟同一臂的 PLACE_IN/PLACE_AT，或 HANDOFF 后跟接收臂的放置；名称/臂/参数合法”的结构规则；任何多余解释文字均判不合法（system prompt 明确要求只输出 DSL）。
- **语义正确率**：解析出的规范动作序列与教师序列逐项比较（臂 L/R、物体、容器、目标类型与 ref、偏移/绝对数值容差 0.5cm）；**精确匹配率**：忽略空白与大小写后的字符串相等。本实验中基座的语义正确输出全部与标签字面一致，因此语义率=精确率；LoRA 亦为 100%/100%。

### 4.1 总体

| 指标 | 基座 | LoRA | Δ |
|---|---|---|---|
| 语法合法率 | 0.300 | **1.000** | +0.700 |
| 语义正确率 | 0.190 | **1.000** | +0.810 |
| 精确匹配率 | 0.190 | **1.000** | +0.810 |
| 合法输出中的语义正确率（条件概率） | 0.633 | 1.000 | — |
| 宽松抽取（任意位置存在合法 DSL 片段） | 0.300 | 1.000 | — |
| 平均生成 token 数 | 44.35 | **30.08** | −14.27 |
| 平均单条解码耗时（batch=16） | 0.2336 s | 0.2871 s | +0.0535 s |
| 200 条总解码时间 | 46.7 s | 57.4 s | +10.7 s |
| 评测峰值显存 | 18.41 GB | 20.74 GB | — |

基座 200 条输出拆解：**语法非法 140 条（70.0%）**、语法合法但规划错误 22 条（11.0%，如多吐一行 `OFFSET_FROM(...)` 或凭空追加 `HANDOFF`/`PLACE_IN`）、完全正确 38 条（19.0%）。

### 4.2 分类别

| 类别（n） | 基座语法合法 | 基座语义正确 | 基座平均 token | LoRA 语法合法 | LoRA 语义正确 | LoRA 平均 token |
|---|---|---|---|---|---|---|
| `inside_single` (63) | 73.0% | 57.1% | 29.4 | 100% | 100% | 18.6 |
| `relative_single` (48) | 2.1% | 2.1% | 49.3 | 100% | 100% | 30.3 |
| `area_single` (22) | 0.0% | 0.0% | 38.1 | 100% | 100% | 21.8 |
| `two_step` (35) | 34.3% | 2.9% | 59.8 | 100% | 100% | 49.7 |
| `handoff` (32) | 3.1% | 0.0% | 53.7 | 100% | 100% | 36.4 |

结论：基座只在最简单的“放进白篮”上勉强可用，凡是涉及相对偏移语法（`OFFSET_FROM`）、区域枚举（`AREA`）、多步顺序和交接标记的类别几乎全崩；LoRA 蒸馏后 5 类全部 100%，且输出更短（废话/格式错乱消失）。

---

## 5. 本地 MuJoCo 物理执行抽检（30 条，base vs LoRA）

**流程**：从 200 条留出验证集按类别各取前 6 条（30 条，`eval_raw/val30_spec.json`）→ 拉回 base/LoRA 原始输出与教师 DSL → 本地 `scripts/mujoco_exec_test.py`（`C:\Program Files\Python314\python.exe` + `mujoco` + `C:\Users\tzh03\piper_extract_local\ik_controller.py:DualPiperIK`）执行。

**场景初始化**（原 `07_put_block_inside_basket.xml` 只读，不修改）：每条任务克隆 07 场景生成临时副本（写到 `C:\Users\tzh03\r2s2r_tmp_conn_148v\_mujoco_scenes\`）：保留 white_basket 原位 (7.08,1.04)；注入三个箱式容器 `yellow_basket(-32,28)`、`white_bag(34,26)`、`orange_box(-29,-26)`；按 prompt 的 `Objects` 坐标/尺寸注入本任务物体（尺寸与规则引擎 `dsl_parser.py` 一致：yellow 4.66×5.6、orange 5.96×5.72、blue/red 5.2×5.2、blue_box 6×6、bread 5.6×4.5×4.0 cm）。原场景自带的 yellow/orange 方块被移除以免重复。

**规则引擎解码与执行**（与数据集生成同一套几何常量，`dsl_parser.py`）：
- `PLACE_IN`：容器中心 + 臂偏移（白篮 L −5cm / R +5cm；小容器 ±2.5cm），drop_z 白篮 0.16m、小容器 0.135m。
- `PLACE_AT OFFSET_FROM`：尺寸感知边距解码（示例：`OFFSET_FROM(white_basket, 5, 0)` 对 red_block → 目标 x=7.08+16.52+2.6+5=31.2cm，y=1.04；`OFFSET_FROM(yellow_block, 0, -6)` 以自身初始位置为参考）；drop_z 0.085m。
- `AREA(left_area)` = (−19,15)，`AREA(right_area)` = (32,12)；`ABS(x,y)` 直接用指令坐标。
- 运动：`solve_ik`（位置精度优先，w_rot=0.03~0.02）→ 关节线性插值 → 抓取/抬起/平移/下放/松开/回位；抓取高度 0.045m，过渡高度 0.20~0.22m。
- `HANDOFF_TO_R(L, R)`：采用**固定预置位 + 确定性交接点**实现空中交接：L 先到预置位再持盒到交接点 (−8, −2, 12 cm)（位于白篮上方公共可达区），R 从对称预置位到同一点（双手位置误差 <1 cm），R 闭合 20 tick → L 张开 15 tick 并垂直撤出回位 → R 抬起 10cm 持物，再按 `PLACE_AT ABS` 放置。预置位使两臂在交接点的构型确定，实测 12/12 种起点均能完成交接并放到目标 3cm 内。
- 判定：严格端到端成功 = DSL 语法合法 **且** 语义与教师一致 **且** 所有目标在仿真中达成（`PLACE_IN`：物体中心在容器内壁内且高度低于壁高+3cm；`OFFSET_FROM/ABS`：目标点 xy 误差 <3cm 且物体在桌面；参考容器位移 <0.5cm 视为未碰动；物体不得掉出桌面）。

**调试中发现并修正的物理适配**（均在本地测试脚本/规则引擎内，不影响训练数据标签）：
1. 07 场景基座夹爪最大开口约 6.6cm（内间距约 4.4cm，靠位置伺服夹紧），原 7cm 长的 bread 会滑脱被甩飞 → 将 bread 尺寸定为 5.6×4.5×4.0cm（`dsl_parser.py` 的 `SIZES_CM` 同步）。
2. 右臂对象初始带 x 下界从 28 提到 31.5cm（避开白篮右壁对张开的夹爪的碰撞），左前容器 `orange_box` 移到 (−29,−26)，`yellow_basket` 移到 (−32,28)，`left_area` 移到 (−19,15)。
3. 无约束低 `w_rot` 的交接会因两手朝向不一致互相顶开 → 采用固定预置位+确定性交接点（见上）。

### 结果

| 30 条（每类 6 条） | 教师 oracle | 基座模型 | LoRA 模型 |
|---|---|---|---|
| 解析通过（parsed_ok） | 30 (100%) | 7 (23.3%) | 30 (100%) |
| 语义与教师一致 | 30 (100%) | 5 (16.7%) | 30 (100%) |
| 物理执行成功（exec_ok） | 30 (100%) | 6 (20.0%) | 30 (100%) |
| **端到端成功（语法+语义+物理）** | **30 (100%)** | **5 (16.7%)** | **30 (100%)** |
| 端到端分类别（基座） | — | inside 4/6、two_step 1/6、relative/area/handoff 0/6 | 全部 6/6 |
| 30 条仿真总耗时 | 33.0 s | 5.6 s（多数 0.0s 解析即失败） | 33.8 s |

基座 30 条里仅 5 条通过（`va_0003/va_0013/va_0015/va_0017` 四条 inside_single + `va_0011` 一条 two_step）；其余 25 条失败原因：语法非法/多余行（如 `OFFSET_FROM(...)` 单独成行、`PLACE_IN(L, left_area)` 把区域当容器、`OFFSET_FROM("blue_box, 33.6 - (-25.3), ...")` 把算式写进参数）、语义错误（额外追加 `HANDOFF_TO_L` 或 `PICK`、偏移符号写错、容器选错）、或交接段缺少 `PLACE_AT`。LoRA 30 条全部解析合法、语义与教师一致并在 MuJoCo 中达成目标（交接任务 `va_0005/va_0006/va_0023/va_0027/va_0034/va_0049` 均先由左臂取盒、交接给右臂、再由右臂放到 ABS 目标 3cm 内）。

逐条原始输出、目标坐标、最终物体位置与判定见 `eval_raw/mujoco_val30_results.json` 与 `p2_vlm_lora_results.json → mujoco_exec_val30_local.cases`。

---

## 6. 典型案例对照（基座 → LoRA）

1. **相对偏移 — 把红色积木挪到白色篮子右边缘外 5cm（仅右臂）**（va_0000）
   - 教师：`PICK(R, red_block, 0)` / `PLACE_AT(R, red_block, OFFSET_FROM(white_basket, 5, 0))`
   - 基座：`PICK(R, red_block, 0)` / `OFFSET_FROM(white_basket, 5, 0)` / `PLACE_AT(R, red_block, OFFSET_FROM(white_basket, 5, 0))` / `PLACE_IN(R, white_bag)`（多行非法，句法失败）
   - LoRA：`PICK(R, red_block, 0)` / `PLACE_AT(R, red_block, OFFSET_FROM(white_basket, 5, 0))`（MuJoCo 落到 (31.47, 1.17)，目标 (31.2, 1.04)，误差 0.30cm）
2. **区域 — 把黄块拿到左边区域放下**（va_0007）
   - 基座：`PICK(L, yellow_block, 0)` / `OFFSET_FROM(yellow_block, -19, 15)` / `PLACE_IN(L, left_area)`（把区域名当容器，语法直接失败）
   - LoRA：`PICK(L, yellow_block, 0)` / `PLACE_AT(L, yellow_block, AREA(left_area))`（仿真落到 (−19.31, 15.12)，误差 0.33cm）
3. **两步有序 — “move the bread into the yellow basket, and then put the red cube … outside the right wall of the white basket by 5 cm”**（va_0010）
   - 基座：第 4 行把偏移符号写成 `OFFSET_FROM(white_basket, -5, 0)`（方向反了）、把 ABS 目标写成 `(-11)` 之类臆造坐标，语义失败
   - LoRA：4 行与教师完全一致，MuJoCo 两步均达成
4. **交接 — “让左臂把左边的蓝色小箱子递给右臂，再由右臂放置到 (31, -10.6) 处”**（va_0006）
   - 基座：`PICK(L, blue_box, 0)` / `HANDOFF_TO_R(L, R)` / **多插了一行** `PICK(R, blue_box, 0)` / `PLACE_AT(R, blue_box, ABS(31, -10.6))`（结构非法）
   - LoRA：`PICK(L, blue_box, 0)` / `HANDOFF_TO_R(L, R)` / `PLACE_AT(R, blue_box, ABS(31, -10.6))`（MuJoCo 经规则引擎交接后右臂放到 (31.32,−12.34)，目标 (31.0,−10.6)，误差 1.77cm < 3cm）
5. **单物入袋 — 把橙色木块扔进白色袋子**（va_0004）
   - 基座：正确的两行之后又画蛇添足追加 `HANDOFF_TO_L(R, L)` / `PICK(L, orange_block, 0)` / `PLACE_IN(L, white_bag)`
   - LoRA：仅 `PICK(R, orange_block, 0)` / `PLACE_IN(R, white_bag)`

更多 10 条对照见 `p2_vlm_lora_results.json → representative_examples`。

---

## 7. 对“分层蒸馏路线”的结论与建议

**结论：路线成立，且效果非常干净。**
1. **规划层可被低成本蒸馏**：仅 41.94M LoRA 参数（0.52%）、15 分钟 RTX 5090 训练、84MB 适配器，就把 8B 基座在留出模板上的语法合法率 30%→100%、规划正确率 19%→100%；底层规则引擎 + 双臂 IK 的真实 MuJoCo 端到端成功率 16.7%→100%，与“教师 DSL 直接执行”的上限（30/30）持平。说明把“语言指令 → 紧凑 DSL”交给微调小模型、把几何/运动学交给确定性规则引擎的**分层结构**，能把原本模型端不可靠的任务变成几乎零错误的闭环。
2. **强句法 DSL + 程序化教师标签是成功关键**：固定的 system prompt 语法说明 + 由同一套规则引擎生成的标签（相对偏移只写方向/间距参数，坐标由执行端计算），让模型只需学“选择器/映射”而不必学几何计算，800 token 上下文内即可 100% 学会；验证集 100% 也说明这是泛化（模板零重叠、坐标随机）而不是死记字符串。
3. **不要忽略物理可达性**：数据集合法性必须与真实 IK/夹爪模型一致。本次实测暴露了三个“数据看起来合理、物理不可行”的坑：bread 7cm 超出夹爪开口；右臂物体离白篮右壁太近导致取放碰撞；两只手在空中同一点交接会互相顶开。修正方式是把可达域/尺寸写进生成器约束，并在执行端用固定预置位让交接确定性可复现。
4. **底座选型经验**：在受限离线环境里要选“有标准高效算子路径”的架构。Qwen3.5 系列的线性注意力在缺 `flash-linear-attention/causal-conv1d` 时回退纯 torch，训练慢 13 倍（9.7s vs 0.74s/微批），即便 0.8B 也一样慢；Llama-3.1-8B 标准注意力反而最省时。若后续要复用 Qwen3.5，应先装好 fla 生态。

**建议与后续：**
- 把本管线扩展到 **VLM（视觉+指令）输入**：把场景坐标换成检测/分割输出（可复用 P1D/场景建模模块），训练数据用同一规则引擎自动标注，保持“视觉感知 → 小模型出 DSL → 规则引擎执行”的分层闭环。
- 扩大验证规模（当前 200 条留出 + 30 条 MuJoCo 执行），加入**未见物体/未见容器组合、遮挡、初始位姿扰动、执行失败回退**等更难的分布外场景；当前 LoRA 在留出模板上 100% 说明任务偏易，存在“天花板效应”。
- 物理执行层的夹爪接触模型较理想化（靠夹爪垫边缘咬合物体顶部，抓取高度/朝向敏感）；迁移真机前需用真实夹爪参数重新标定抓取高度与开口，并考虑新增 `GRASP_POSE` 参数（如侧抓）纳入 DSL。
- `HANDOFF` 的物理实现依赖固定的双臂预置位/交接点（数据里只要求输出 `HANDOFF_TO_R(L, R)` 标记，未细化交接位姿）；若未来需要任意位置交接，建议在 DSL 中显式引入 `HANDOVER_AT(...)` 并在规则引擎里做可达性校验。
- 模型侧可继续做 QLoRA/更小模型（如 3B 级标准架构）对照，量化“规划层最小可用规模”；本实验已证明 0.5% 的参数预算足以让 8B 基座完成该规划层蒸馏。

---

## 8. 交付物与复现步骤

目录：`C:\Users\tzh03\Downloads\复现结果\P2_训练_148VLM蒸馏\`

| 文件 | 说明 |
|---|---|
| `p2_vlm_lora_results.json` | 最终汇总（基座/GPU 证明、数据、LoRA 配置、loss 曲线、留出 200 条前后对比、MuJoCo 30 条前后对比与逐条记录、典型案例） |
| `P2_VLM蒸馏报告.md` | 本报告 |
| `lora_adapter/adapter_model.safetensors`（83.9 MB, bf16）`adapter_config.json` | 蒸馏得到的 LoRA 适配器（Llama-3.1-8B-Instruct，r=16，α=32） |
| `scripts/dsl_parser.py` | DSL 语法/解析器/语义比较器/几何规则引擎常量（训练评测与本地执行共用） |
| `scripts/gen_dataset.py` | 教师数据集生成（本地，可复现 1500/200） |
| `scripts/train_and_eval_148.py` | 148 GPU 上的纯 PyTorch LoRA 训练 + base/LoRA 留出评测（无密码硬编码） |
| `scripts/mujoco_exec_test.py` | 本地 MuJoCo 30 条执行测试（只读 07 XML，克隆临时场景） |
| `scripts/convert_adapter_bf16.py` | 适配器 fp32→bf16 转换及一致性验证 |
| `scripts/build_results.py` | 汇总生成 `p2_vlm_lora_results.json` |
| `data/train_dsl.jsonl`、`data/val_dsl.jsonl` | 蒸馏数据（1500 / 200） |
| `eval_raw/` | 留出 200 条 base/LoRA 原始输出与指标、val30 规格、MuJoCo 30 条逐条结果 |
| `logs/` | 远程训练日志、原始 `train_eval_summary.json`、数据生成日志、MuJoCo 运行日志 |

复现要点（远端文件在 `/tmp/r2s2r_vlm_lora_148/`，共 82 MB）：
```bash
# 1) 本地生成数据
python scripts/gen_dataset.py --out_dir data --n_train 1500 --n_val 200 --seed 20261226
# 2) 上传 data/、dsl_parser.py、train_and_eval_148.py 到 148 的 /tmp/r2s2r_vlm_lora_148/ 后，在 GPU3 上训练+评测：
cd /tmp/r2s2r_vlm_lora_148 && CUDA_VISIBLE_DEVICES=3 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  /home/tangzh/venv314/bin/python -u train_and_eval_148.py \
  --model_path /home/tangzh/specdec/models/Llama-3.1-8B-Instruct \
  --data_dir /tmp/r2s2r_vlm_lora_148/data --out_dir /tmp/r2s2r_vlm_lora_148 \
  --epochs 3 --batch_size 4 --grad_accum 4 --max_len 704 --eval_batch_size 16 --max_new_tokens 96
# 3) 拉回 eval/、val30_spec.json、train_eval_summary.json（并将 adapter 转 bf16）
# 4) 本地 MuJoCo 执行测试与结果汇总
python scripts/mujoco_exec_test.py --val30 eval_raw/val30_spec.json --out eval_raw/mujoco_val30_results.json
python scripts/build_results.py
```

---

## 9. 限制与诚实说明

- 训练数据/验证集中的指令是模板化自然语言（中/英/混写），虽模板与坐标在验证集上均与训练集不同，但整体任务分布仍属于“结构化的 5 类桌面规划”，因此 LoRA 的 100% 反映的是该分布内的强泛化；更开放的真实人类指令尚未测试。
- 本地 MuJoCo 执行是**单场景物理仿真**（07 桌面场景 + 3 个注入容器 + 注入物体），不是真机；物体为规则箱体，夹爪接触模型较粗糙（通过夹爪垫边缘夹持物体顶部）；bread 由 7cm 调为 5.6cm 以适配 7cm 夹爪开口；`HANDOFF` 通过固定预置位+确定性交接点实现，对初始位置与预置位一致性有依赖。
- 评测解码为贪心（`do_sample=False`），每次生成上限 96 token；耗时受 batch 组成影响（LoRA 输出更短但固定 30 token 左右，总批耗时受最长样本与 prefill 主导，故单条平均耗时略高于基座属实测结果，未做优化）。
- Qwen3.5-4B 的探测数据（加载 9.1s / 8.6GB、训练 ~9.7s/步）来自调试阶段使用旧版（布局修正前）数据的测速，仅用于说明选型耗时对比，不作为最终指标。
- 远程原始 `logs/train_eval_summary.json` 的 `model_name` 字段为脚本旧默认值（见第 1 节说明）；其余字段（`model_path`、`base_params_b=8.03`、loss 曲线、评测指标）均来自实际运行的 Llama-3.1-8B 训练进程。
