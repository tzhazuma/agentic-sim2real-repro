# PiPER 视频/图像到 MuJoCo 场景建模工具

- `model_new_media.py`：通用入口，输入图片文件夹/单图/视频，调用本机 WSL 内 Antigravity CLI 的 Gemini 模型（默认 `gemini-helium-low`）输出物体框/角色/尺寸估计，生成带官方 PiPER 双臂网格与空心容器/独立盒盖的 MuJoCo 场景 XML、`meshes/` 和对比预览图及 `manifest.json`。
- `scene_lib.py`、`ik_controller.py`：场景几何构造与基于随机 FK 种子+牛顿精修的多臂 IK 位置伺服控制器（含夹爪摩擦垫、连杆自碰撞规避设置）。
- `generate_8_scenes.py`：基于 `5090desktop` PiPER LeRobot 数据集 episode 0 的 DINO+SAM3 框生成 8 个任务场景与确认图。
- `run_all_physics_experiments.py`、`run_e2_improved.py`：复现感知噪声/二次观测消融、面包抓取改进、蓝盒交接策略与基座间距消融、开环轨迹回放实验。
- `fetch_piper_dataset.py`：通过 SSH 在服务器本地 ffmpeg 抽帧后拉取小图与 parquet（密码从环境变量 `PIPER_SSH_PASS` 读取，不硬编码）。

使用通用工具：
```bash
python model_new_media.py --input 图片或视频目录 --task "任务描述" --out 输出目录 --model gemini-helium-low
```
需要：Windows Python 安装 `numpy, Pillow, mujoco`，WSL 安装并登录 Antigravity CLI。
