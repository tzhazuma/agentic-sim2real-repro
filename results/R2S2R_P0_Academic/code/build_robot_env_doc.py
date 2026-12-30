# -*- coding: utf-8 -*-
"""Generate clean Word inspection report for 5090desktop real-robot environment (read-only)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from docx.shared import Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx_helpers import new_doc, h1, h2, para, bullets, table, set_run_font
from academic_docx import rich_para, ctable

OUT = r"C:\Users\tzh03\Downloads\5090desktop_真机环境与摄像头勘察记录.docx"


def main():
    doc = new_doc()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(12)
    r = p.add_run("5090desktop 真机环境与摄像头勘察记录")
    set_run_font(r, size=20, bold=True, color=(0x1B, 0x2A, 0x4A))
    p2 = doc.add_paragraph()
    p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r2 = p2.add_run("远程只读勘察（2026-12-30）—— 供现场接手准备使用，本次未执行任何机械臂动作或使能")
    set_run_font(r2, size=10.5, color=(0x5A, 0x66, 0x76))

    rich_para(doc, [
        ("只读勘察保证：", True),
        "本次仅通过 SSH 读取内核计数器、sysfs 设备信息、udev 规则、项目配置 JSON、数据集元信息，并调用 pyrealsense2 的 context().query_devices() 查询一次设备固件信息（未启动视频流 pipeline）。没有打开 CAN socket 发送任何帧、没有连接 18098 控制端口下发指令、没有使能电机、没有移动机械臂或夹爪、没有改动任何配置或进程。",
    ])

    h1(doc, "1  主机硬件与当前运行状态")
    table(doc, ["项目", "勘察结果"], [
        ["主机与系统", "fourdvlab-System-Product-Name（IP 10.19.127.168），Ubuntu 24.04（kernel 7.0.0-31），登录用户 fourdvlab"],
        ["计算资源", "RTX 5090 32GB（勘察时显存占用约 392 MiB、利用率 1%，基本空闲）；内存 123 GiB（可用约 114 GiB）；磁盘剩余约 936 GB"],
        ["机械臂进程", "唯一相关进程为 PID 12780：python -m piper_control --mode sim --arm both --port 18098（已运行约 6.4 天）。mode 可选 sim / observe / live；当前为 sim 仿真模式，不访问 CAN，不控制真机"],
        ["实时真机控制状态", "无 live 真机控制、遥操作录制或模型推理进程在运行；18098 监听在 127.0.0.1"],
    ], font_size=9.2)

    h1(doc, "2  双臂 CAN 接口与主从结构")
    ctable(doc, "表 2-1  当前生效的双臂 CAN 与 USB 适配器映射（piper_control/config.json 与 dual_follower_direct.json 一致）",
           ["机械臂", "CAN 接口", "USB 物理路径", "candleLight 适配器序列号", "链路状态"], [
        ["臂 a（arm_a，piper_follower_arm_a）", "can0", "USB 1-4", "004100454148570C20343133", "UP，1 Mbit/s，ERROR-ACTIVE"],
        ["臂 b（arm_b，piper_follower_arm_b）", "can1", "USB 3-5.2", "003C00264148570C20343133", "UP，1 Mbit/s，ERROR-ACTIVE"],
    ], font_size=8.8)
    bullets(doc, [
        "驱动与 udev：两只适配器均为 candleLight（gs_usb，USB ID 1d50:606f）。udev 规则 /etc/udev/rules.d/99-piper-can.rules 在 can* 添加/变化时自动设置 bitrate 1000000 并 ip link up。当前内核 can0/can1 名称与配置序列号映射一致。",
        "总线当前有实时帧流量：只读读取内核统计计数器（间隔 3 s）显示 can0 RX 增加 11,223 帧（约 3.74k 帧/s）、can1 RX 增加 11,227 帧（约 3.74k 帧/s）。说明机械臂硬件端处于上电并持续反馈状态的状态；本机 sim 进程不是这些帧的来源。",
        "错误计数器提示：当前 bus-off = 0（未掉线），但历史累计 error-pass 计数非零（can0 为 9434、can1 为 25055）。现场第一次接手时建议检查 CAN 插头接触、线缆屏蔽与两端终端电阻。",
        "旧拓扑配置未生效：hardware_pair_20.json 描述的是另一套单对主从（第三只适配器序列号 003F00294148570C20343133、原 can2，主从合并一条 CAN）。该 003F 适配器当前未出现在 USB 设备列表中，当前生效的是 arm_a/can0 + arm_b/can1 的双总线 dual_follower_direct 配置。",
    ])

    h2(doc, "2.1  主从录制协议与夹爪编码")
    bullets(doc, [
        "动作来源与状态来源：action 取 leader 主臂发出的最新目标帧（关节 0x155/0x156/0x157，夹爪 0x159），observation.state 取 follower 从臂反馈；每条录制 epoch 需要收到 0x155/156/157/159 全部当前控制帧后才进入 RECORDING。",
        "新鲜度与角度门控：反馈新鲜度上限默认 0.25 s；开局初始目标与 follower 关节差需在 5° 以内；控制目标在本 episode 内按“last_received_in_episode”保持，反馈陈旧或异常会中止当前 episode。",
        "夹爪量程与编码：从臂夹爪机械标定行程为 0–100 mm（项目提供专用标定脚本 calibrate_follower_gripper.py）；策略 action 使用二值编码（open=1 / closed=0，开阈值 50 mm、闭阈值 40 mm），state 保留 mm 实际开度。",
    ])

    h2(doc, "2.2  两套运动安全参数差异很大（现场首次联调务必核对）")
    ctable(doc, "表 2-2  piper_control 两套配置文件对比", ["参数", "commissioning.json（联调低速）", "config.json（默认常规）"], [
        ["点动速度百分比 speed_percent", "1 %", "100 %"],
        ["平移参考半径 travel_mm", "50 mm", "100,000 mm（等效极大）"],
        ["俯仰行程参数 pitch_travel_deg（JSON 原值）", "15（README 说明对应 ±15° 联调俯仰范围）", "3600"],
        ["最低 Z 限制 min_z_mm", "10 mm", "-100 mm"],
        ["工具偏移 tool_z_mm", "145 mm（README 明确提示现场须人工核实）", "0 mm"],
        ["夹爪参数", "grip_max_mm=100，grip_effort=500", "grip_max_mm=100，grip_effort=500"],
    ], font_size=8.8)

    h1(doc, "3  摄像头与传感器设备")
    ctable(doc, "表 3-1  策略三视角 RealSense D435（只读 pyrealsense2 固件信息接口核实，三台全部在线且与配置完全匹配）",
           ["角色", "型号", "固件序列号（serial_number）", "录制配置", "固件版本"], [
        ["top（顶视）", "Intel RealSense D435", "254522071383", "640×480 @ 30 fps，RGB，use_depth=false", "5.15.1.55"],
        ["wrist_a（臂 a 腕部）", "Intel RealSense D435", "254622071713", "640×480 @ 30 fps，RGB，use_depth=false", "5.15.1.55"],
        ["wrist_b（臂 b 腕部）", "Intel RealSense D435", "152222071348", "640×480 @ 30 fps，RGB，use_depth=false", "5.12.7.150"],
    ], font_size=8.8)
    bullets(doc, [
        "重要避坑提示：sysfs 和 /dev/v4l/by-id 里出现的 USB 序列号（如 350623020472，或空字符串）与 pyrealsense2 报告的固件序列号不一致。配置与程序均按固件序列号匹配；不要依赖 /dev/videoX 编号或 v4l by-id 字符串（/dev/video0–1 属于 Kinect，三台 D435 散在 video2–video19，USB 重枚举后编号可能变化）。",
        "附加传感器：另有一台 Microsoft Azure Kinect（固件序列号 000426292412，含 4K RGB、深度相机与麦克风阵列），对应 /dev/video0、video1（USB Bus 2），被 clay-reconstruct 用于深度与多视角场景重建。底层 D435 硬件支持深度，当前策略录制配置中 use_depth=false 仅录 RGB。",
    ])

    h1(doc, "4  现成的标定文件、真机数据集与模型资产")
    bullets(doc, [
        "场景与相机标定文件：/home/fourdvlab/clay-reconstruct/calibration/ 下有 table-frame.json（桌面坐标系）、stereo-initial-2pose.json、d435-rgb-1280x720.json；/home/fourdvlab/Videos/PiPER-Clay/20261216-*/calibration/ 下有多套录制标定（含 charuco-calib-tools-30mm.json 即 30 mm 方格 ChArUco、top-native.json、side-native.json、kinect-720p-dual-depth.json），并配有已录好的 top-color.mp4 / top-depth.mkv / side-color.mp4 / side-depth.mkv。现场只需核对标定板与机位是否未移动即可复用。",
        "现成真机 LeRobot v2.1 数据集（30 fps，robot_type=piper_dual_follower，14 维 action/state，含 top/wrist_a/wrist_b 三路视频）：datasets/piper/ 下有 8 个任务目录（fold_the_towel 100 集 54,995 帧、fold_tshirt 100 集 94,521 帧，以及 hand_blue_box、move_basket_together、put_block_in_bag、put_block_in_box、put_block_inside_basket、put_bread_inside_the_basket_new 等），datasets/ 根目录另有 pick_up_cup、put_apple_inside_the_basket、put_bread_inside_the_basket 等更多数据集。可直接用于离线真机建模、轨迹回放对齐与策略预训练。",
        "现成模型与桥接：projects/FastWAM 下有 PiPER 三相机 384 分辨率 uncond / joint 权重与 deploy/fastwam_piper 部署代码；openpi_setup/piper-client 提供双 PiPER 的 openpi 客户端（默认被动预览，执行需显式 --execute --yes 及限速参数）；LActor-real 与 piper_sdk 也在 projects/ 下。",
    ])

    h1(doc, "5  现场接手时的安全操作顺序建议（仅作清单，本次未执行）")
    bullets(doc, [
        "第一步（纯只读、不使能）：先核对两只 USB-CAN 适配器序列号与 can0/can1 映射（如映射不符由现场用户运行 scripts/fix_can_mapping.sh）；在 /home/fourdvlab/projects/piper_control 下运行 observe 只读检查（如 ./run.sh --mode observe --arm both --check）。README 说明 observe 不发送运动命令；若提示存在“其他控制帧”，先排查主臂目标帧来源或是否有其他控制器在占用 CAN。",
        "第二步（确认现场条件）：核实两臂是否支撑可靠、周围无障碍干涉、急停可达、145 mm 工具偏移是否符合实际夹爪/夹具；确认当前 CAN 上约 3.7 kHz 帧流量的发送者身份。",
        "第三步（现场人员同意并看着机械臂后才做的小范围联调）：使用 --config commissioning.json（1% 速度、50 mm 半径、±15° 俯仰、min_z=10 mm），不要用默认 config.json（100% 速度）。遵守 README 提示：勾选状态注意“退出示教自动接管”，离开网页后旧确认失效；不要用直接断电/失能方式解除锁定（悬空机械臂可能下落）。",
    ])

    doc.save(OUT)
    print("SAVED DOCX:", OUT, os.path.getsize(OUT))


if __name__ == "__main__":
    main()
