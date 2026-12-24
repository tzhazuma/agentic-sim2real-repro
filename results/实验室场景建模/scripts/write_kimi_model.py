# -*- coding: utf-8 -*-
import json

kimi = {
  "model_name": "Kimi (主智能体直接看图人工建模)",
  "lab_overview_zh": (
    "实验台上是一套基于 AgileX PiPER 机械臂的主从遥操作/双臂数据采集工位。"
    "左边白色桌架的桌面上铺绿色防静电垫，上面固定有 2 台 PiPER 从臂：前侧一台末端带红色 3D 打印相机支架、白色相机（带白色线缆）和黑夹爪，"
    "后侧一台末端为黑色平行夹爪（旁有小相机支架），两台臂后方立着一根黑色立杆（顶部装白色相机），绿桌面上还有一个黄色蜂窝网纹圆篮和黄色零件。"
    "右边乐歌（LOCTEK）升降桌（浅木色台面）上并排放有另外 2 台 PiPER 臂（主手/示教臂，深色平行夹爪），旁边有外接显示器（开着代码编辑器与终端）、键盘、鼠标垫。"
    "桌面操作区摆放一套彩色 3D 打印物体与工具：蓝色敞口收纳盒（内装蓝色超细纤维抹布）、ChArUco 标定纸板（CALIB.TOOLS，5x7，IDs 0-16，2026-11-13 v0.1.0）、"
    "白色带方孔定位模具/托盘、黄色圆饼块、蓝色 4x1 四凸点大颗粒积木条（类 Duplo 规格）、浅蓝/白色长条带槽工具（带长椭圆孔和 U 口）、"
    "淡蓝色半透明塑料杯、红色开口小支架/槽件、橙红色环状网纹发圈、黑色 L 型支架块、黑色内六角长螺丝。背景边缘有黄色包装袋和灰色衣物。"
  ),
  "hardware_zh": {
    "arms_count_total": 4,
    "arms_layout": "绿桌左侧 2 台 PiPER（左前带红色腕部相机支架，左后带小相机），右侧木桌 2 台 PiPER（主手），另配立杆顶置相机",
    "aruco_board": "ChArUco (squaresX=7, squaresY=5), DICT_6X6_250, IDs 0-16, legacy=True, squareLength=25mm(由A4纸宽/积木/杯径交叉验证), marker/square=0.7"
  },
  "per_image": {
    "p110": {
      "summary_zh": "近俯视角拍绿色桌面上的静态物体阵列，左下白色方槽托盘压在标定纸上，蓝收纳盒内放蓝布，中间偏左黄色圆饼、蓝色4凸点积木条、浅蓝带槽长条，右侧浅蓝杯、红色小支架、红发圈和黑支架。人的手指伸在黄色圆饼上方。",
      "task_zh": "桌面物体布置/分类抓取任务前的摆放场景，手指正在指向黄色圆饼",
      "objects": [
        {"id": "blue_bin", "zh": "蓝色收纳盒", "color": "blue", "bbox_1000": [148,134,419,444], "center_1000": [284,289], "size_est_cm": [20,15,8]},
        {"id": "blue_cloth", "zh": "蓝色抹布", "color": "blue", "bbox_1000": [193,144,419,528], "center_1000": [307,333], "size_est_cm": [16,14,4]},
        {"id": "yellow_clay_bag", "zh": "黄色包装袋", "color": "yellow", "bbox_1000": [255,0,562,171], "center_1000": [409,79], "size_est_cm": [22,15,4]},
        {"id": "white_mold_tray", "zh": "白色方槽定位托盘", "color": "white", "bbox_1000": [8,579,219,889], "center_1000": [112,736], "size_est_cm": [10,9,2.5]},
        {"id": "yellow_puck", "zh": "黄色圆饼块", "color": "yellow", "bbox_1000": [281,574,365,745], "center_1000": [323,659], "size_est_cm": [4.2,4.2,2.0]},
        {"id": "blue_brick_4x1", "zh": "蓝色4凸点积木条", "color": "blue", "bbox_1000": [405,426,504,824], "center_1000": [454,625], "size_est_cm": [12.8,3.2,2.5]},
        {"id": "lightblue_tool_bar", "zh": "浅蓝长条带槽工具", "color": "white_blue", "bbox_1000": [461,139,539,454], "center_1000": [500,296], "size_est_cm": [15,2.6,1.2]},
        {"id": "black_screw", "zh": "黑色内六角螺丝", "color": "black", "bbox_1000": [508,579,534,704], "center_1000": [521,641], "size_est_cm": [4.5,0.6,0.6]},
        {"id": "lightblue_cup", "zh": "浅蓝塑料杯", "color": "lightblue", "bbox_1000": [539,208,658,468], "center_1000": [599,338], "size_est_cm": [7.5,7.5,8.5]},
        {"id": "red_slot_bracket", "zh": "红色开口槽支架", "color": "red", "bbox_1000": [633,417,716,656], "center_1000": [674,537], "size_est_cm": [6,4,5]},
        {"id": "orange_hair_tie", "zh": "橙红网纹发圈", "color": "orange_red", "bbox_1000": [586,153,693,248], "center_1000": [639,200], "size_est_cm": [8,5,2.5]},
        {"id": "black_stand", "zh": "黑色支架块", "color": "black", "bbox_1000": [651,171,758,378], "center_1000": [704,274], "size_est_cm": [7,5,5]},
        {"id": "charuco_board", "zh": "ChArUco标定纸", "color": "white_black", "bbox_1000": [50,80,370,680], "center_1000": [210,380], "size_est_cm": [21,29.7,0.1]},
        {"id": "grey_cloth", "zh": "灰色衣物", "color": "grey", "bbox_1000": [145,0,260,140], "center_1000": [203,65], "size_est_cm": [20,20,4]}
      ],
      "robot_arms": []
    },
    "p092": {
      "summary_zh": "较广角的桌面俯拍，能看到桌沿左侧的白色收纳篮、蓝盒与抹布、白色定位模具，黄色圆饼与蓝色积木，右侧浅蓝杯、红支架、发圈和黑支架。左手张开悬在模具与圆饼之间。",
      "task_zh": "展示桌面初始摆放/手部准备整理或抓取物体",
      "objects": [
        {"id": "blue_bin", "zh": "蓝色收纳盒", "color": "blue", "bbox_1000": [328,98,598,405], "center_1000": [463,251], "size_est_cm": [20,15,8]},
        {"id": "blue_cloth", "zh": "蓝色抹布", "color": "blue", "bbox_1000": [374,122,592,515], "center_1000": [483,318], "size_est_cm": [16,14,4]},
        {"id": "yellow_clay_bag", "zh": "黄色包装袋", "color": "yellow", "bbox_1000": [408,0,660,140], "center_1000": [534,70], "size_est_cm": [22,15,4]},
        {"id": "white_mold_tray", "zh": "白色方槽定位托盘", "color": "white", "bbox_1000": [135,532,415,842], "center_1000": [275,687], "size_est_cm": [10,9,2.5]},
        {"id": "yellow_puck", "zh": "黄色圆饼块", "color": "yellow", "bbox_1000": [462,644,557,805], "center_1000": [510,725], "size_est_cm": [4.2,4.2,2.0]},
        {"id": "blue_brick_4x1", "zh": "蓝色4凸点积木条", "color": "blue", "bbox_1000": [556,418,680,810], "center_1000": [618,604], "size_est_cm": [12.8,3.2,2.5]},
        {"id": "lightblue_tool_bar", "zh": "浅蓝长条带槽工具", "color": "white_blue", "bbox_1000": [632,104,723,448], "center_1000": [678,276], "size_est_cm": [15,2.6,1.2]},
        {"id": "black_screw", "zh": "黑色螺丝", "color": "black", "bbox_1000": [652,626,715,732], "center_1000": [684,679], "size_est_cm": [4.5,0.6,0.6]},
        {"id": "lightblue_cup", "zh": "浅蓝塑料杯", "color": "lightblue", "bbox_1000": [726,200,866,472], "center_1000": [796,336], "size_est_cm": [7.5,7.5,8.5]},
        {"id": "red_slot_bracket", "zh": "红色开口槽支架", "color": "red", "bbox_1000": [810,444,914,704], "center_1000": [862,574], "size_est_cm": [6,4,5]},
        {"id": "orange_hair_tie", "zh": "橙红网纹发圈", "color": "orange_red", "bbox_1000": [776,135,902,248], "center_1000": [839,191], "size_est_cm": [8,5,2.5]},
        {"id": "black_stand", "zh": "黑色支架块", "color": "black", "bbox_1000": [858,173,976,382], "center_1000": [917,278], "size_est_cm": [7,5,5]}
      ],
      "robot_arms": []
    },
    "p099": {
      "summary_zh": "桌面斜俯拍，手指放在蓝色积木右侧的黑螺丝旁，左侧蓝盒与抹布、白色方槽模具、黄色圆饼，右侧塑料杯、红色支架、发圈和黑支架。",
      "task_zh": "手指向螺丝/积木区域进行物体指示或即将抓取",
      "objects": [
        {"id": "blue_bin", "zh": "蓝色收纳盒", "color": "blue", "bbox_1000": [92,170,362,470], "center_1000": [227,320], "size_est_cm": [20,15,8]},
        {"id": "blue_cloth", "zh": "蓝色抹布", "color": "blue", "bbox_1000": [120,190,366,535], "center_1000": [243,362], "size_est_cm": [16,14,4]},
        {"id": "yellow_clay_bag", "zh": "黄色包装袋", "color": "yellow", "bbox_1000": [168,0,510,180], "center_1000": [339,90], "size_est_cm": [22,15,4]},
        {"id": "white_mold_tray", "zh": "白色方槽定位托盘", "color": "white", "bbox_1000": [21,625,209,960], "center_1000": [115,792], "size_est_cm": [10,9,2.5]},
        {"id": "yellow_puck", "zh": "黄色圆饼块", "color": "yellow", "bbox_1000": [258,676,360,846], "center_1000": [309,761], "size_est_cm": [4.2,4.2,2.0]},
        {"id": "blue_brick_4x1", "zh": "蓝色4凸点积木条", "color": "blue", "bbox_1000": [352,423,463,819], "center_1000": [408,621], "size_est_cm": [12.8,3.2,2.5]},
        {"id": "lightblue_tool_bar", "zh": "浅蓝长条带槽工具", "color": "white_blue", "bbox_1000": [414,110,480,439], "center_1000": [447,275], "size_est_cm": [15,2.6,1.2]},
        {"id": "black_screw", "zh": "黑色螺丝", "color": "black", "bbox_1000": [464,559,495,687], "center_1000": [480,623], "size_est_cm": [4.5,0.6,0.6]},
        {"id": "lightblue_cup", "zh": "浅蓝塑料杯", "color": "lightblue", "bbox_1000": [473,173,595,432], "center_1000": [534,302], "size_est_cm": [7.5,7.5,8.5]},
        {"id": "red_slot_bracket", "zh": "红色开口槽支架", "color": "red", "bbox_1000": [588,376,667,620], "center_1000": [628,498], "size_est_cm": [6,4,5]},
        {"id": "orange_hair_tie", "zh": "橙红网纹发圈", "color": "orange_red", "bbox_1000": [520,97,628,214], "center_1000": [574,155], "size_est_cm": [8,5,2.5]},
        {"id": "black_stand", "zh": "黑色支架块", "color": "black", "bbox_1000": [584,106,694,324], "center_1000": [639,215], "size_est_cm": [7,5,5]}
      ],
      "robot_arms": []
    },
    "p127": {
      "summary_zh": "手持浅蓝塑料杯举在空中展示杯底，右侧可见带红色 3D 打印相机支架和白色相机的机械臂夹爪及臂身，背景桌上有蓝盒、黄袋、衣物、红发圈和黑支架。",
      "task_zh": "向相机展示目标物体（杯子），机械臂位于右侧桌面边缘待命",
      "objects": [
        {"id": "lightblue_cup", "zh": "被举起的塑料杯", "color": "lightblue", "bbox_1000": [373,386,508,648], "center_1000": [440,517], "size_est_cm": [7.5,7.5,8.5]},
        {"id": "blue_bin", "zh": "蓝色收纳盒", "color": "blue", "bbox_1000": [128,700,326,1000], "center_1000": [227,850], "size_est_cm": [20,15,8]},
        {"id": "orange_hair_tie", "zh": "红色网纹发圈", "color": "red", "bbox_1000": [523,742,592,857], "center_1000": [557,800], "size_est_cm": [8,5,2.5]},
        {"id": "black_stand", "zh": "黑色支架块", "color": "black", "bbox_1000": [562,750,651,917], "center_1000": [606,833], "size_est_cm": [7,5,5]},
        {"id": "yellow_clay_bag", "zh": "黄色包装袋", "color": "yellow", "bbox_1000": [424,166,587,388], "center_1000": [505,277], "size_est_cm": [22,15,4]}
      ],
      "robot_arms": [
        {"label": "arm_right_wristcam", "bbox_1000": [838,425,1000,1000], "center_1000": [920,712], "has_wrist_camera": True}
      ]
    },
    "p167": {
      "summary_zh": "全景拍整个实验工位：左侧绿色防静电桌面有 2 台 AgileX PiPER 从臂（前侧带红色相机支架和白色相机悬在黄色网纹圆篮上方，后侧在黄色零件上方），中间立杆顶置白色相机，右侧木桌有另外 2 台 PiPER 臂和外接显示器、键盘。",
      "task_zh": "主从双臂遥操作实验环境展示（4 台 PiPER 臂：左侧 2 台执行臂，右侧 2 台主手）",
      "objects": [
        {"id": "monitor", "zh": "显示器", "color": "black", "bbox_1000": [492,42,660,304], "center_1000": [576,173], "size_est_cm": [55,5,33]},
        {"id": "keyboard", "zh": "键盘", "color": "black", "bbox_1000": [495,410,599,583], "center_1000": [547,496], "size_est_cm": [44,14,2]},
        {"id": "yellow_mesh_basket", "zh": "黄色网纹圆篮", "color": "yellow", "bbox_1000": [172,514,276,622], "center_1000": [224,568], "size_est_cm": [18,18,6]},
        {"id": "yellow_part_under_arm", "zh": "后方臂下黄色零件", "color": "yellow", "bbox_1000": [224,422,275,466], "center_1000": [250,444], "size_est_cm": [9,8,4]},
        {"id": "red_bracket_mat", "zh": "绿垫上的红色支架", "color": "red", "bbox_1000": [234,760,300,865], "center_1000": [267,812], "size_est_cm": [7,6,5]},
        {"id": "black_stand_mat", "zh": "绿垫左下黑支架", "color": "black", "bbox_1000": [85,810,128,925], "center_1000": [106,868], "size_est_cm": [7,5,5]},
        {"id": "vertical_pole", "zh": "黑色立杆与顶相机", "color": "black", "bbox_1000": [335,0,450,590], "center_1000": [392,295], "size_est_cm": [8,8,110]}
      ],
      "robot_arms": [
        {"label": "slave_front_left_wristcam", "bbox_1000": [170,456,466,772], "center_1000": [318,614], "has_wrist_camera": True},
        {"label": "slave_back_left", "bbox_1000": [212,168,468,490], "center_1000": [340,329], "has_wrist_camera": True},
        {"label": "master_back_right", "bbox_1000": [670,268,879,487], "center_1000": [775,378], "has_wrist_camera": False},
        {"label": "master_front_right", "bbox_1000": [622,480,969,862], "center_1000": [796,671], "has_wrist_camera": False}
      ]
    }
  }
}

for p in [r"C:\Users\tzh03\lab_modeling_work\kimi_scene_model.json",
          r"C:\Users\tzh03\Downloads\复现结果\实验室场景建模\kimi_scene_model.json"]:
    json.dump(kimi, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("saved kimi scene model")
