# AGENTS.md

本文件是本仓库的固定约定，Agent 每次开工先读。

## 桥接默认开 WebRTC 实时流

- **按需启动，不常驻**：用户没要画面、不调试时不要主动起桥接；进程退出或被 kill 后不要自动重启，等用户说要用再起。
- 启动 Isaac 桥接时**默认带 `--livestream 2`**，不要留 headless 给用户看状态：
  ```bash
  scripts/step2_run.sh --robot ranger --livestream 2 --kit_args \
    "--/app/window/width=1280 --/app/window/height=720 \
     --/exts/omni.kit.livestream.app/primaryStream/publicIp=100.88.183.0"
  ```
  （`--robot nova_carter` 用于仓库场景；`publicIp` 用宿主机 Tailscale IP，局域网直连可省略。）
- headless 只用于批量评测/自动跑图这类无人看画面的场景；**评测或调试结束后切回 livestream**，
  让用户随时能连上看到画面。
- 客户端连接：Server = 宿主机 IP（**不带端口**），Signal 49100，Stream 47998，
  分辨率 **1280×720**，必须与服务端 `--/app/window/width/height` 一致（1920×1080 实测起流失败）。
- 验证起流：Kit 日志出现 `Started primary stream server on signal port 49100 and stream port 47998`；
  客户端连上后 `NVENC ... SUCCESS`（黑屏时见 README 的 NVENC 多卡容器修复）。
- 重启桥接会重置机器人到出生点：Nav2 在跑时用 `scripts/amcl_reinit.sh` 重发 `/initialpose`。

### 流里必须能看见车（跟车相机）

- 流编码的是**应用窗口视口**，默认相机不对着机器人。桥接检测到 `omni.kit.livestream.app` 启用时，
  会建 `/World/StreamCam` 并把视口切过去，主循环每帧把它放在车后 3 m、高 1.4 m 看向车。
  日志出现 `[bridge] stream follow camera -> /World/StreamCam` 即生效。
- 客户端连入 20–30 s 后 Kit 可能再建一个 210×114 的 `omni.ui.scene.Widget` 窗口；headless
  容器里 GLFW 初始化失败，若同时在流窗口里点击/拖拽，可能把主循环卡死（日志停在最后一个
  `[NNN.00s]`，`/clock /odom` 停发）。看流时先不要点/拖窗口；真卡死就重启桥接（车回出生点）。

## 控制车

- 最快手动开：任意同网络 ROS 环境（如宿主机 nav2-x11 容器）：
  `ros2 topic pub -r 10 /cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.3}}"`，Ctrl-C 停车
  （桥接 0.5 s 仿真时间无指令自动停车）。转向加 `angular: {z: 0.5}`。
- 导航：nav2-x11 里起 `bringup_launch.py`（果园用 `maps/orchard.yaml` +
  `configs/nav2/nav2_orchard.yaml`），RViz 里点目标或用 action send_goal。
- 自动绕树：Isaac 容器内 `scripts/map_drive.sh --route orchard`。

## 其他

- 常用命令与排错见 `docs/操作指令手册.md`。
- 文档用中文；版本变更记入 `env/versions.txt`；不做破坏性操作，数据留在本机。
