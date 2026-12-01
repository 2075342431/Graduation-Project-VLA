# AgriGen 农业场景生成器

AgriGen 从 YAML 生成可独立搬移的农业场景。俯视图、植株姿态、碰撞体和导航地图使用同一份布局。实例化、配置、预览和导出均可在普通 Python 环境中运行。

V0.2 的 `modern_orchard` 模板提供密植苹果树行、草带、树下裸土、地头、棚架和滴灌。实拍、配置、USD 与 Ranger 换行验证见[现代平地果园验收](MODERN_ORCHARD.md)。

典型农业环境还可选 `modern_orchard_refined`、`smart_farm` 和 `harvest_greenhouse`。三类场景的实拍、果园前后对比、配置项和生成命令见[农业环境 V0.2](ENVIRONMENTS_V02.md)。

## 生成与校验

在仓库根目录运行。使用 Python 3.10 或更高版本，或在仿真机上用 `/isaac-sim/python.sh` 代替 `python`。离线预览只需 PyYAML 和 Matplotlib。

```bash
python -m pip install -r agri_scene_generator/requirements.txt
python -m agri_scene_generator.generate_scene --list-templates
python -m agri_scene_generator.generate_scene --template cabbage_field --export-config my_field.yaml
```

打开 `my_field.yaml`，把 `layout.row_count` 改为 4、`layout.length` 改为 14.4、`layout.aisle_width` 改为 1.75，把 `seed` 改为 137 后保存。以下命令先写入预览，再从同一份 YAML 导出完整场景。

```bash
python -m agri_scene_generator.generate_scene --config my_field.yaml --preview-only \
  --out agri_scene_generator/generated/my_field_preview
python -m agri_scene_generator.generate_scene --config my_field.yaml \
  --out agri_scene_generator/generated/my_field
python -m agri_scene_generator.validate_scene --scene agri_scene_generator/generated/my_field
```

查看预览目录下的 `preview.png`。坐标冲突会画在图上并让命令返回非零退出码。完整场景包含 `scene.usd`、实际生效的 `config.yaml`、`metadata.json` 和所需资产。导航校验通过后另有 `map.yaml`、`map.pgm` 和 `tasks.json`。搬移时复制完整目录。输出路径已占用时可通过 `--out` 选择新目录。

可以用 `--template apple_orchard`、`--template curved_crop_rows` 或 `--config agri_scene_generator/configs/custom_example.yaml` 生成其他场景。配置优先级为模板、用户 YAML、显式 CLI 参数。手写独立 YAML 可以省略 `navigation`，从模板关闭导航时填 `navigation: null`。

## 在 Isaac Sim 加载

在 Isaac Sim 使用 **File → Open** 打开输出目录下的 `scene.usd`。如果需要固定的 Ranger 第三人称和车载原始 RGB，保留 Ranger USD 及其相对 payload，再运行以下命令。脚本读取导航出生点，生成 `third_person.png`、`ranger_rgb.png` 和记录相机参数的 `capture.json`。

```bash
/isaac-sim/python.sh -m agri_scene_generator.capture_isaac \
  --scene agri_scene_generator/generated/my_field \
  --out data/qa/my_field_capture \
  --ranger-usd assets/orchard/orchard_package_20261028_101939/robot_assets/ranger_mini_mobile/ranger_mini/ranger_mini.usda
```

车载 PNG 是按仓库相机外参和内参拍摄的 640×360 RGB，无导航时可用 `--pose X Y Z YAW_RAD` 手动指定拍摄位姿。使用 `--views` 可指定额外机位，见[果园机位配置](configs/modern_orchard_views.yaml)。交互查看和导航使用下方桥接入口。四种初版布局的实际生效 YAML、俯视图和同视角 Isaac 画面见[视觉验收报告](VISUAL_ACCEPTANCE.md)。

## 布局和任务

| 字段 | 定义 |
| --- | --- |
| `layout.type: straight` | 从 `origin` 沿 `heading_deg` 生成平行行。正行距在行驶方向左侧累加。指定 `row_spacing` 或指定 `ridge_width` 与 `aisle_width` 来计算行距。 |
| `layout.type: arc` | `arc_length` 是最内侧行的实际弧长。所有同心行跨相同圆心角，外侧行的弧相应更长。 |
| `layout.type: custom` | 每个 `rows` 元素包含唯一 `id` 和有序 `points`。 |
| `vegetation` | `crop_type` 选择物种，`variants` 可限定变体。沿实际弧长采样。给定 `plants_per_row` 时，按株距居中放置。缺株发生后，植株 ID 保留原槽位。 |
| `navigation` | 规则行可用 `auto`，手写行提供 `manual` 和有向 `lanes`。果园预设启用停车。中心线和停靠区按车身半径、余量及植物低垂部分检查净空。 |

场景使用右手米制坐标，地块左下为原点，Z 向上。停车任务按该通道的行驶方向和实际经过的植株编号。不同指令可共享出生点。任务用 ID 引用中心线、植物以及停靠区，停靠半径、持续时间和速度阈值由该停靠区统一提供。

## 资产

默认 `visual` 使用公开授权的苹果树和绿卷心菜 USD。果园默认选结实期树，花期可设 `vegetation.variants: [apple_upright]`。用 `--asset-profile debug` 选择程序化模型，或在 YAML 写 `asset_profile: debug`。旧的初版输出保留在原路径，新生成使用新的 `--out`。许可证、源文件、尺寸、转换步骤及尚需登录的备选见[资产清单](assets/LICENSES.md)。

自有资产可通过 `--registry /path/to/registry.yaml` 选取。注册表保存米制 Z-up USD、可选根 `prim` 和贴图资源清单 `resources`。这些路径相对注册表，生成时会复制到场景目录并校验依赖。安装位置、碰撞代理和视觉包围盒分开登记，便于比较外观与可通行性。自定义注册表生成的配置标为 `asset_profile: custom`，再次生成时需传回相应的 `--registry`。

## 果园闭环

加载场景前准备好 Ranger USD 和它的相对 payload。查看画面时按仓库的 WebRTC 约定启动，以下批量试跑命令使用独立 ROS 域。

```bash
ROS_DOMAIN_ID=95 scripts/step2_run.sh --robot ranger --headless --duration 240 \
  --scene-dir agri_scene_generator/generated/apple_orchard_seed_42 \
  --ranger-usd /path/to/ranger_mini.usda

ROS_DOMAIN_ID=95 scripts/collect_episodes.sh --expert centerline \
  --tasks agri_scene_generator/generated/apple_orchard_seed_42/tasks.json \
  --task-name lane_01_follow --task-name lane_01_stop_left_02 \
  --task-name lane_01_stop_right_02 --speed 0.38 --out data/qa/agrigen
```

可将同一任务文件交给 `scripts/eval_vla.sh --tasks`。AgriGen 评测仅发布给策略的语言指令，并用场景真值评分。停车要求在指定区域内持续低速至少 1 秒。评分单独记录雷达近距和 PhysX 车体与植被或种植垄接触。主实验用 `scripts/vla_policy_qwen.sh --agri-observations --ckpt ...` 启动策略。

## 实验清单

正式训练使用 `scripts/train_vla_qwen.py --experiment-manifest`。清单是 JSON，相对路径以清单所在目录为基准。每个 `scenes` 项填写 `split`、场景目录内的 `metadata` 路径和 `episodes` 数组。划分名称为 `train`、`validation`、`test_id`、`test_ood_layout`、`test_ood_light`、`test_ood_crop`。顶层填 `schema_version: 1`。设置 `protocol: agrigen-v0.1` 时还检查 30／6／6／6／6／6 的场景数。清单校验覆盖基础布局跨集合重复、episode 归属、任务追溯、Test-ID 光照配对及未见物种。先确认资产和果园闭环，再固定正式场景和数据清单。

## 初版工程验收

四个 seed 42 场景均通过离线校验并在 Isaac Sim 6.0.1 加载。苹果果园 seed 43 的离线预览与完整导出生成了逐字节一致的布局真值。seed 42 果园三条 Ranger 专家轨迹共记录 478 帧 RGB，连同里程计、控制、雷达和评分保存在仓库本机的 `data/qa/agrigen_v01/`。[判分与接触探针摘要](../docs/research/results/agrigen_v01/)

| 专家任务 | 距目标误差 | 平均绝对 CTE | PhysX 障碍物接触 |
| --- | ---: | ---: | --- |
| 沿行 | 0.155 m | 0.041 m | 无 |
| 左侧第二株停车 | 0.164 m | 0.048 m | 无 |
| 右侧第二株停车 | 0.162 m | 0.025 m | 无 |

两条停车任务使用同一出发点，实际停靠对象分别是 `row_02_plant_002` 和 `row_01_plant_002`。主动触树时，PhysX 接触计数由 0 增至 1。用右侧停车轨迹回放左侧任务时，评分识别了停错对象。

使用本机果园 checkpoint 回放一帧 RGB、同一语言指令和车速时，将评分侧停靠区中心平移 5 m 并减半半径，预测路点与停止概率的变化均为 0。该 checkpoint 的单条 VLA 闭环冒烟提前停车，最终距目标 4.39 m，任务失败。表中的三条成功记录均来自中心线专家。
