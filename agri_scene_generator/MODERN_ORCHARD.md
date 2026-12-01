# AgriGen V0.2 现代平地果园验收

实拍原图、完整回放和生成场景链接指向仿真工作站的本机归档。Git 提供[导航、触碰和种子校验摘要](../docs/research/results/agrigen_v02/)及下文复现命令。

`modern_orchard` 是可修改 YAML 的独立模板。种子 42 的标杆场景面积为 34 × 20 m，含 4 行共 60 株苹果树、3 条作业通道、两端各 6 m 的地头、20 根棚架立柱、12 道拉线和 4 条滴灌管。它沿用 V0.1 的布局、资产注册、地图和任务接口。

## 布局依据

以矮砧密植苹果园的窄冠果墙为参照。树下保留 1.2 m 宽的裸土带，行间铺草并保留轮迹，两端留出地头。每行由立柱和三道拉线支撑，滴灌沿根区布设。Penn State 的参考体系行距为 11–12 英尺，株距为 3–4 英尺。标杆采用 4.5 m 行距与 1.5 m 株距，给小车侧向停靠留出净空。这组尺寸是本项目的仿真配置。 [Penn State 果园栽培设计](https://extension.psu.edu/the-apple-orchard-system-blueprint) · [Utah State 果园地面管理](https://extension.usu.edu/productionhort/files/Alternative-Orchard-Floor-Management-Strategies.pdf#page=1)

作业区为平地。近处以土壤、草地和压实车辙混合贴图表现，场外增加邻地、延续树行和远处防护树带。树干与棚架柱有碰撞体，导航净空也计入树冠低处的代理半径。架线、贴地滴灌、场外地表和外围植被只参与渲染。拉线和滴灌的坐标与尺寸也写入真值，便于检查设施位置。默认最下方拉线中心高度为 1.276 m。

## Isaac Sim 实拍

所有图片来自本机 Isaac Sim 6.0.1。Ranger 原图为 640 × 360，其他固定机位为 1280 × 720。晴天与阴天使用同一份布局、种子、机器人位姿和机位。

| 机位 | 晴天 | 阴天 |
| --- | --- | --- |
| 整体 | [果园全景](../data/qa/agrigen_v02/final/modern_orchard_seed_42_v02/orchard_overview.png) | [果园全景](../data/qa/agrigen_v02/final/modern_orchard_overcast_seed_42_v02/orchard_overview.png) |
| 第三人称 | [车后视角](../data/qa/agrigen_v02/final/modern_orchard_seed_42_v02/third_person.png) | [车后视角](../data/qa/agrigen_v02/final/modern_orchard_overcast_seed_42_v02/third_person.png) |
| Ranger 原始 RGB | [车载原图](../data/qa/agrigen_v02/final/modern_orchard_seed_42_v02/ranger_rgb.png) | [车载原图](../data/qa/agrigen_v02/final/modern_orchard_overcast_seed_42_v02/ranger_rgb.png) |
| 设施近景 | [树冠与棚架](../data/qa/agrigen_v02/final/modern_orchard_seed_42_v02/trellis_detail.png) · [树干与滴灌](../data/qa/agrigen_v02/final/modern_orchard_seed_42_v02/drip_detail.png) | [树冠与棚架](../data/qa/agrigen_v02/final/modern_orchard_overcast_seed_42_v02/trellis_detail.png) · [树干与滴灌](../data/qa/agrigen_v02/final/modern_orchard_overcast_seed_42_v02/drip_detail.png) |
| 地头 | [地头转弯区域](../data/qa/agrigen_v02/final/modern_orchard_seed_42_v02/headland.png) | [地头转弯区域](../data/qa/agrigen_v02/final/modern_orchard_overcast_seed_42_v02/headland.png) |

[相机记录](../data/qa/agrigen_v02/final/modern_orchard_seed_42_v02/capture.json) · [俯视预览](generated/modern_orchard_seed_42_v02/preview.png) · [生效 YAML](generated/modern_orchard_seed_42_v02/config.yaml) · [USD](generated/modern_orchard_seed_42_v02/scene.usd) · [真值](generated/modern_orchard_seed_42_v02/metadata.json) · [导航任务](generated/modern_orchard_seed_42_v02/tasks.json) · [占据地图](generated/modern_orchard_seed_42_v02/map.yaml)

固定车载机位的晴天画面树冠阴影较深，近黑像素占 5.72%，阴天为 0.99%。两张车载图的近白像素均为 0。近黑以 RGB 三通道均不高于 4 计，近白以三通道均不低于 250 计。晴天和阴天的植株实例、障碍物、导航真值及相机参数已核对一致。全景里仍能看到远处树带的重复树形。 [阴天相机记录](../data/qa/agrigen_v02/final/modern_orchard_overcast_seed_42_v02/capture.json)

## 生成与加载

在仓库根目录执行。一般用户可用 `python` 与 [requirements.txt](requirements.txt) 中的依赖。模板源文件见 [modern_orchard.yaml](configs/modern_orchard.yaml)。

```bash
python -m agri_scene_generator.generate_scene --list-templates
python -m agri_scene_generator.generate_scene --template modern_orchard \
  --seed 42 --export-config my_orchard.yaml
python -m agri_scene_generator.generate_scene --config my_orchard.yaml --preview-only \
  --out agri_scene_generator/generated/my_orchard_preview
python -m agri_scene_generator.generate_scene --config my_orchard.yaml \
  --out agri_scene_generator/generated/my_orchard
python -m agri_scene_generator.validate_scene --scene agri_scene_generator/generated/my_orchard
```

导出 YAML 后可修改 `layout.row_count`、`layout.row_spacing`、`vegetation.plant_spacing` 和 `orchard.headland_depth`。以 `navigation: null` 关闭导航。可以将 `orchard.trellis` 或 `orchard.irrigation` 设为 `null` 省略对应设施。改变排距和地头尺寸后，预览和校验会指出越界或净空冲突。搬移时复制整个生成目录。

在 Isaac Sim 选择 **File → Open** 并打开生成目录的 `scene.usd`。有 Ranger 资源时，可以相同视角批量拍摄。将场景路径换成阴天场景即可拍摄配对图。

```bash
/isaac-sim/python.sh -m agri_scene_generator.capture_isaac \
  --scene agri_scene_generator/generated/my_orchard \
  --views agri_scene_generator/configs/modern_orchard_views.yaml \
  --out data/qa/my_orchard_capture
```

```bash
ROS_DOMAIN_ID=142 scripts/step2_run.sh --robot ranger --headless --duration 285 \
  --scene-dir agri_scene_generator/generated/modern_orchard_seed_42_v02

# 第二个终端
ROS_DOMAIN_ID=142 scripts/collect_episodes.sh --expert centerline --speed 0.38 --fps 5 \
  --tasks agri_scene_generator/generated/modern_orchard_seed_42_v02/tasks.json \
  --task-name lane_01_follow --task-name lane_01_stop_left_03 \
  --task-name lane_01_stop_right_03 --task-name lane_01_to_lane_02_headland \
  --out data/qa/my_orchard_navigation
```

## 验证记录

| Ranger 中心线专家 | 结果 | 终点误差 | 平均绝对横向偏差 | PhysX 障碍物接触 |
| --- | --- | ---: | ---: | --- |
| 第一通道沿行 | 通过 | 0.166 m | 0.040 m | 0 |
| 左侧第三株停车 | 通过 | 0.168 m | 0.050 m | 0 |
| 右侧第三株停车 | 通过 | 0.164 m | 0.022 m | 0 |
| 地头转入第二通道 | 通过 | 0.161 m | 0.083 m | 0 |

换行轨迹在东侧地头沿半径 2.25 m 的参考弧驶入邻道。左右停车分别停在 `row_02_plant_003` 和 `row_01_plant_003`。主动驶向第一根端柱时，PhysX 接触计数由 0 增至 1。录制后仅更新了远景渲染，植株、物理地面、设施和所有障碍体保持一致，任务文件及地图逐字节一致。 [导航记录与轨迹索引](../data/qa/agrigen_v02/navigation/summary.json) · [立柱触碰记录](../data/qa/agrigen_v02/trellis_contact_probe.json)

种子 0–31 全部通过模板默认参数下的几何与导航净空校验。普通 Python 下将模板改为 3 行、1.6 m 株距并关闭导航后，成功得到 42 株的场景，预览和完整导出的布局真值逐字节一致。整包搬移通过资源闭包校验，四种 V0.1 场景继续通过校验。 [种子校验记录](../data/qa/agrigen_v02/seed_sweep.json)

用不同 Python 环境复现同一份 seed 42 配置时，USD、资产、地图、任务和布局真值逐文件一致。Matplotlib 生成的预览 PNG 字节随 Python 环境变化。

## 资产与人工验收

`apple_round` 与 `apple_narrow` 均来自 tevy 的 CC0 结果期苹果树。窄冠在同一可复用网格上改变树形比例。土壤、草地和两套 HDRI 来自 Poly Haven 的 CC0 资产。棚架、滴灌、草叶网格和混合地表由生成器制作。 [资产许可和尺寸](assets/LICENSES.md)

最终晴天场景包约 19 MB，60 株作业区苹果树共享两个 USD prototype。拍摄时晴天场景新开 Kit 进程的显存采样为 8,114 MiB，采样包含 Ranger 和六路相机渲染。 [拍摄记录](../data/qa/agrigen_v02/final/modern_orchard_seed_42_v02/capture.json)

果园的人工视觉验收仍待完成。接受这一标杆后再扩展大田的自然截面田垄和设施农业温室。
