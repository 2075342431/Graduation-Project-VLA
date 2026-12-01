# AgriGen V0.2 农业环境与实拍

三类环境都以 YAML 生成，可以只做预览，也可以导出可搬移的 USD 目录。已有的 `modern_orchard` 继续用于复现已验收的果园基线。

实拍原图和场景包位于仿真工作站。几何校验、大田和温室的专家通行以及垄坡接触记录可在 Git 查看。[验收摘要](../docs/research/results/agrigen_v02_refined/)

| 模板 | seed 42 的作业区 | 生效配置与产物 |
| --- | --- | --- |
| `modern_orchard_refined` | 34 × 20 m，4 行 60 株，保持原棚架、滴灌和地头尺寸 | [YAML](generated/modern_orchard_refined_seed_42_final/config.yaml) · [俯视图](generated/modern_orchard_refined_seed_42_final/preview.png) · [USD](generated/modern_orchard_refined_seed_42_final/scene.usd) · [真值](generated/modern_orchard_refined_seed_42_final/metadata.json) |
| `smart_farm` | 64 × 33 m，12 条种植垄，1,063 株卷心菜，垄顶滴灌、田间道路和 5 m 地头 | [YAML](generated/smart_farm_seed_42/config.yaml) · [俯视图](generated/smart_farm_seed_42/preview.png) · [USD](generated/smart_farm_seed_42/scene.usd) · [真值](generated/smart_farm_seed_42/metadata.json) |
| `harvest_greenhouse` | 作业地块 35 × 17 m，棚体 30.8 × 12.8 m，4 条种植床，71 株带果番茄，两端 2.14 m 门洞 | [YAML](generated/harvest_greenhouse_seed_42_lit/config.yaml) · [俯视图](generated/harvest_greenhouse_seed_42_lit/preview.png) · [USD](generated/harvest_greenhouse_seed_42_lit/scene.usd) · [真值](generated/harvest_greenhouse_seed_42_lit/metadata.json) |

大田采用永久起垄体系，把种植床和轮行通道分开。温室参照拱棚的单行种植床与侧置滴灌。模板以支撑笼支撑结果番茄，中间留给小车作业，门洞和行距为本场景的工程尺寸。 [UMN 蔬菜永久种植床](https://extension.umn.edu/agriculture/specialty-crops/vegetable-farming/reducing-tillage-intensity-in-vegetable-crops) · [Penn State 拱棚栽培](https://extension.psu.edu/high-tunnel-production)

## 果园同机位前后对比

用 seed 42、同一出生点和相同的相机内外参实拍。每张并排图左为已验收版本，右为本轮版本。光照是本轮联合改动的一部分，图像只用于看整体变化。地图逐字节一致，物理障碍、基础布局 ID、停车区及任务的参考路径一致。

- [全景对比](../data/qa/agrigen_v02_refined/comparison_orchard_overview.png) · [车载原始 RGB 对比](../data/qa/agrigen_v02_refined/comparison_ranger_rgb.png)
- [棚架与树冠对比](../data/qa/agrigen_v02_refined/comparison_trellis_detail.png) · [树干及滴灌对比](../data/qa/agrigen_v02_refined/comparison_drip_detail.png)

共用地表模块输出世界坐标中的混合漫反射、粗糙度和切线空间法线。真实的草土贴图提供细节，低频色差、磨损轮迹和不规则边界打断重复，核心作业区不再生成离散尖草网格。外围排成四个农业地块，经外围农路衔接，1,288 棵视觉树用一个 PointInstancer 和一份低细节几何。核心区域继续用三份 USD prototype 共享 60 株树的网格。新树形保留原模型的碰撞代理，并单独调了树皮 UV、法线幅度和叶色。木立柱有定向木纹，镀锌外观可选。拉线直径从 20 mm 改为 4 mm。

果园车载近黑像素由 5.72% 降到 0.72%，这两张原图的近白像素占比均为 0。近黑以三个 RGB 通道都不高于 4 计，近白以三个通道都不低于 250 计。六个拍摄机位口径下，单次观测的显存从 8,114 增至 8,282 MiB，样本包从约 19 MB 增至 28 MB，五次捕获步进中位数从 99.3 增至 138.9 ms。这是含 Ranger 与多路相机的现场观测，运行条件未做专门的性能控制。 [原果园相机记录](../data/qa/agrigen_v02/final/modern_orchard_seed_42_v02/capture.json) · [新果园相机记录](../data/qa/agrigen_v02_refined/final/modern_orchard_refined_seed_42_final/capture.json)

## 大田与温室实拍

| 环境 | 整体 | 第三人称 | 车载原图 | 细节 |
| --- | --- | --- | --- | --- |
| 大田 | [大田全景](../data/qa/agrigen_v02_refined/final/smart_farm_seed_42/field_overview.png) | [车后视角](../data/qa/agrigen_v02_refined/final/smart_farm_seed_42/third_person.png) | [Ranger RGB](../data/qa/agrigen_v02_refined/final/smart_farm_seed_42/ranger_rgb.png) | [垄坡与滴灌](../data/qa/agrigen_v02_refined/final/smart_farm_seed_42/bed_detail.png) · [地头道路](../data/qa/agrigen_v02_refined/final/smart_farm_seed_42/service_road.png) |
| 温室 | [棚体外观](../data/qa/agrigen_v02_refined/final/harvest_greenhouse_seed_42_lit/greenhouse_exterior.png) | [车后视角](../data/qa/agrigen_v02_refined/final/harvest_greenhouse_seed_42_lit/third_person.png) | [Ranger RGB](../data/qa/agrigen_v02_refined/final/harvest_greenhouse_seed_42_lit/ranger_rgb.png) | [番茄与支撑笼](../data/qa/agrigen_v02_refined/final/harvest_greenhouse_seed_42_lit/tomato_detail.png) · [门口](../data/qa/agrigen_v02_refined/final/harvest_greenhouse_seed_42_lit/greenhouse_entrance.png) |

种植床上表面、两侧坡肩和底部轮廓共用同一份截面，USD 使用网格碰撞，地图按床底占地栅格化。外围树行和菜田只用于渲染。温室内用面积光近似棚膜漫射，配置 `greenhouse.diffuse_fill` 可调。棚内同机位近黑像素占比由 34.21% 降至 4.97%，车载原图可辨认番茄和种植床边缘。 [大田相机记录](../data/qa/agrigen_v02_refined/final/smart_farm_seed_42/capture.json) · [温室相机记录](../data/qa/agrigen_v02_refined/final/harvest_greenhouse_seed_42_lit/capture.json)

## 开始使用

在仓库根目录运行以下命令，将 `modern_orchard_refined` 替换为所需模板。所需依赖见 [README](README.md)。

```bash
python -m agri_scene_generator.generate_scene --list-templates
python -m agri_scene_generator.generate_scene --template modern_orchard_refined --export-config my_scene.yaml
# 修改 my_scene.yaml 后继续
python -m agri_scene_generator.generate_scene --config my_scene.yaml --seed 42 --preview-only --out agri_scene_generator/generated/my_preview
python -m agri_scene_generator.generate_scene --config my_scene.yaml --seed 42 --out agri_scene_generator/generated/my_scene
python -m agri_scene_generator.validate_scene --scene agri_scene_generator/generated/my_scene
```

| 可调范围 | 配置 |
| --- | --- |
| 通用 | `seed`、`layout`、`vegetation.plant_spacing`、`vegetation.position_jitter`、`vegetation.missing_rate`；填 `navigation: null` 可独立生成无导航场景 |
| 果园管理方式 | `surface.alley: grass\|bare\|compacted`、`surface.track_strength`、`surface.context: null` 或调整外田行距和道路；`orchard.trellis: null`、`orchard.irrigation: null` 可关闭设施，也可调整立柱间距与拉线直径 |
| 大田 | `layout.type: straight\|arc\|custom`，自定义折线可给手工通道；`beds.width`、`beds.height`、`beds.top_fraction` 和 `beds.irrigation` 管理种植床；`farm` 配置地头和道路 |
| 温室 | `greenhouse` 调整柱跨、棚高、门洞、光线；按 YAML 修改床宽、排布、灌溉和巡检通道后重新校验 |

下面是一份可直接生成的弧形大田 YAML。折线布局可沿用原 `custom_example.yaml` 的 `rows` 与手工通道字段。

```yaml
template: smart_farm
seed: 91
layout: {type: arc, center: [22, 3], radius: 8.5, start_angle_deg: 22, arc_length: 11, row_count: 3, row_spacing: 2.6}
surface: {margin: 5, context: null}
farm: {headland_depth: 3, service_road_width: 1.9}
```

通过 Isaac Sim 的 **File → Open** 打开输出目录中的 `scene.usd`。保持整个场景目录和相对资产路径。已有 Ranger 资产时可按以下命令拍摄，另两类机位配置是 `smart_farm_views.yaml` 和 `modern_orchard_views.yaml`。

```bash
/isaac-sim/python.sh -m agri_scene_generator.capture_isaac \
  --scene agri_scene_generator/generated/harvest_greenhouse_seed_42_lit \
  --views agri_scene_generator/configs/harvest_greenhouse_views.yaml \
  --pose 7 8.5 0.34 0 --out data/qa/my_capture
```

## 工程验证

- 13 项单元测试通过，含折线种植床占据图、门洞净空与原果园导航几何回归。
- 三个新模板种子 0–7 的 24 组默认布局都通过检查。实测用普通 Python 导出 YAML 并修改成裸土果园、取消滴灌和立柱、关闭导航后，预览和完整导出的真值逐字节一致。弧形大田完成 USD 和地图导出，温室整包搬移通过资源依赖检查。 [种子检查记录](../docs/research/results/agrigen_v02_refined/seed_sweep.json)
- Ranger 从温室近端门外沿中间通道驶出远端门。81.0 仿真秒，平均绝对 CTE 为 0.032 m，终点误差为 0.141 m，PhysX 障碍接触为 0。专家运行使用补光前的场景包，补光版的碰撞几何和导航任务一致。 [温室轨迹与评分](../docs/research/results/agrigen_v02_refined/greenhouse_navigation.json)
- Ranger 在大田的 51 m 作业道上完成沿行。105.7 仿真秒，平均绝对 CTE 为 0.039 m，终点误差为 0.106 m，PhysX 障碍接触为 0。随后单独驶向第一条垄坡，接触计数从 0 增至 1。沿行期间该车的水平雷达没有返回有效最小距离。 [大田轨迹与评分](../docs/research/results/agrigen_v02_refined/field_navigation.json) · [垄坡碰撞记录](../docs/research/results/agrigen_v02_refined/bed_contact_probe.json)

复现穿棚时在两个终端启动以下命令，可将生成目录替换为自己的场景。

```bash
SCENE=agri_scene_generator/generated/harvest_greenhouse_seed_42_lit
ROS_DOMAIN_ID=143 scripts/step2_run.sh --robot ranger --headless --duration 165 --scene-dir "$SCENE"

# 第二个终端
SCENE=agri_scene_generator/generated/harvest_greenhouse_seed_42_lit
ROS_DOMAIN_ID=143 scripts/collect_episodes.sh --expert centerline --speed 0.43 --fps 3 \
  --tasks "$SCENE/tasks.json" --task-name greenhouse_transit --out data/qa/my_greenhouse_navigation
```

大田复现采用 `smart_farm_seed_42` 场景，两个终端使用 `ROS_DOMAIN_ID=144`，桥接的 `--duration` 为 170，专家选 `--task-name lane_01_follow --speed 0.52`。

残留的视觉限制包括果园三种树形共享同一结果期网格，远处低细节苹果树的剪影仍会重复，大田卷心菜近景能看出模型叶边风格。检查原苹果果实网格时，对 251 个去重并筛选的连通部分测得轴向包围盒中位数约为 2.2 × 2.5 × 4.6 cm。该尺寸仍来自原资产的窄冠缩放，尚未做独立果实标定。温室的棚膜使用通用 USD 材质和面积光近似，尚未做真实透射率或棚内照度标定。 [资产许可与尺寸](assets/LICENSES.md)
