# AgriGen V0.1 场景使用与视觉验收

原始截图及生成场景链接指向仿真工作站归档。代表性判分与接触记录可在 Git 查看。[工程验收摘要](../docs/research/results/agrigen_v01/)

Isaac Sim 6.0.1 在本机 RTX 5090 离屏拍摄。第三人称为 1280×720。车载图为 640×360 原始 RGB PNG，使用仓库 Ranger 相机的安装位置和光学参数。每张图的机器人位姿、相机参数及场景 ID 保存在同目录 `capture.json`。截图均由已生成的 USD 和本机 Ranger USD 渲染。

## 四个初版场景

以下是初版 USD 的实际配置与截图。初版两套环境贴图有竖直地平线，留作排查记录。新导出的场景恢复了水平地平线。

| 场景 | 生效 YAML | 俯视布局 | 第三人称 | Ranger RGB | USD |
| --- | --- | --- | --- | --- | --- |
| 苹果果园 | [config.yaml](generated/apple_orchard_seed_42/config.yaml) | [预览](generated/apple_orchard_seed_42/preview.png) | [截图](../data/qa/agrigen_visual/debug/apple_orchard_seed_42/third_person.png) | [原图](../data/qa/agrigen_visual/debug/apple_orchard_seed_42/ranger_rgb.png) | [scene.usd](generated/apple_orchard_seed_42/scene.usd) |
| 卷心菜田 | [config.yaml](generated/cabbage_field_seed_42/config.yaml) | [预览](generated/cabbage_field_seed_42/preview.png) | [截图](../data/qa/agrigen_visual/debug/cabbage_field_seed_42/third_person.png) | [原图](../data/qa/agrigen_visual/debug/cabbage_field_seed_42/ranger_rgb.png) | [scene.usd](generated/cabbage_field_seed_42/scene.usd) |
| 弧形作物行 | [config.yaml](generated/curved_crop_rows_seed_42/config.yaml) | [预览](generated/curved_crop_rows_seed_42/preview.png) | [截图](../data/qa/agrigen_visual/debug/curved_crop_rows_seed_42/third_person.png) | [原图](../data/qa/agrigen_visual/debug/curved_crop_rows_seed_42/ranger_rgb.png) | [scene.usd](generated/curved_crop_rows_seed_42/scene.usd) |
| 手写 YAML | [config.yaml](generated/custom_example_seed_42/config.yaml) | [预览](generated/custom_example_seed_42/preview.png) | [截图](../data/qa/agrigen_visual/debug/custom_example_seed_42/third_person.png) | [原图](../data/qa/agrigen_visual/debug/custom_example_seed_42/ranger_rgb.png) | [scene.usd](generated/custom_example_seed_42/scene.usd) |

## 新资产与同视角对比

每张并排图的左侧为程序化植被，右侧为新资产。两侧均使用修正后的同一套 HDRI。逐场景检查了种子、植物 ID、位置、朝向、实例缩放、机器人位姿和相机参数，全部相同。碰撞代理、导航中心线、停车区、任务和地图字节也一致。植株的视觉包围盒随新网格重新量测。

| 场景 | 视觉版 YAML | 视觉版俯视布局 | 第三人称对比 | 车载 RGB 对比 | 视觉版 USD |
| --- | --- | --- | --- | --- | --- |
| 苹果果园 | [config.yaml](generated/visual_acceptance/visual/apple_orchard_seed_42/config.yaml) | [预览](generated/visual_acceptance/visual/apple_orchard_seed_42/preview.png) | [并排图](../data/qa/agrigen_visual/comparisons/apple_orchard_seed_42/third_person_ab.png) | [并排图](../data/qa/agrigen_visual/comparisons/apple_orchard_seed_42/ranger_rgb_ab.png) | [scene.usd](generated/visual_acceptance/visual/apple_orchard_seed_42/scene.usd) |
| 卷心菜田 | [config.yaml](generated/visual_acceptance/visual/cabbage_field_seed_42/config.yaml) | [预览](generated/visual_acceptance/visual/cabbage_field_seed_42/preview.png) | [并排图](../data/qa/agrigen_visual/comparisons/cabbage_field_seed_42/third_person_ab.png) | [并排图](../data/qa/agrigen_visual/comparisons/cabbage_field_seed_42/ranger_rgb_ab.png) | [scene.usd](generated/visual_acceptance/visual/cabbage_field_seed_42/scene.usd) |
| 弧形作物行 | [config.yaml](generated/visual_acceptance/visual/curved_crop_rows_seed_42/config.yaml) | [预览](generated/visual_acceptance/visual/curved_crop_rows_seed_42/preview.png) | [并排图](../data/qa/agrigen_visual/comparisons/curved_crop_rows_seed_42/third_person_ab.png) | [并排图](../data/qa/agrigen_visual/comparisons/curved_crop_rows_seed_42/ranger_rgb_ab.png) | [scene.usd](generated/visual_acceptance/visual/curved_crop_rows_seed_42/scene.usd) |
| 手写 YAML | [config.yaml](generated/visual_acceptance/visual/custom_example_seed_42/config.yaml) | [预览](generated/visual_acceptance/visual/custom_example_seed_42/preview.png) | [并排图](../data/qa/agrigen_visual/comparisons/custom_example_seed_42/third_person_ab.png) | [并排图](../data/qa/agrigen_visual/comparisons/custom_example_seed_42/ranger_rgb_ab.png) | [scene.usd](generated/visual_acceptance/visual/custom_example_seed_42/scene.usd) |

各场景的视觉版原图单独保存在对应目录。 [苹果果园](../data/qa/agrigen_visual/visual/apple_orchard_seed_42/ranger_rgb.png) · [卷心菜田](../data/qa/agrigen_visual/visual/cabbage_field_seed_42/ranger_rgb.png) · [弧形作物行](../data/qa/agrigen_visual/visual/curved_crop_rows_seed_42/ranger_rgb.png) · [手写 YAML](../data/qa/agrigen_visual/visual/custom_example_seed_42/ranger_rgb.png)

苹果树在车载画面可看到红果、花簇、树皮和枝干之间的空隙。新卷心菜能辨认球形菜心、包叶和叶脉，实测地上高度为 0.239 m。卷心菜当前有一个基模，行内的外观变化来自偏转、尺度和布局。苹果对比场景显式混合结实期和花期来检查两款模型，默认果园选结实期单一物候。有限地块的边界以及种植垄的直角在第三人称依然明显。 [尺寸与材质记录](assets/LICENSES.md)

## 光照和资源

分别对同一果园、同一卷心菜田切换光照，其他设置保持一致。下表为车载原图中的亮度与像素比例。近黑指 R、G、B 均不高于 4，近白指三通道均不低于 250。

| 场景 | 光照 | 平均亮度 / 255 | 近黑 | 近白 |
| --- | --- | ---: | ---: | ---: |
| 苹果果园 | daylight | 68.8 | 2.44% | 0.00% |
| 苹果果园 | overcast | 88.5 | 0.37% | 0.00% |
| 卷心菜田 | daylight | 133.4 | 0.00% | 0.00% |
| 卷心菜田 | overcast | 141.6 | 0.00% | 0.00% |

四张光照对比原图中可辨认植株和道路，晴天的近黑像素主要集中在苹果树冠暗部。受测视角未观察到全黑、全局过曝或纹理缺失。阴天的树下和垄面更亮，边界过渡主要受有限地块形状影响。 [果园光照对比](../data/qa/agrigen_visual/comparisons/apple_orchard_ranger_rgb_lighting.png) · [卷心菜田光照对比](../data/qa/agrigen_visual/comparisons/cabbage_field_ranger_rgb_lighting.png)

同一资产变体的所有植株共享 USD prototype。下表的配对数据来自程序化版和视觉版的独立批次，耗时为预热后渲染两台相机并取数的 5 次中位数。显存含整个 Isaac 渲染进程及批次缓存。

| 场景 | 植株 / 共享 prototype | 包大小 debug → visual | 取图耗时 debug → visual | 进程显存 debug → visual |
| --- | ---: | ---: | ---: | ---: |
| 苹果果园 | 32 / 2 | 3.09 → 12.07 MB | 47.0 → 53.7 ms | 6158 → 6450 MiB |
| 卷心菜田 | 130 / 1 | 2.88 → 9.41 MB | 50.2 → 47.2 ms | 6552 → 6820 MiB |
| 弧形作物行 | 99 / 1 | 3.07 → 9.61 MB | 47.4 → 47.6 ms | 6552 → 6708 MiB |
| 手写 YAML | 84 / 1 | 2.93 → 9.47 MB | 47.2 → 48.0 ms | 6568 → 6708 MiB |

[原始统计和配对校验](../data/qa/agrigen_visual/comparison_checks.json)

## 复现生成与加载

在仓库根目录运行。程序化对比通过 `--asset-profile debug` 选择，成熟期与花期同时出现是果园配对所用的显式覆盖。将 `agrigen_dest` 指向新目录可保留原来结果。

```bash
python -m pip install -r agri_scene_generator/requirements.txt
agrigen_dest=agri_scene_generator/generated/visual_repro
mkdir -p "$agrigen_dest"
cat > "$agrigen_dest/apple_ab.yaml" <<'YAML'
template: apple_orchard
vegetation:
  variants: [apple_round, apple_upright]
YAML

for profile in debug visual; do
  python -m agri_scene_generator.generate_scene --config "$agrigen_dest/apple_ab.yaml" \
    --asset-profile "$profile" --seed 42 --out "$agrigen_dest/$profile/apple_orchard_seed_42"
  python -m agri_scene_generator.generate_scene --template cabbage_field \
    --asset-profile "$profile" --seed 42 --out "$agrigen_dest/$profile/cabbage_field_seed_42"
  python -m agri_scene_generator.generate_scene --template curved_crop_rows \
    --asset-profile "$profile" --seed 42 --out "$agrigen_dest/$profile/curved_crop_rows_seed_42"
  python -m agri_scene_generator.generate_scene --config agri_scene_generator/configs/custom_example.yaml \
    --asset-profile "$profile" --seed 42 --out "$agrigen_dest/$profile/custom_example_seed_42"
  for scene in "$agrigen_dest/$profile/"*; do
    python -m agri_scene_generator.validate_scene --scene "$scene"
  done
  /isaac-sim/python.sh -m agri_scene_generator.capture_isaac \
    --scene "$agrigen_dest/$profile/apple_orchard_seed_42" \
    --scene "$agrigen_dest/$profile/cabbage_field_seed_42" \
    --scene "$agrigen_dest/$profile/curved_crop_rows_seed_42" \
    --scene "$agrigen_dest/$profile/custom_example_seed_42" \
    --out "data/qa/visual_repro/$profile" \
    --ranger-usd assets/orchard/orchard_package_20261028_101939/robot_assets/ranger_mini_mobile/ranger_mini/ranger_mini.usda
done
```

要重新打开最上方四个初版 USD，将命令的 `--scene` 指向 `agri_scene_generator/generated/` 内的初版目录。在 Isaac Sim 界面也可以直接打开各目录中的 `scene.usd`。

## 独立使用检查

- 在普通 Python 中使用 README 的流程选择卷心菜模板，导出 YAML，将垄数改为 4、长度改为 14.4 m、通道净宽改为 1.75 m、种子改为 137，再预览、生成和校验。预览在无 OpenUSD 的环境运行，其真值与完整导出逐字节相同。含 97 株的完整场景已在 Isaac 加载。 [生效 YAML](generated/visual_acceptance/workflow/cabbage_edit/config.yaml) · [预览](generated/visual_acceptance/workflow/cabbage_edit_preview/preview.png) · [截图](../data/qa/agrigen_visual/workflow/capture/cabbage_edit/third_person.png)
- 用独立手写 YAML 生成了三条各含六个坐标点的折线，共 86 株，省略导航字段。生成了预览和 USD，未生成地图和任务。在 Isaac 以显式位姿加载并拍摄。 [手写 YAML](../data/qa/agrigen_visual/workflow/custom_no_navigation.yaml) · [预览](generated/visual_acceptance/workflow/custom_no_navigation/preview.png) · [截图](../data/qa/agrigen_visual/workflow/capture/custom_no_navigation/third_person.png)
- 对三个预设、手写示例和整株距垄长的两个边界情况分别检查 seed 0–31，共 192 次，几何与通行校验均通过。整株距垄长时把沿行抖动限制在垄内，旋转垄端点使用浮点容差判定。独立生成与种子检查在普通 Python 中完成。 [种子记录](../data/qa/agrigen_visual/workflow/seed_sweep.json)

本次结果覆盖静态渲染、配置、资源打包和几何一致性。初版专家闭环、VLA 输入隔离回放及旧 checkpoint 提前停车的记录存于原归档。三款 Sketchfab 备选的下载仍需登录。第三人称可见的地块边界、垄肩外观和下一款卷心菜变体可在签收时重点复核。 [初版闭环汇总](../data/qa/agrigen_v01/summary.json) · [输入隔离回放](../data/qa/agrigen_v01/vla_replay.json) · [旧 checkpoint 记录](../data/qa/agrigen_v01/vla_checkpoint_smoke.json) · [人工下载清单](assets/LICENSES.md#需人工下载的备选资产)
