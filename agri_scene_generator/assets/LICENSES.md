# AgriGen 植物资产许可与转换

## 已下载、转换并入库

默认 `visual` 使用结实期苹果树和有包叶的绿卷心菜。花期苹果树可通过 `vegetation.variants: [apple_upright]` 单独选择。两个苹果变体代表不同物候，按季节生成时选同一变体。

| 注册 ID | 发布者与模型 | 许可 | 源文件 |
| --- | --- | --- | --- |
| `apple_round` | [tevy · Apple Tree](https://tevy.dev/models/apple-tree) | CC0 1.0 | [固定版本 v1 LOD1 GLB](https://tevy.dev/models/apple-tree/v1/lod1.glb) |
| `apple_far` | tevy · Apple Tree，远景派生 | CC0 1.0 | [转换记录](plants/tevy_apple_far/conversion.json) |
| `apple_narrow` | tevy · Apple Tree，由 AgriGen 派生窄冠 | CC0 1.0 | [相对引用和尺寸变换](plants/tevy_apple/narrow.usda) |
| `apple_open` | tevy · Apple Tree，由 AgriGen 派生矮展冠、调整树皮 UV 与叶色 | CC0 1.0 | [相对引用和材质调整](plants/tevy_apple/open.usda) |
| `apple_far` | tevy · Apple Tree LOD2，去除不可辨认的远景果实 | CC0 1.0 | [固定版本 v1 LOD2 GLB](https://tevy.dev/models/apple-tree/v1/lod2.glb) |
| `apple_upright` | [tevy · Apple Tree in Blossom](https://tevy.dev/models/apple-tree-in-blossom) | CC0 1.0 | [固定版本 v1 LOD0 GLB](https://tevy.dev/models/apple-tree-in-blossom/v1/lod0.glb) |
| `cabbage_green` | [Innerscene Corp · Green cabbage](https://www.innerscene.com/tools/library/3d-parts/green-cabbage-round-head-with-wrapper-leaves-605ecc58) | CC0 1.0 | [GLB](https://www.innerscene.com/api/library/green-cabbage-round-head-with-wrapper-leaves-605ecc58/download) |
| `tomato_ripe` | [tevy · Caged Tomato Plant](https://tevy.dev/models/caged-tomato-plant) | CC0 1.0 | [固定版本 v1 LOD1 GLB](https://tevy.dev/models/caged-tomato-plant/v1/lod1.glb) |
| `tomato_ripe` | [tevy · Caged Tomato Plant](https://tevy.dev/models/caged-tomato-plant) | CC0 1.0 | [转换记录](plants/tevy_tomato/conversion.json) |
| `brown_mud` | [Rob Tuytel · Brown Mud](https://polyhaven.com/a/brown_mud) | CC0 1.0 | 1K Diffuse、Roughness JPG |
| `leafy_grass` | [Charlotte Baglioni · Leafy Grass](https://polyhaven.com/a/leafy_grass) | CC0 1.0 | [1K Diffuse JPG](https://dl.polyhaven.org/file/ph-assets/Textures/jpg/1k/leafy_grass/leafy_grass_diff_1k.jpg) |
| `daylight` | [Dimitrios Savva、Jarod Guest · Farm Field](https://polyhaven.com/a/farm_field) | CC0 1.0 | 1K HDR |
| `overcast` | [Sergej Majboroda · Overcast Soil](https://polyhaven.com/a/overcast_soil) | CC0 1.0 | 1K HDR |

[CC0 1.0 法律文本](https://creativecommons.org/publicdomain/zero/1.0/)适用于上表发布版本。原始 GLB 的 SHA-256 如下。

```text
876b9f6bd373dcbf7beb0bb9ce5aa28c6763908ecd012d1e9d495828c6ec67ec  tevy_apple_lod1.glb
f49e62f45772cae0127fd622e8841a61fee280361e7c36424510899775de04b8  tevy_blossom.glb
ddba8a0941cc16238e92b90cf642d4c0b9637ade97891f49f035956d0f9d270f  innerscene_cabbage.glb
```

## 尺寸、材质及碰撞口径

源 GLB 为 glTF 米制 Y-up。Blender 导入转换为 Z-up，输出可引用的米制 USD 默认 prim。下表的水平尺寸和高度来自完成转换后的网格。树高从地面算起，根部几何延伸入土。三者在注册表的 `ground_offset` 均为 0。树冠半径取植株原点至网格顶点的最远水平距离。

| 模型 | 地上高度 / 水平包围盒 | 树冠或外叶半径 | 地上 0–0.35 m 范围顶点半径 | 碰撞圆柱半径 × 高度 | 面数 |
| --- | --- | --- | --- | --- | ---: |
| 结实期苹果 | 3.211 m / 1.798 × 1.723 m | 1.048 m | 0.128 m | 0.13 × 1.55 m | 17,820 |
| 花期苹果 | 3.364 m / 1.805 × 1.752 m | 1.075 m | 0.131 m | 0.15 × 1.65 m | 13,170 |
| 绿卷心菜 | 0.239 m / 0.372 × 0.319 m | 0.193 m | 0.193 m | 0.19 × 0.26 m | 13,776 |

苹果使用原源文件主干接地平面作为原点。为适配矮化窄冠果园，按目标高度缩放后再将水平尺寸分别乘以 0.43 和 0.45。结实期模型移除了果实网格中完全位于导入高度 0.22 m 以下的 503 个顶点所构成的孤立部分。卷心菜保持源比例，原点移至最低 2% 顶点的 XY 中位数和最低 Z。

苹果转换后在地上 0–0.8 m 的顶点最大水平半径分别为 0.631 和 0.642 m。果园净空代理取 0.65 m，卷心菜取 0.23 m。树干圆柱、低位净空和整冠尺寸分别用于物理碰撞、通行校验和布局预览。配对渲染沿用同一套碰撞和导航代理。

V0.2 窄冠变体共享 `apple_round` 的贴图及三角面，将局部 X、Y、Z 分别缩放到 0.93、0.72、1.03，地上高度约 3.31 m，水平包围盒约 1.67 × 1.24 m，根部原点及原碰撞代理沿用。它和原树形属于同一结果期网格。果园混合地表使用 CC0 的 Brown Mud 和 Leafy Grass，草叶、地表网格、立柱、拉线和滴灌为生成几何，无额外第三方资产依赖。

本轮取同一发布者的 Leafy Grass 与 Brown Mud 法线、粗糙度和漫反射贴图，所有输入为 1K。生成的木柱纹理、田垄、温室棚膜及骨架属于本项目几何与饰面。远景苹果实测 1,302 个三角面，结果番茄实测 6,456 个三角面、地上高度约 1.21 m，保留源模型支撑笼和相对贴图。 [远景苹果转换记录](plants/tevy_apple_far/conversion.json) · [番茄转换记录](plants/tevy_tomato/conversion.json)

Blender 导出的 USD Preview Surface 保留树皮和叶片颜色、法线图、果皮颜色，以及卷心菜颜色纹理和 alpha 裁切。包内相对纹理引用均通过 OpenUSD 依赖检查。详细尺寸、原点、三角形和字节数见各资产的转换记录。 [结实期记录](plants/tevy_apple/conversion.json) · [花期记录](plants/tevy_blossom/conversion.json) · [卷心菜记录](plants/innerscene_cabbage/conversion.json)

## 复现转换

本次使用 Blender 4.5.16 LTS、glTF Transform 4.3.0 和 KTX-Software 4.4.2。两款 tevy 文件先解码 Meshopt 和 KTX2，卷心菜 GLB 可直接导入。

```bash
gltf-transform ktxdecompress tevy_apple_lod1.glb tevy_apple_lod1_decoded.glb
gltf-transform ktxdecompress tevy_blossom.glb tevy_blossom_decoded.glb

blender -b --python-exit-code 1 --python agri_scene_generator/convert_plant_blender.py -- \
  tevy_apple_lod1_decoded.glb --anchor 0 0 0 --height 3.35 --xy-scale 0.43 \
  --drop-islands-below '^apples_lod1$' 0.22 --out /tmp/tevy_apple
blender -b --python-exit-code 1 --python agri_scene_generator/convert_plant_blender.py -- \
  tevy_blossom_decoded.glb --anchor 0 0 0 --height 3.50 --xy-scale 0.45 --out /tmp/tevy_blossom
blender -b --python-exit-code 1 --python agri_scene_generator/convert_plant_blender.py -- \
  innerscene_cabbage.glb --out /tmp/innerscene_cabbage
```

## 需人工下载的备选资产

Sketchfab 官方 API 对以下源包下载请求返回 HTTP 401，当前包没有包含这三项。登录后优先选择 GLB。选择 glTF 时保留同包的 BIN 和贴图，若只有 FBX 原件则连同贴图或嵌入材质一并保存。

| 作者和模型 | 许可 | 格式与处理 |
| --- | --- | --- |
| [Harold.Llanos · Arbol Manzano - apple tree Lowpoly](https://sketchfab.com/3d-models/arbol-manzano-apple-tree-lowpoly-b13449cdcaf04358bcf7d5fe068e46f7) | CC BY 4.0 | GLB/glTF 或 FBX，检查果实、叶片透明和接地点 |
| [kelvladmail · Apple Tree](https://sketchfab.com/3d-models/apple-tree-4596ba44e5e04578a5da022a33f40f3d) | CC BY 4.0 | GLB/glTF 或 FBX，检查树皮、枝叶贴图及单位 |
| [Loïc Norgeot · Lowpoly Fruits & Vegetables](https://sketchfab.com/3d-models/lowpoly-fruits-vegetables-d3be8fed96eb48be88b47bbe8d2951e1) | CC BY 4.0 | 下载全包，保留卷心菜单株及对应 albedo、normal 贴图 |

用转换脚本的 `--inspect` 列出网格与包围盒，确认单位、朝向与落地平面。按需用 `--exclude` 排除地台或其他蔬果，再转换并检查 USD 默认 prim、轴向、贴图和 alpha。登记相对资源、作者、来源、许可和改动说明，并用 `--registry` 离线校验及拍摄相同视角。再分发时按 [CC BY 4.0 条款](https://creativecommons.org/licenses/by/4.0/)保留署名和修改说明。
