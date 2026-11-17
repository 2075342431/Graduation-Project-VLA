"""只用 pxr 读 USD：量轮子半径、看仓库里大件几何分布，用于选出生点和标定轮半径。"""
import sys

from pxr import Gf, Usd, UsdGeom

CARTER = "/workspace/nav-platform/assets/mirror/Isaac/Robots/NVIDIA/NovaCarter/nova_carter.usd"
WAREHOUSE = "/workspace/nav-platform/assets/mirror/Isaac/Environments/Simple_Warehouse/warehouse.usd"


def bbox_of(stage, prim):
    c = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    r = c.ComputeWorldBound(prim).ComputeAlignedRange()
    return r


def show_wheels(path):
    stage = Usd.Stage.Open(path)
    print("== root prims:", [p.GetName() for p in stage.GetPseudoRoot().GetChildren()])
    for prim in stage.Traverse():
        name = prim.GetName().lower()
        if "wheel" in name or "tire" in name:
            r = bbox_of(stage, prim)
            size = r.GetSize()
            print(f"{prim.GetPath()}  size=({size[0]:.3f},{size[1]:.3f},{size[2]:.3f}) "
                  f"z=[{r.GetMin()[2]:.3f},{r.GetMax()[2]:.3f}]")


def warehouse_boxes(path, max_items=400):
    stage = Usd.Stage.Open(path)
    items = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        r = bbox_of(stage, prim)
        if r.IsEmpty():
            continue
        size = r.GetSize()
        if size[0] * size[1] * size[2] < 0.5:
            continue
        center = r.GetMidpoint()
        items.append((prim.GetPath().pathString, size, center))
    items.sort(key=lambda x: -x[1][0] * x[1][1] * x[1][2])
    print(f"== meshes>0.5m3: {len(items)}")
    for p, s, c in items[:max_items]:
        print(f"{p} size=({s[0]:.2f},{s[1]:.2f},{s[2]:.2f}) center=({c[0]:.2f},{c[1]:.2f},{c[2]:.2f})")


if __name__ == "__main__":
    show_wheels(CARTER)
    warehouse_boxes(WAREHOUSE, max_items=int(sys.argv[1]) if len(sys.argv) > 1 else 60)
