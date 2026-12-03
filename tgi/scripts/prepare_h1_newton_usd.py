"""Translate the calibrated H1 passive hinge properties for Newton's USD reader."""
import argparse
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from pxr import Sdf, Usd, UsdPhysics

from fpm import h1_spec

def prepare(output):
    source = Usd.Stage.Open(str(h1_spec.asset_dir() / h1_spec.PHYSX_NAME))
    stage = Usd.Stage.Open(source.Flatten())
    layer = stage.GetRootLayer()
    layer.customLayerData = {**layer.customLayerData, "tgi_h1_source": h1_spec.asset_hashes()}
    params = h1_spec.load_parameters()["passive"]
    seen = set()
    for prim in stage.Traverse():
        if not prim.IsA(UsdPhysics.RevoluteJoint):
            continue
        name = prim.GetName()
        if name in seen:
            raise ValueError(f"Duplicate hinge {name}")
        seen.add(name)
        row = params[name]
        for key, value in (("armature", row["armature"]), ("friction", row["frictionloss"]),
                           ("damping", math.radians(row["damping"]))):
            prim.CreateAttribute("newton:" + key, Sdf.ValueTypeNames.Float).Set(value)
    if seen != set(params):
        raise ValueError(f"Missing H1 hinges: {set(params) - seen}")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        dest = Path(tmp) / output.name
        if not stage.GetRootLayer().Export(str(dest)):
            raise OSError(f"Could not export {dest}")
        os.replace(dest, output)
    return output

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=h1_spec.newton_usd())
    print(prepare(ap.parse_args().out))
