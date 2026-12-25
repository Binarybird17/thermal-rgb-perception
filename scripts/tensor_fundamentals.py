import cv2 as cv
import torch
import random
from pathlib import Path

PROJECT_ROOT=Path(__file__).resolve().parents[1]/"data"/"LLVIP"
rgb_path=PROJECT_ROOT/"visible/"/"train"
thermal_path=PROJECT_ROOT/"infrared"/"train"
images=[p for p in rgb_path.glob("*.jpg")]
if images is not None:
    img_rgb=random.choice(images)
    filename=img_rgb.name
    img_thermal=thermal_path/filename
    rgb=cv.imread(str(img_rgb))
    thermal=cv.imread(str(img_thermal))
    if rgb is not None and thermal is not None:
        rgb=cv.cvtColor(rgb, cv.COLOR_BGR2RGB)
        rgb_tensor=torch.from_numpy(rgb)
        rgb_tensor=rgb_tensor.permute(2,0,1)
        thermal_tensor=torch.from_numpy(thermal)
        thermal_tensor=thermal_tensor.unsqueeze(0)
        print("RGB info:\n")
        print("RGB tensor\n", rgb_tensor)
        print("RGB shape\n",rgb_tensor.shape)
        print("RGB Dimension\n",rgb_tensor.ndim)
        print("RGB elements:\n",rgb_tensor.numel())
        print("RGB datatypes\n",rgb_tensor.dtype)
        print("Thermal info:\n")
        print("Thermal tensor\n", thermal_tensor)
        print("Thermal shape",thermal_tensor.shape)
        print("themal Dimension",thermal_tensor.ndim)
        print("Thermal elements:",thermal_tensor.numel())
        print("Thermal datatypes",thermal_tensor.dtype)
    """cv.imshow("RGB",rgb)
        cv.imshow("thermal",thermal)
        cv.waitKey(0)
        cv.destroyAllWindows()"""
else:
    print("No images found!")