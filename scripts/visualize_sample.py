import cv2 as cv
from pathlib import Path
import random as rnd
import os

def visual():
    path_rgb = Path("/home/aryan/thermal-rgb-perception/data/LLVIP/visible/train")
    path_infra=Path("/home/aryan/thermal-rgb-perception/data/LLVIP/infrared/train")
    image_path_1=[p for p in path_rgb.iterdir()]
    image_path_2=[p for p in path_infra.iterdir()]
    if image_path_1:
        random_img=rnd.choice(image_path_1)
        img1=cv.imread(str(random_img))
        if img1 is not None:
            cv.imshow("random image", img1)
            cv.waitKey(0)
            cv.destroyAllWindows
    else :
        print("No images found.")
visual()