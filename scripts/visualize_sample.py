import cv2 as cv
from pathlib import Path
import random as rnd
import os

def visual():
    PROJECT_ROOT=Path(__file__).resolve().parents[1]
    DATASET=PROJECT_ROOT/"data"/"LLVIP"
    path_rgb=DATASET/"visible"/"train"
    path_infra=DATASET/"infrared"/"train"
    image_path_1=[p for p in path_rgb.glob("*.jpg")]
    if image_path_1:
        random_img_1=rnd.choice(image_path_1)
        filename=random_img_1.name
        random_img_2= path_infra/filename
        img1=cv.imread(str(random_img_1))
        img2=cv.imread(str(random_img_2))
        if img1 is not None and img2 is not None:
            re_img1=cv.resize(img1,(640,480))
            re_img2=cv.resize(img2,(640,480))   
            cv.imshow("RGB image", re_img1)
            cv.imshow("thermal image", re_img2)
            cv.waitKey(0)
            cv.destroyAllWindows()
    else :
        print("No images found.")
visual()