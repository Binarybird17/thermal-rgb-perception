import cv2 as cv
from pathlib import Path
import random as rnd
import xml.etree.ElementTree as ET

def visual():
    PROJECT_ROOT=Path(__file__).resolve().parents[1]
    DATASET=PROJECT_ROOT/"data"/"LLVIP"
    path_rgb=DATASET/"visible"/"train"
    path_infra=DATASET/"infrared"/"train"
    path_anno=DATASET/"Annotations"
    image_path_1=[p for p in path_rgb.glob("*.jpg")]

    if image_path_1:
        random_img_1=rnd.choice(image_path_1)
        filename=random_img_1.name
        random_img_2= path_infra/filename
        anno_path=path_anno/f"{random_img_1.stem}.xml"
        img1=cv.imread(str(random_img_1))
        img2=cv.imread(str(random_img_2))
        if img1 is not None and img2 is not None:
            h,w=img1.shape[:2]
            re_img1=cv.resize(img1,(640,480))
            re_img2=cv.resize(img2,(640,480))   
            cv.imshow("RGB image", re_img1)
            cv.imshow("thermal image", re_img2)
            cv.waitKey(0)
            cv.destroyAllWindows()
            XML_Parsing(anno_path,h,w,re_img1,re_img2)
    else :
        print("No images found.")
def XML_Parsing(anno_path,h,w,re_img1,re_img2):
    tree=ET.parse(anno_path)
    root=tree.getroot()
    objects=root.findall("object")
    for obj in objects:
        name=obj.findtext("name")
        bbx=obj.find("bndbox")

        if bbx is None:
             continue
        xmin_text=bbx.findtext("xmin")
        xmax_text=bbx.findtext("xmax")
        ymin_text=bbx.findtext("ymin")
        ymax_text=bbx.findtext("ymax")
        if any(value is None for value in (xmin_text, xmax_text, ymin_text, ymax_text)):
            continue
        assert xmin_text is not None
        assert xmax_text is not None
        assert ymin_text is not None
        assert ymax_text is not None
        xmin=int(xmin_text)
        xmax=int(xmax_text)
        ymin=int(ymin_text)
        ymax=int(ymax_text)
        print(name,xmin,xmax,ymin,ymax)
        bounding_box(xmin,ymin,xmax,ymax,h,w,re_img1,re_img2)

def bounding_box(xmin,ymin,xmax,ymax,h,w,re_img1,re_img2):
    Sx=640/h
    Sy=480/w
    xmin=xmin*Sx
    xmax=xmax*Sx
    ymin=ymin*Sy
    ymax=ymax*Sy
    tl=(xmin,ymax)
    br=(xmax,ymin)
    color=(0,255,0)
    cv.rectangle(re_img1,tl,br,color)
    cv.imshow("bounding box",re_img1)
    cv.waitKey(0)
    cv.destroyAllWindows()

visual()

