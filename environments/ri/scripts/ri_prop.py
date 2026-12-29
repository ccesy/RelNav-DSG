"""语义导航试验的固定场景配置，保留输入模型的真实纹理和碰撞几何。"""
from pathlib import Path
import xml.etree.ElementTree as ET


def add_chair(world, source):
    # 可选使用本机已转换的 ProcTHOR val2 场景椅子。只引用视觉和原有的 18 个碰撞体。
    root=Path(source).expanduser().resolve(strict=True)
    original=ET.parse(root/'model.sdf')
    chair=ET.SubElement(world,'model',name='ri_chair')
    ET.SubElement(chair,'static').text='true'
    ET.SubElement(chair,'pose').text='2.45 -3.90 0 0 0 0'
    link=ET.SubElement(chair,'link',name='body')
    link.append(original.find(".//visual[@name='visual_2099']"))
    for i in range(2100,2118):
        link.append(original.find(f".//collision[@name='collision_{i}']"))
    for tag in ('uri','albedo_map'):
        for item in link.iter(tag):
            item.text=(root/item.text.removeprefix('model://procthor_val2/')).resolve(strict=True).as_uri()
