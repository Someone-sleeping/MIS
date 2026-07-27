# -*- coding: utf-8 -*-
from dataclasses import dataclass


@dataclass(frozen=True)
class ParsedTextPrompt:
    raw_text: str
    canonical_text: str
    target_class: str
    intent: str


CLASS_ALIASES = {
    "ceiling": ["ceiling", "天花板", "吊顶"],
    "floor": ["floor", "地板", "地面"],
    "wall": ["wall", "墙", "墙面", "墙壁"],
    "beam": ["beam", "横梁", "梁"],
    "column": ["column", "柱", "柱子"],
    "window": ["window", "窗", "窗户"],
    "door": ["door", "门", "房门"],
    "table": ["table", "desk", "桌", "桌子", "办公桌", "会议桌"],
    "chair": ["chair", "椅", "椅子", "座椅"],
    "sofa": ["sofa", "沙发"],
    "bookcase": ["bookcase", "bookshelf", "书架", "书柜"],
    "board": ["board", "whiteboard", "blackboard", "白板", "黑板", "板"],
    "clutter": ["clutter", "杂物", "其他", "杂乱物体"],
    "bicyclist": ["bicyclist", "cyclist", "骑自行车的人", "自行车骑手"],
    "motorcyclist": ["motorcyclist", "motorcycle rider", "骑摩托车的人", "摩托车骑手"],
    "other-vehicle": ["other vehicle", "other-vehicle", "其他车辆", "其它车辆"],
    "motorcycle": ["motorcycle", "motorbike", "摩托车"],
    "bicycle": ["bicycle", "bike", "自行车"],
    "truck": ["truck", "lorry", "卡车", "货车"],
    "car": ["car", "automobile", "汽车", "轿车", "小汽车"],
    "person": ["person", "pedestrian", "行人", "人员"],
    "traffic-sign": ["traffic sign", "traffic-sign", "road sign", "交通标志", "路牌"],
    "sidewalk": ["sidewalk", "pavement", "人行道"],
    "parking": ["parking", "parking area", "停车区", "停车位"],
    "other-ground": ["other ground", "other-ground", "其他地面", "其它地面"],
    "road": ["road", "roadway", "路面", "道路"],
    "building": ["building", "建筑", "建筑物"],
    "fence": ["fence", "barrier", "围栏", "栅栏"],
    "vegetation": ["vegetation", "plants", "植被", "植物"],
    "trunk": ["tree trunk", "trunk", "树干"],
    "terrain": ["terrain", "地形", "土坡"],
    "pole": ["pole", "utility pole", "杆子", "电线杆"],
}


INTENT_ALIASES = {
    "refine": ["优化", "修正", "改进", "细化", "refine", "improve", "fix", "correct"],
    "segment": ["分割", "标出", "选中", "提取", "segment", "select", "mask"],
    "remove": ["去掉", "删除", "排除", "不要", "remove", "exclude"],
}


def parse_text_prompt(text):
    raw_text = (text or "").strip()
    normalized = raw_text.lower()

    target_class = "object"
    class_matches = []
    for class_name, aliases in CLASS_ALIASES.items():
        for alias in aliases:
            if alias.lower() in normalized:
                class_matches.append((len(alias), class_name))
    if class_matches:
        target_class = max(class_matches, key=lambda item: item[0])[1]

    intent = "segment"
    for intent_name, aliases in INTENT_ALIASES.items():
        if any(alias.lower() in normalized for alias in aliases):
            intent = intent_name
            break

    canonical_text = target_class if target_class != "object" else (raw_text or "object")
    return ParsedTextPrompt(
        raw_text=raw_text or canonical_text,
        canonical_text=canonical_text,
        target_class=target_class,
        intent=intent,
    )
