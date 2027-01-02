"""Qwen3-ASR 与 B 站官方 AI 字幕（ai-zh）互补融合模块.

融合策略（面向直播回放语料）：
  1. 以 Qwen3-ASR v2 作为口语主轨（带自然中文标点、专有名词更准、免疫纯英文/BGM 幻觉）；
  2. 自动识别官方字幕中的 `♪` 音乐簇：
     - 丢弃低中文占比的 BGM / 外语乱码幻觉簇（如 `♪ Green green dp... ♪`）；
     - 保留高中文占比的真实中文演唱簇（如《只对你有感觉》/ 结尾曲），在官方歌词覆盖明显更完整时优先采用官方演唱轨；
  3. 针对 Qwen3 因口语重复词（如“别别别别别别”“讨厌讨厌讨厌”）或 VAD 造成的漏段，
     从官方非音乐口语轨中按时间重叠 + 文本去重精准回填缺失句子，并保留原始声纹发言人标注；
  4. 写入 `subtitle_lan='fused-qwen3-ai-zh'`（非 `asr-` 前缀），避免后续 `check-official-subtitles` 再次盲目覆盖。
"""

from __future__ import annotations

import bisect
import difflib
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from pypinyin import Style as _PyStyle, lazy_pinyin as _lazy_pinyin
except ImportError:  # pragma: no cover
    _PyStyle = None
    _lazy_pinyin = None

from .cleaner import clean_subtitle_text, is_noise_line, normalize_timestamp
from .db import is_manual_subtitle_source

FUSED_SUBTITLE_LAN = "fused-qwen3-ai-zh"
FUSED_SUBTITLE_SOURCE = "fused_qwen3_official"

# B站官方 ai-zh 补漏/演唱轨专用的脏话与严重怪话幻觉防火墙：
# 官方 ai-zh 在尖叫、多人叠音、日文拟声词或强伴奏片段极易产生无中生有的粗口/低俗空耳
# （如“我他妈从热门滑的呀”“天尼玛”“让汗水进来干屁眼”“卧槽”“嘻嘻妈的”“打死给的”“我你吗”等）。
# 注意：融合阶段会先执行 clean_subtitle_text（让「秋冬妈的->ちょっと待って」「打死给的->たすけて」等可修复规则先纠偏），
# 仅拦截纠错后仍残留粗口/低俗幻觉且未被 Qwen3 佐证的官方补漏行，绝不误伤 Qwen3 正常口语及日常词（如他妈妈/叫做爱情/几把剑）。
_OFFICIAL_PROFANITY_HALLUCINATION_RE = re.compile(
    "|".join(
        (
            r"傻[逼屄比笔]|煞笔|沙比|妈[逼批]|马逼|二逼|狗逼|装逼|撕逼|逼死",
            r"草泥马|草拟[吗妈]|草你妈|操你|操他|操她|操妈|肏",
            r"我操|卧槽|我草|我槽|沃草|窝草|握草",
            r"(?<![爸我他她老阿干])妈的(?!话|眼|手|爱|味|菜|饭|房|包|衣|照|声|消|微|大|心)",
            r"(?:他|她)妈(?!妈|咪|呀|耶|的?(?:话|眼|手|爱|味|菜|饭|房|包|衣|照|声|消|微|大|心))",
            r"尼玛|你玛",
            r"鸡巴|寄吧|(?<![这那一两三四五六七八九十几多])几把(?!剑|枪|刀|椅|伞|扇|刷|锁|钥|尺|壶|锤|斧|剪|菜|葱|蒜|草|土|米|沙|火)",
            r"傻[吊屌]|怕屌|屌丝|死妈|死全家|干死|日你|日狗|狗日",
            r"婊子|贱人|骚货|狗屎|吃屎|拉屎|屁眼|奶子|强奸|嫖娼|畜生|杂种",
            r"(?<!叫)做爱(?!情|心|豆)|性交",
            r"(?<![A-Za-z])(?:fuck(?:ing|ed|er)?|shit(?:ty)?|bitch(?:es)?|cunt|whore|slut|motherfucker|dickhead|asshole|nmsl|cnm|wcnm|tmd|rnm)(?![A-Za-z])",
            r"(?:打死|大死|塔死)给[的得德]|(?:我死|卧死)可以|我你吗|我爸在打我",
        )
    ),
    re.IGNORECASE,
)


def is_official_profanity_hallucination(text: str) -> bool:
    """判定经词表纠错后的官方 ai-zh 补漏/演唱行是否仍含高危粗口或低俗空耳幻觉."""
    if not text:
        return False
    return bool(_OFFICIAL_PROFANITY_HALLUCINATION_RE.search(text))

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_KANA_RE = re.compile(r"[\u3040-\u30ff]")
_HANGUL_RE = re.compile(r"[\uac00-\ud7af]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_NORM_RE = re.compile(r"[^\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af0-9a-zA-Z]+")
_SPACED_LOWER_LETTERS_RE = re.compile(r"(?:^|[^A-Za-z])[a-z](?:\s+[a-z]){2,}(?:$|[^A-Za-z])")
_CJK_GLUED_BROKEN_LATIN_RE = re.compile(r"[\u4e00-\u9fff][a-z]{1,4}\s+[a-z]{1,4}(?:\s+[a-z]{1,6})+")


def is_official_broken_latin_gibberish(text: str) -> bool:
    """判定不带 ♪ 的官方 ai-zh 补漏行是否为明显的散落小写字母/中英拼接 BGM 乱码（如 `do太太o g a m`）.

    仅匹配小写散落单字母序列（>=3 个）或汉字直连多段小写碎词，且不含任何枝江领域热词，
    避免误伤正常英文大写缩写（PPT/KTV/BGM/A B C）或游戏按键口语（按e键/我a他）。
    """
    if not text or _count_domain_hotwords(text) > 0:
        return False
    return bool(_SPACED_LOWER_LETTERS_RE.search(text) or _CJK_GLUED_BROKEN_LATIN_RE.search(text))


def _is_unmarked_official_bgm_anchor(text: str) -> bool:
    """判定不带 ♪ 的官方 ai-zh 补漏行是否可作为“无 ♪ 外语舞蹈 BGM 空耳簇”的强锚点."""
    if not text or _count_domain_hotwords(text) > 0:
        return False
    if is_official_broken_latin_gibberish(text):
        return True
    cjk, lat = _cjk_lat_counts(text)
    return lat >= 8 and lat >= cjk * 2 and cjk <= 6

# 枝江核心专有名词（按长度降序匹配，用于融合阶段衡量 Qwen3 与官方字幕的热词准确度，
# 防止 B 站官方无热词 AI 字幕覆盖掉 Qwen3 已经识别正确的专有名词）
_DOMAIN_HOTWORDS: Tuple[str, ...] = tuple(
    sorted(
        (
            "嘉然", "嘉然今天吃什么", "嘉心糖", "小嘉然", "王嘉然", "毕嘉然", "圣嘉然", "艾池繁", "嘉然艾池繁", "然然", "然宝", "然比", "然姐", "然总", "然部长", "然不长", "Diana", "蒂娜", "Dina", "戴安娜", "顿顿解馋", "玉米粑粑", "梗天使",
            "贝拉", "贝拉kira", "Bella", "贝极星", "小贝拉", "拉姐", "星宝", "冰山美人", "山药姐", "聪明二宝", "二宝老师", "枝江唯一的姐", "拉片有约",
            "乃琳", "乃琳Queen", "乃琳困", "Eileen", "小琳", "小琳得志", "困老师", "困困", "奶淇琳", "乃宝", "乃比", "乃姐", "琳宝", "琳总", "琳姐", "琳琳", "乃依", "乃依工作室", "乃王木木", "乃老师",
            "向晚", "向晚大魔王", "Ava", "顶碗人", "小晚", "晚晚", "晚宝", "晚比", "晚总", "晚指导", "王向晚", "晚言晚语",
            "心宜", "心宜不是心仪", "心宜 Fiona", "Fiona", "心旷神宜", "心球仪", "宜宝", "小宜", "宜总", "宜姐", "球宝", "小心思", "小海豹", "今日宜心动", "沦陷讯号",
            "思诺", "思诺snow", "Gladys", "小海诺", "小海螺", "小螺", "诺宝", "小诺", "诺姐", "让风传递我的思念", "让海听见我的声音", "大狮子", "八老师", "爱七日",
            "枝江娱乐", "闪耀舞台", "枝江大学", "枝江学院", "枝江大楼", "枝江醋鱼", "枝江醋驼", "枝江", "a-soul", "asoul", "aulos", "一个魂", "珈乐", "皇珈骑士", "王力口乐",
            "驼驼", "驼姐", "驼子", "姐姐驼", "企鹅驼", "领导驼", "妈妈驼", "导演驼", "剪辑驼", "A驼", "B驼", "驼老师", "阿草",
            "乃贝", "喜拉乃", "嘉晚饭", "糖瓷碗", "果丹皮", "憨次方", "晚贝乐然琳",
            "小作文", "切片man", "同接", "歌回", "单播", "双播", "电台回", "杂谈回", "B限", "企业势", "个人势", "箱推", "弹幕姬", "难绷", "绷不住", "嗑CP", "颜文字", "社牛", "现充", "地狱笑话", "管人痴",
            "桃源恋歌", "寄明月", "达拉崩吧", "黑魔法学院", "猫中毒", "传说的世界", "灵境少女",
            "鸣潮", "老库", "漂泊者", "无冠者", "无妄者", "爱弥斯", "千咲", "千咲妹", "守岸人", "岸宝", "维里奈", "夏空",
            "锁暝", "心月狐", "谛天鉴", "哀莫西什", "莫宁", "珂莱塔", "卡提希娅", "弦理回环", "解弦之眼",
            "残星会", "翡萨烈", "英白拉多", "穗波市", "乘霄山", "黎那汐塔", "七丘", "星炬学院", "黑海岸",
            "玄方城", "罗蕾莱", "赫卡忒", "利维亚坦", "莫特斐", "相里要", "云闪之鳞", "拉海洛", "西格莉卡", "陆赫斯", "达妮娅",
            "芙露德莉斯", "深空联合", "溯流仪", "定玄卫", "秘日六席", "换日仪式", "换日庆典", "哥舒临", "埃弗拉德",
            "新联邦", "灰岭能源", "露西尔", "拉比卢", "淘金客", "水牛岩", "普罗米厄", "沙多里斯",
            "战双", "帕弥什", "露西亚", "拉弥亚", "升格者", "比安卡", "异聚塔", "逆元装置", "意识海", "异核生物", "保育区", "艾斯琳", "莫莉诺厄",
            "终末地", "佩丽卡", "陈千语", "庄方怡",
            "三角洲", "长弓溪谷", "塞伊德", "非洲之心", "撤离点", "丝之歌", "弦一郎", "纸嫁衣", "星露谷", "命运扳机", "厉飞雨", "及第师傅",
            "铁柱", "欧欧娜", "矮矮全责", "糕糕", "小白毛", "星空糖", "手势烟花", "然有引力", "小连杀", "突脸", "类魂", "工位", "homie", "立绘图", "东爱璃",
            "巨龙", "姐仨", "山药妹", "延毕", "延毕生", "代肝", "枝江合宿夜", "经纪驼", "舞美驼", "羊小驼", "ABCC", "播播间", "噜咪", "光灵",
            "超时空辉夜姬", "辉夜姬", "月薪喵", "乃老师放映室", "小宜放映室", "宜宝放映室", "然臀", "七实", "卡俄斯", "罗塞塔", "巴克什", "零号大坝", "机密大坝", "跑刀",
            "枝江永远的困", "枝江话事人", "老天驼", "睁眼驼", "嘉贝", "嘉贝私教课", "HE姐", "BE姐", "蓓蕾", "蓓蕾Bud", "静待蓓蕾", "风与花", "绽放Bloom", "心跳同频", "困就不起来", "小莫比", "钩锁", "糕手杯", "星彩", "狐狸塑", "猫塑",
            "BK0717", "BK0717星云", "今州杯", "碎铠", "吟霖", "寰宇琼英", "闪耀吧噜咪", "星愿节", "普巴", "PTT",
            "拍立得", "有点宜思", "TDA", "泛式", "生日立绘",
        ),
        key=len,
        reverse=True,
    )
)
_DOMAIN_HOTWORD_RE = re.compile(
    "|".join(re.escape(w) for w in _DOMAIN_HOTWORDS),
    re.IGNORECASE,
)

# 融合去重专用的同音/常见误识折叠表（仅用于比较两条邻近字幕是否说的是同一句话，
# 绝不直接改写输出正文）：避免官方字幕因时间偏移 + 专有名词错字（如“家人跑了” vs “嘉然跑了”、
# “假心它能飞” vs “嘉心糖能飞”）绕过字符相似度阈值并污染 Qwen3 正确结果。
_DEDUP_HOMOPHONE_MAP: Tuple[Tuple[str, str], ...] = tuple(
    sorted(
        (
            ("假心糖", "嘉心糖"), ("夹心糖", "嘉心糖"), ("家心糖", "嘉心糖"), ("加心糖", "嘉心糖"),
            ("佳心糖", "嘉心糖"), ("嘉新糖", "嘉心糖"), ("家新糖", "嘉心糖"), ("嘉欣糖", "嘉心糖"),
            ("嘉兴糖", "嘉心糖"), ("加星糖", "嘉心糖"), ("嘉兴堂", "嘉心糖"), ("假心它", "嘉心糖"), ("假心她", "嘉心糖"), ("假心他", "嘉心糖"),
            ("小家人", "小嘉然"), ("王家人", "王嘉然"), ("毕家人", "毕嘉然"),
            ("家人", "嘉然"), ("嘉人", "嘉然"), ("佳人", "嘉然"), ("家然", "嘉然"), ("加然", "嘉然"), ("佳然", "嘉然"),
            ("戴安娜", "Diana"), ("达安娜", "Diana"), ("贾安娜", "Diana"), ("大安娜", "Diana"), ("迪安娜", "Diana"),
            ("迪娜", "蒂娜"), ("丁娜", "蒂娜"), ("瑞平", "锐评"), ("骚皮", "臊皮"), ("塔飞", "塔菲"),
            ("林奈", "琳奈"), ("碎主", "岁主"), ("拉古纳", "拉古那"), ("卡提西亚", "卡提希娅"), ("卡迪西亚", "卡提希娅"),
            ("克莱塔", "珂莱塔"), ("黎纳西塔", "黎那汐塔"), ("里纳西塔", "黎那汐塔"), ("泰提斯", "泰缇斯"), ("泰迪斯", "泰缇斯"),
            ("星剧学院", "星炬学院"), ("路帕", "露帕"), ("七秋", "七丘"), ("坎特雷拉", "坎特蕾拉"), ("加贝丽娜", "嘉贝莉娜"),
            ("程霄山", "乘霄山"), ("城霄山", "乘霄山"), ("生骸", "声骸"), ("拉米亚", "拉弥亚"), ("七石", "七实"), ("灰鸭", "灰鸦"),
            ("中末地", "终末地"), ("佩利卡", "佩丽卡"), ("聂莫离", "聂莫黎"), ("哈弗克", "哈夫克"), ("思之歌", "丝之歌"),
            ("黄风谷", "黄枫谷"), ("陶哲", "陶喆"), ("徐嘉莹", "徐佳莹"), ("陈其贞", "陈绮贞"), ("米金玄师", "米津玄师"),
            ("冉宝", "然宝"), ("燃宝", "然宝"), ("染宝", "然宝"),
            ("冉姐", "然姐"), ("燃姐", "然姐"), ("染姐", "然姐"),
            ("冉总", "然总"), ("燃总", "然总"), ("染总", "然总"),
            ("冉部长", "然部长"), ("燃部长", "然部长"), ("燃不长", "然不长"),
            ("冉冉", "然然"), ("燃燃", "然然"),
            ("染比", "然比"), ("燃比", "然比"), ("冉比", "然比"), ("染笔", "然比"), ("燃笔", "然比"),
            ("耿天使", "梗天使"), ("爱吃凡", "艾池繁"), ("艾迟凡", "艾池繁"), ("爱迟凡", "艾池繁"), ("爱吃烦", "艾池繁"),
            ("佩拉", "贝拉"), ("被拉", "贝拉"), ("贝啦", "贝拉"), ("拉拉", "贝拉"), ("辣辣", "贝拉"),
            ("辣姐", "拉姐"),
            ("北极星", "贝极星"), ("贝吉星", "贝极星"), ("被极星", "贝极星"), ("贝奇星", "贝极星"), ("贝基星", "贝极星"), ("被吉星", "贝极星"), ("贝极极", "贝极星"),
            ("小林", "小琳"), ("小林得志", "小琳得志"), ("小林德志", "小琳得志"),
            ("乃琳坤", "乃琳困"), ("乃琳昆", "乃琳困"), ("奶离困", "乃琳困"), ("乃琳奎", "乃琳Queen"),
            ("奶王木木", "乃王木木"),
            ("奶琳", "乃琳"), ("乃林", "乃琳"), ("奶林", "乃琳"), ("奶玲", "乃琳"), ("奶灵", "乃琳"),
            ("奶麒麟", "奶淇琳"), ("乃麒麟", "奶淇琳"), ("奶淇淋", "奶淇琳"), ("奶昔林", "奶淇琳"), ("奶昔琳", "奶淇琳"), ("奶精灵", "奶淇琳"), ("乃精灵", "奶淇琳"), ("冰淇淋", "奶淇琳"),
            ("奶宝", "乃宝"), ("奈宝", "乃宝"), ("奶包", "乃宝"), ("奶比", "乃比"), ("奶姐", "乃姐"), ("林宝", "琳宝"),
            ("奶老师", "乃老师"), ("奈老师", "乃老师"), ("南老师", "乃老师"), ("男老师", "乃老师"), ("赖老师", "乃老师"),
            ("向往大魔王", "向晚大魔王"), ("王向往", "王向晚"), ("向往", "向晚"), ("像晚", "向晚"), ("笑晚", "向晚"),
            ("顶晚人", "顶碗人"), ("丁晚人", "顶碗人"), ("顶万人", "顶碗人"), ("丁万仁", "顶碗人"), ("顶王人", "顶碗人"),
            ("小婉", "小晚"), ("小碗", "小晚"), ("玩宝", "晚宝"), ("婉宝", "晚宝"),
            ("婉婉", "晚晚"), ("碗碗", "晚晚"), ("碗比", "晚比"), ("玩比", "晚比"), ("玩笔", "晚比"), ("婉比", "晚比"), ("完比", "晚比"),
            ("玩指导", "晚指导"), ("碗指导", "晚指导"), ("婉指导", "晚指导"), ("婉言婉语", "晚言晚语"),
            ("王力可乐", "王力口乐"), ("王丽可乐", "王力口乐"), ("皇家骑士", "皇珈骑士"),
            ("奶贝", "乃贝"), ("喜拉奶", "喜拉乃"), ("洗拉奶", "喜拉乃"), ("希拉奶", "喜拉乃"), ("西拉奶", "喜拉乃"), ("吸拉奶", "喜拉乃"), ("洗拉乃", "喜拉乃"), ("希拉乃", "喜拉乃"),
            ("加晚饭", "嘉晚饭"), ("加碗饭", "嘉晚饭"), ("家晚饭", "嘉晚饭"), ("果单皮", "果丹皮"), ("果蛋皮", "果丹皮"),
            ("心宜不是心宜", "心宜不是心仪"), ("心旷神怡", "心旷神宜"), ("今日已心动", "今日宜心动"), ("今日一心动", "今日宜心动"), ("沦陷信号", "沦陷讯号"),
            ("菲奥娜", "Fiona"), ("菲欧娜", "Fiona"), ("飞奥娜", "Fiona"),
            ("心仪", "心宜"), ("欣怡", "心宜"), ("心怡", "心宜"), ("心意", "心宜"),
            ("星球仪", "心球仪"), ("星球衣", "心球仪"), ("新球仪", "心球仪"), ("星球一", "心球仪"), ("心球一", "心球仪"),
            ("怡宝", "宜宝"), ("一宝", "宜宝"), ("仪宝", "宜宝"), ("易宝", "宜宝"), ("伊宝", "宜宝"), ("依宝", "宜宝"), ("已宝", "宜宝"),
            ("怡总", "宜总"), ("一总", "宜总"), ("怡姐", "宜姐"), ("小海报", "小海豹"), ("小海宝", "小海豹"),
            ("小姨", "小宜"), ("小仪", "小宜"), ("小怡", "小宜"), ("小一", "小宜"), ("小艺", "小宜"),
            ("格拉迪斯", "Gladys"), ("格拉蒂斯", "Gladys"), ("格拉迪丝", "Gladys"), ("格拉蒂丝", "Gladys"), ("galadis", "Gladys"),
            ("思诺思诺", "思诺snow"), ("爱妻日", "爱七日"),
            ("斯诺", "思诺"), ("诗诺", "思诺"), ("施诺", "思诺"),
            ("罗宝", "诺宝"), ("洛宝", "诺宝"), ("糯宝", "诺宝"),
            ("小海罗", "小海诺"), ("小海洛", "小海诺"), ("小孩诺", "小海诺"),
            ("小罗", "小螺"), ("小洛", "小诺"), ("小落", "小诺"),
            ("浙江娱乐", "枝江娱乐"), ("之江娱乐", "枝江娱乐"), ("支江娱乐", "枝江娱乐"), ("山药舞台", "闪耀舞台"),
            ("之江", "枝江"), ("知江", "枝江"), ("支江", "枝江"), ("这江", "枝江"),
            ("坨坨", "驼驼"), ("土坨", "驼驼"), ("坨子", "驼子"), ("托姐", "驼姐"), ("坨姐", "驼姐"), ("妥姐", "驼姐"), ("拖姐", "驼姐"),
            ("姐姐坨", "姐姐驼"), ("姐姐托", "姐姐驼"), ("企鹅坨", "企鹅驼"), ("企鹅托", "企鹅驼"), ("领导坨", "领导驼"), ("妈妈坨", "妈妈驼"), ("剪辑坨", "剪辑驼"), ("导演托", "导演驼"), ("导演坨", "导演驼"), ("坨老师", "驼老师"), ("托托老师", "驼驼老师"), ("枝江醋坨", "枝江醋驼"), ("阿曹", "阿草"),
            ("坤老师", "困老师"), ("坤坤", "困困"), ("林总", "琳总"), ("林姐", "琳姐"), ("玲姐", "琳姐"), ("乃一工作室", "乃依工作室"), ("奶一工作室", "乃依工作室"), ("乃艺工作室", "乃依工作室"), ("奶艺工作室", "乃依工作室"), ("伊总", "宜总"), ("易总", "宜总"), ("乙宝", "宜宝"),
            ("汉次方", "憨次方"), ("唐瓷碗", "糖瓷碗"), ("盛嘉然", "圣嘉然"), ("嘉仁", "嘉然"), ("碗宝", "晚宝"), ("碗总", "晚总"), ("完笔", "晚比"),
            ("枝江学员", "枝江学院"), ("浙江学员", "枝江学院"), ("浙江学院", "枝江学院"), ("浙江大楼", "枝江大楼"), ("浙江综艺", "枝江综艺"), ("浙江百科", "枝江百科"), ("山腰舞台", "闪耀舞台"),
            ("切片慢", "切片man"), ("切片漫", "切片man"), ("瑞评", "锐评"), ("难崩", "难绷"), ("崩不住", "绷不住"), ("蹦不住", "绷不住"), ("磕cp", "嗑cp"), ("言文字", "颜文字"), ("弹幕机", "弹幕姬"), ("同阶", "同接"), ("同街", "同接"), ("单波", "单播"), ("双波", "双播"), ("电台会", "电台回"), ("杂谈会", "杂谈回"), ("哥回", "歌回"), ("射牛", "社牛"), ("限充", "现充"), ("地域笑话", "地狱笑话"), ("桃园恋歌", "桃源恋歌"), ("季明月", "寄明月"), ("达拉崩巴", "达拉崩吧"),
            ("贝拉克拉", "贝拉kira"), ("贝拉kila", "贝拉kira"), ("贝拉killa", "贝拉kira"), ("贝拉quila", "贝拉kira"),
            ("贝拉k拉", "贝拉kira"), ("贝拉k啦", "贝拉kira"), ("贝拉t啦", "贝拉kira"), ("贝拉提拉", "贝拉kira"), ("贝拉基拉", "贝拉kira"),
            ("a索", "asoul"), ("asou", "asoul"), ("a色", "asoul"), ("aso", "asoul"), ("a兽", "asoul"), ("a首", "asoul"),
            ("奥洛斯", "aulos"), ("奥勒斯", "aulos"), ("阿罗斯", "aulos"), ("奥罗斯", "aulos"), ("阿洛斯", "aulos"), ("阿勒斯", "aulos"),
            ("明朝", "鸣潮"), ("明潮", "鸣潮"), ("名潮", "鸣潮"), ("艾米斯", "爱弥斯"), ("千笑", "千咲"), ("千孝", "千咲"), ("守暗人", "守岸人"), ("维丽奈", "维里奈"), ("战霜", "战双"), ("帕米什", "帕弥什"),
            ("吴冠者", "无冠者"), ("无关者", "无冠者"), ("无光者", "无冠者"), ("无官者", "无冠者"), ("五官者", "无冠者"), ("武官者", "无冠者"),
            ("漂浮者", "漂泊者"), ("索明", "锁暝"), ("苏明", "锁暝"), ("爱莫西时", "哀莫西什"), ("爱默希时", "哀莫西什"),
            ("暗宝", "岸宝"), ("老哭", "老库"), ("帝天剑", "谛天鉴"), ("地天剑", "谛天鉴"), ("地天界", "谛天鉴"), ("新月湖", "心月狐"), ("新月狐", "心月狐"),
            ("扎心糖", "嘉心糖"), ("铜阶", "同接"), ("秃脸", "突脸"), ("泪魂", "类魂"), ("矮矮圈子", "矮矮全责"), ("例会图", "立绘图"),
            ("好红米", "好homie"), ("好毫米", "好homie"), ("好后裔", "好homie"), ("好homi", "好homie"), ("猴米", "homie"),
            ("瓦嘎达", "わかった"), ("哇嘎达", "わかった"), ("私密码赛", "すみません"), ("丝米马赛", "すみません"), ("斯密马赛", "すみません"),
            ("巨楼", "巨龙"), ("聚龙", "巨龙"), ("巨狼", "巨龙"), ("研毕", "延毕"), ("言毕", "延毕"), ("颜毕", "延毕"),
            ("带肝", "代肝"), ("代干", "代肝"), ("浙江大学", "枝江大学"), ("浙江", "枝江"), ("解散", "姐仨"),
            ("经济驼", "经纪驼"), ("吴美驼", "舞美驼"), ("五美驼", "舞美驼"), ("武美驼", "舞美驼"), ("杨小驼", "羊小驼"),
            ("山小姐", "山药姐"), ("山羊姐", "山药姐"), ("山妖姐", "山药姐"), ("闪耀姐", "山药姐"), ("山腰姐", "山药姐"),
            ("山妖妹", "山药妹"), ("闪耀妹", "山药妹"), ("哪一老师", "乃老师"),
            ("灰夜姬", "辉夜姬"), ("超声灰机", "超时空辉夜姬"), ("超时空灰机", "超时空辉夜姬"),
            ("月心喵", "月薪喵"), ("月星喵", "月薪喵"), ("小丽莎", "小连杀"), ("八颗石", "巴克什"), ("机密大爸", "机密大坝"),
            ("哪林", "乃琳"), ("哪琳", "乃琳"), ("奶梨老师", "乃琳老师"), ("奶淇老师", "乃琳老师"), ("乃梨老师", "乃琳老师"),
            ("贝雷", "蓓蕾"), ("贝蕾", "蓓蕾"), ("风雨花", "风与花"), ("风雨画", "风与花"), ("绽放不露", "绽放Bloom"), ("绽放不容", "绽放Bloom"),
            ("心跳投屏", "心跳同频"), ("心跳同屏", "心跳同频"), ("加贝莉娜", "嘉贝莉娜"), ("小墨笔", "小莫比"), ("小严沙", "小连杀"),
            ("好后米", "好homie"), ("好厚米", "好homie"), ("狗锁", "钩锁"), ("高手杯", "糕手杯"),
            ("解撒", "姐仨"), ("解杀", "姐仨"), ("小人莎", "小连杀"), ("小人沙", "小连杀"), ("闪愿吧噜咪", "闪耀吧噜咪"),
            ("心要节", "星愿节"), ("心耀节", "星愿节"), ("金舟杯", "今州杯"), ("碎凯", "碎铠"), ("穗凯", "碎铠"),
            ("银领", "吟霖"), ("环宇琼英", "寰宇琼英"), ("新联方", "新联邦"), ("普八", "普巴"), ("BK零七幺七", "BK0717"),
            ("你宝", "宜宝"), ("以宝", "宜宝"), ("意宝", "宜宝"), ("来宝", "乃宝"), ("南宝", "乃宝"),
            ("完宝", "晚宝"), ("万宝", "晚宝"), ("小万", "小晚"), ("若宝", "诺宝"), ("小若", "小诺"),
            ("蓝比", "然比"), ("搪瓷碗", "糖瓷碗"), ("晚知道", "晚指导"), ("小象玩", "小向晚"),
            ("被巨星", "贝极星"), ("贝巨星", "贝极星"), ("星球乙", "心球仪"), ("收收胃", "收收味"), ("安口", "安可"),
            ("男宝", "乃宝"), ("兰老师", "乃老师"), ("蓝老师", "乃老师"),
            ("牌力的", "拍立得"), ("派利的", "拍立得"), ("派利德", "拍立得"), ("拍立的", "拍立得"), ("派丽德", "拍立得"), ("拍立德", "拍立得"), ("派利得", "拍立得"),
            ("生日例会", "生日立绘"), ("莱露德丽斯", "芙露德莉斯"), ("奈奇琳", "奶淇琳"), ("奶奇林", "奶淇琳"),
            ("静怡心动", "今日宜心动"), ("有点疑思", "有点宜思"), ("假家人", "假嘉然"), ("贾家人", "假嘉然"),
        ),
        key=lambda kv: len(kv[0]),
        reverse=True,
    )
)
_DEDUP_HOMOPHONE_LOOKUP = dict(_DEDUP_HOMOPHONE_MAP)
_DEDUP_HOMOPHONE_RE = re.compile(
    "|".join(re.escape(k) for k, _ in _DEDUP_HOMOPHONE_MAP),
    re.IGNORECASE,
)


def _count_domain_hotwords(text: str) -> int:
    if not text:
        return 0
    return len(_DOMAIN_HOTWORD_RE.findall(text))


def _homophone_dedup_key(text: str) -> str:
    norm = _norm_text(text)
    if not norm:
        return ""
    return _DEDUP_HOMOPHONE_RE.sub(
        lambda m: _DEDUP_HOMOPHONE_LOOKUP.get(m.group(0).lower(), m.group(0)),
        norm,
    )


@dataclass
class FusionStats:
    qwen_input: int = 0
    official_input: int = 0
    qwen_kept: int = 0
    official_gap_filled: int = 0
    official_singing_kept: int = 0
    official_music_dropped: int = 0
    official_foreign_music_dropped: int = 0
    official_profanity_dropped: int = 0
    singing_regions: int = 0
    speakers_inherited: int = 0
    speakers_unlabeled: int = 0
    speakers_ambiguous: int = 0
    qwen_hotword_protected: int = 0
    qwen_rescued_by_official_hotword: int = 0
    official_homophone_deduped: int = 0
    output_total: int = 0


_PURE_CJK_HOTWORD_RE = re.compile(r"^[\u4e00-\u9fff]{2,6}$")


def _fuzzy_py_token(py: str) -> str:
    s = py
    if s.startswith(("zh", "ch", "sh")):
        s = s[0] + s[2:]
    elif s.startswith("l"):
        s = "n" + s[1:]
    if s.endswith(("ang", "eng", "ing")):
        s = s[:-1]
    return s


def _rescue_qwen_hotwords_from_official(q_text: str, o_texts: Sequence[str] | str) -> Tuple[str, int]:
    """双轨同音热词择优：若同时段官方轨识别出标准领域词而 Qwen3 为等长同音错字，精准原地纠偏."""
    if not q_text or not o_texts or _lazy_pinyin is None or _PyStyle is None:
        return q_text, 0
    o_joined = o_texts if isinstance(o_texts, str) else " ".join(o_texts)
    found_hws = []
    seen_hw: set[str] = set()
    for m in _DOMAIN_HOTWORD_RE.finditer(o_joined):
        hw = m.group(0)
        if hw not in seen_hw and _PURE_CJK_HOTWORD_RE.match(hw) and hw not in q_text:
            seen_hw.add(hw)
            found_hws.append(hw)
    if not found_hws:
        return q_text, 0

    out = q_text
    rescued = 0
    for hw in found_hws:
        L = len(hw)
        hw_exact = tuple(_lazy_pinyin(hw, style=_PyStyle.NORMAL))
        hw_fuzzy = tuple(_fuzzy_py_token(p) for p in hw_exact)
        replaced_this = False
        for run_m in re.finditer(r"[\u4e00-\u9fff]{" + str(L) + r",}", out):
            run = run_m.group(0)
            run_exact = tuple(_lazy_pinyin(run, style=_PyStyle.NORMAL))
            run_fuzzy = tuple(_fuzzy_py_token(p) for p in run_exact)
            for i in range(len(run) - L + 1):
                sub = run[i : i + L]
                if sub == hw:
                    continue
                is_match = run_exact[i : i + L] == hw_exact or (L >= 3 and run_fuzzy[i : i + L] == hw_fuzzy)
                if is_match:
                    pos = run_m.start() + i
                    out = out[:pos] + hw + out[pos + L :]
                    rescued += 1
                    replaced_this = True
                    break
            if replaced_this:
                break
    return out, rescued


def _cjk_lat_counts(text: str) -> Tuple[int, int]:
    return len(_CJK_RE.findall(text or "")), len(_LATIN_RE.findall(text or ""))


def _foreign_script_counts(text: str) -> Tuple[int, int]:
    """统计日语假名与韩语谚文字符数，用于识别外语演唱并拦截 B 站 ai-zh 的纯汉字空耳乱码."""
    s = text or ""
    return len(_KANA_RE.findall(s)), len(_HANGUL_RE.findall(s))


def _is_foreign_singing_line(text: str) -> bool:
    """判定单条 Qwen3 字幕是否为日/韩外语演唱句（不把中文流行歌里的英文词如 Honey/Happy 误判为外语歌）."""
    s = text or ""
    kana, hangul = _foreign_script_counts(s)
    if kana >= 2 or hangul >= 2:
        return True
    cjk, _ = _cjk_lat_counts(s)
    if kana == 1 and cjk <= 8:
        return True
    return False


def _cjk_char_overlap_ratio(text_a: str, text_b: str) -> float:
    """衡量两段中文文本的汉字多重集重合率（用于判断 Qwen3 与官方歌词是否确实在唱同一段中文歌词）."""
    chars_a = _CJK_RE.findall(text_a or "")
    chars_b = _CJK_RE.findall(text_b or "")
    if not chars_a or not chars_b:
        return 0.0
    counts_b: Dict[str, int] = {}
    for ch in chars_b:
        counts_b[ch] = counts_b.get(ch, 0) + 1
    matched = 0
    for ch in chars_a:
        rem = counts_b.get(ch, 0)
        if rem > 0:
            matched += 1
            counts_b[ch] = rem - 1
    return matched / min(len(chars_a), len(chars_b))


def _norm_text(text: str) -> str:
    return _NORM_RE.sub("", (text or "").lower())


def _interval_overlap(a_s: float, a_e: float, b_s: float, b_e: float) -> float:
    return max(0.0, min(a_e, b_e) - max(a_s, b_s))


def fuse_qwen3_and_official_subtitles(
    qwen_subs: Sequence[Dict[str, Any]],
    official_subs: Sequence[Dict[str, Any]],
    *,
    up_name: Optional[str] = None,
    pub_date: Optional[str] = None,
    scene_type: Optional[str] = None,
    speaker_donors: Optional[Sequence[Dict[str, Any]]] = None,
) -> Tuple[List[Dict[str, Any]], FusionStats]:
    """将同一分 P 的 Qwen3 字幕与 B 站官方字幕融合为单条高质量时间轴."""
    stats = FusionStats(qwen_input=len(qwen_subs), official_input=len(official_subs))

    q_list = sorted(
        [dict(x) for x in qwen_subs if str(x.get("content") or "").strip()],
        key=lambda x: (float(x["start_sec"]), float(x["end_sec"])),
    )
    o_list = sorted(
        [dict(x) for x in official_subs if str(x.get("content") or "").strip()],
        key=lambda x: (float(x["start_sec"]), float(x["end_sec"])),
    )

    if not q_list and not o_list:
        return [], stats
    if not q_list:
        out = [dict(x, source="bilibili_ai") for x in o_list]
        stats.official_gap_filled = len(out)
        stats.output_total = len(out)
        return out, stats
    if not o_list:
        out = [
            dict(
                x,
                source=str(x.get("source"))
                if is_manual_subtitle_source(x.get("source"))
                else "asr_qwen3",
            )
            for x in q_list
        ]
        stats.qwen_kept = len(out)
        stats.output_total = len(out)
        return out, stats

    # 1. 对官方字幕中的 ♪ 音乐行按 <= 8s 且中间无连续口语插话聚类，区分“真实中文演唱”与“BGM 乱码幻觉”
    music_idxs = [i for i, s in enumerate(o_list) if "♪" in str(s.get("content") or "")]
    m_clusters: List[List[int]] = []
    for i in music_idxs:
        if m_clusters:
            prev_i = m_clusters[-1][-1]
            gap_sec = float(o_list[i]["start_sec"]) - float(o_list[prev_i]["end_sec"])
            # 若两条 ♪ 之间存在 >= 2 条非音乐口语插话且总时长 >= 5s，或间隔 > 8s，拆开避免吞掉歌间聊天
            interlude_lines = [
                o_list[k]
                for k in range(prev_i + 1, i)
                if "♪" not in str(o_list[k].get("content") or "")
            ]
            interlude_dur = sum(
                max(0.0, float(x["end_sec"]) - float(x["start_sec"])) for x in interlude_lines
            )
            if gap_sec <= 8.0 and not (len(interlude_lines) >= 2 and interlude_dur >= 5.0):
                m_clusters[-1].append(i)
                continue
        m_clusters.append([i])

    valid_music_idx: set[int] = set()
    singing_regions: List[Tuple[float, float]] = []

    # 1.1 先统计每个 ♪ 簇的字符分布及重叠 Qwen3 语种特征，识别“外语演唱（日/韩/英）”簇，
    #     防止 B 站官方中文单语 ai-zh 把整首日语/韩语歌唱成纯汉字空耳乱码后反向覆盖 Qwen3 主轨。
    cluster_infos: List[Dict[str, Any]] = []
    for cl in m_clusters:
        txt = " ".join(str(o_list[i]["content"]).replace("♪", "").strip() for i in cl)
        cjk, lat = _cjk_lat_counts(txt)
        o_kana, o_hangul = _foreign_script_counts(txt)
        total = cjk + lat
        cjk_ratio = (cjk / total) if total > 0 else 0.0
        s0 = float(o_list[cl[0]]["start_sec"])
        e0 = float(o_list[cl[-1]]["end_sec"])

        q_in = [q for q in q_list if float(q["end_sec"]) > s0 and float(q["start_sec"]) < e0]
        q_near = [
            q for q in q_list if float(q["end_sec"]) > (s0 - 3.0) and float(q["start_sec"]) < (e0 + 3.0)
        ]
        q_cjk = sum(_cjk_lat_counts(str(q["content"]))[0] for q in q_in)
        q_kana = sum(_foreign_script_counts(str(q["content"]))[0] for q in q_near)
        q_hangul = sum(_foreign_script_counts(str(q["content"]))[1] for q in q_near)
        q_foreign_lines = sum(1 for q in q_near if _is_foreign_singing_line(str(q["content"])))
        q_effective = q_cjk + sum(sum(_foreign_script_counts(str(q["content"]))) for q in q_in)

        q_in_txt = " ".join(str(q["content"]) for q in q_in)
        zh_consensus = (
            q_kana == 0
            and q_hangul == 0
            and q_cjk >= 12
            and _cjk_char_overlap_ratio(q_in_txt, txt) >= 0.30
        )
        direct_foreign = (
            (q_kana >= 3 or q_hangul >= 3)
            or q_foreign_lines >= 2
            or (q_kana >= 1 and (q_kana + q_hangul) >= 2 and q_cjk < 25)
            or (o_kana + o_hangul >= 2)
        )
        cluster_infos.append(
            {
                "cl": cl,
                "s0": s0,
                "e0": e0,
                "cjk": cjk,
                "lat": lat,
                "cjk_ratio": cjk_ratio,
                "q_in": q_in,
                "q_cjk": q_cjk,
                "q_kana": q_kana,
                "q_hangul": q_hangul,
                "q_foreign_lines": q_foreign_lines,
                "q_effective": q_effective,
                "zh_consensus": zh_consensus,
                "is_foreign": bool(direct_foreign and not zh_consensus),
            }
        )

    # 1.2 同一首歌的多个 ♪ 簇（中间仅隔 <=45s 纯伴奏间奏、无连续中文口语聊天）联动判定：
    #     若其中任意段落已确认属于日/韩/外语演唱，则将同曲其余无中文共识的间奏前后簇一并判为外语空耳并拦截。
    song_groups: List[List[int]] = []
    for c_idx, info in enumerate(cluster_infos):
        if song_groups:
            prev_info = cluster_infos[song_groups[-1][-1]]
            gap_s = info["s0"] - prev_info["e0"]
            if gap_s <= 45.0:
                mid_spoken_o = [
                    o
                    for o in o_list
                    if "♪" not in str(o.get("content") or "")
                    and float(o["start_sec"]) >= prev_info["e0"]
                    and float(o["end_sec"]) <= info["s0"]
                ]
                mid_spoken_q = [
                    q
                    for q in q_list
                    if not _is_foreign_singing_line(str(q.get("content") or ""))
                    and float(q["start_sec"]) >= prev_info["e0"]
                    and float(q["end_sec"]) <= info["s0"]
                ]
                mid_zh_chars = max(
                    sum(_cjk_lat_counts(str(x["content"]))[0] for x in mid_spoken_o),
                    sum(_cjk_lat_counts(str(x["content"]))[0] for x in mid_spoken_q),
                )
                mid_zh_lines = max(len(mid_spoken_o), len(mid_spoken_q))
                if mid_zh_chars < 20 and mid_zh_lines <= 2:
                    song_groups[-1].append(c_idx)
                    continue
        song_groups.append([c_idx])

    for grp in song_groups:
        grp_s0 = cluster_infos[grp[0]]["s0"]
        grp_e0 = cluster_infos[grp[-1]]["e0"]
        # 联合检查整首歌跨度 [grp_s0 - 1.5s, grp_e0 + 1.5s] 内的 Qwen3 字幕（含落在两个 ♪ 簇间奏缝隙中的日语/韩语行，
        # 同时控制边界仅 ±1.5s，避免歌前/歌后随口说的“ありがとう”误伤紧邻中文歌）
        grp_q = [
            q
            for q in q_list
            if float(q["end_sec"]) > (grp_s0 - 1.5) and float(q["start_sec"]) < (grp_e0 + 1.5)
        ]
        grp_kana = sum(_foreign_script_counts(str(q["content"]))[0] for q in grp_q)
        grp_hangul = sum(_foreign_script_counts(str(q["content"]))[1] for q in grp_q)
        grp_foreign_lines = sum(1 for q in grp_q if _is_foreign_singing_line(str(q["content"])))
        grp_foreign = any(cluster_infos[k]["is_foreign"] for k in grp) or (
            (grp_kana >= 3 or grp_hangul >= 3) or grp_foreign_lines >= 2
        )
        if grp_foreign and ((grp_kana + grp_hangul) >= 3 or grp_foreign_lines >= 2 or any(cluster_infos[k]["is_foreign"] for k in grp)):
            for k in grp:
                if not cluster_infos[k]["zh_consensus"]:
                    cluster_infos[k]["is_foreign"] = True

    # 1.3 逐簇决定是否采纳官方中文演唱轨，并剔除簇内单字残片与间奏边缘短幻觉（如 `♪ 声东 ♪`）
    for info in cluster_infos:
        cl = info["cl"]
        cjk = info["cjk"]
        cjk_ratio = info["cjk_ratio"]
        s0, e0 = info["s0"], info["e0"]
        q_in = info["q_in"]
        q_effective = info["q_effective"]

        if info["is_foreign"]:
            stats.official_music_dropped += len(cl)
            stats.official_foreign_music_dropped += len(cl)
            continue

        # 按词等价权重折算英文拉丁字母（1 个英文词 ≈ 3.6 字母 ≈ 1 个中文词单元），
        # 避免《困就不起来》等中英混唱原创曲因英文副歌字母数偏高被误判为纯英文 BGM 而整首丢弃
        lat = info["lat"]
        eff_total = cjk + lat * 0.28
        eff_cjk_ratio = (cjk / eff_total) if eff_total > 0 else 0.0
        is_valid_zh_music = (
            (cjk >= 6 and eff_cjk_ratio >= 0.72)
            or (len(cl) >= 2 and cjk >= 10 and eff_cjk_ratio >= 0.65)
            or (len(cl) >= 4 and cjk >= 35 and eff_cjk_ratio >= 0.55)
        )
        is_bilingual_zh_song = bool(is_valid_zh_music and len(cl) >= 4 and cjk >= 35)
        # 仅当官方演唱歌词覆盖明显优于 Qwen3 时才由官方接管该演唱区，避免歌回里 Qwen3 识别更全反被降级
        override_q = (
            is_valid_zh_music
            and len(cl) >= 3
            and cjk >= 25
            and (cjk >= q_effective * 1.15 or (q_effective < 40 and cjk >= 60))
        )

        if is_valid_zh_music:
            for pos, i in enumerate(cl):
                os_i = float(o_list[i]["start_sec"])
                oe_i = float(o_list[i]["end_sec"])
                lc, ll = _cjk_lat_counts(str(o_list[i]["content"]))
                gaps_neighbor: List[float] = []
                if pos > 0:
                    gaps_neighbor.append(max(0.0, os_i - float(o_list[cl[pos - 1]]["end_sec"])))
                if pos + 1 < len(cl):
                    gaps_neighbor.append(max(0.0, float(o_list[cl[pos + 1]]["start_sec"]) - oe_i))
                min_gap = min(gaps_neighbor) if gaps_neighbor else float("inf")

                # 中英混唱中文曲（如《困就不起来》）内部合法的英文副歌句予以保留
                if is_bilingual_zh_song and lc == 0 and ll >= 4 and min_gap <= 6.0:
                    valid_music_idx.add(i)
                    continue

                # 拦截间奏边缘孤立的 1~2 字幻觉行（如贝斯 Solo 中的 `♪ 声东 ♪`）及孤立单字残片（如 `♪ 为 ♪`）
                if lc <= 1 and (ll > 0 or min_gap > 0.5):
                    stats.official_music_dropped += 1
                    continue
                if lc <= 2 and min_gap >= 5.0:
                    has_q_ov = any(
                        float(q["end_sec"]) > os_i and float(q["start_sec"]) < oe_i for q in q_in
                    )
                    if not has_q_ov:
                        stats.official_music_dropped += 1
                        continue
                if lc >= 2 or (lc >= 1 and ll == 0):
                    cleaned_m = clean_subtitle_text(
                        str(o_list[i].get("content") or ""),
                        up_name=up_name,
                        pub_date=pub_date,
                    )
                    if is_noise_line(cleaned_m) or is_official_profanity_hallucination(cleaned_m):
                        stats.official_music_dropped += 1
                        if is_official_profanity_hallucination(cleaned_m):
                            stats.official_profanity_dropped += 1
                        continue
                    valid_music_idx.add(i)
                else:
                    stats.official_music_dropped += 1
        else:
            stats.official_music_dropped += len(cl)

        if override_q:
            singing_regions.append((s0, e0))

    stats.singing_regions = len(singing_regions)

    def _in_singing_region(s: float, e: float) -> bool:
        mid = 0.5 * (s + e)
        dur = max(0.01, e - s)
        for rs, re_ in singing_regions:
            if rs <= mid <= re_:
                return True
            if _interval_overlap(s, e, rs, re_) / dur >= 0.5:
                return True
        return False

    # 2. 主轨：保留所有常规口语 Qwen3 字幕；
    #    即使落在官方中文演唱覆盖区内，也做逐句精判：
    #      - 若该句实际未被官方有效 ♪ 行覆盖（歌间短插话），保留 Qwen3；
    #      - 若 Qwen3 识别出的枝江专有名词热词数严格多于重叠官方 ♪ 行（防官方错词覆盖 Qwen3 正确结果），保留 Qwen3！
    valid_singing_music: List[Tuple[float, float, int]] = []
    for i in sorted(valid_music_idx):
        os_i, oe_i = float(o_list[i]["start_sec"]), float(o_list[i]["end_sec"])
        if _in_singing_region(os_i, oe_i):
            cleaned_o = clean_subtitle_text(
                str(o_list[i].get("content") or ""),
                up_name=up_name,
                pub_date=pub_date,
            )
            valid_singing_music.append((os_i, oe_i, _count_domain_hotwords(cleaned_o)))

    kept_q: List[Dict[str, Any]] = []
    for q in q_list:
        qs, qe = float(q["start_sec"]), float(q["end_sec"])
        q_is_manual = is_manual_subtitle_source(q.get("source"))
        if not q_is_manual and _in_singing_region(qs, qe):
            q_dur = max(0.05, qe - qs)
            ov_music = [
                (ms, me, m_hot)
                for ms, me, m_hot in valid_singing_music
                if me > qs and ms < qe
            ]
            music_ov = sum(_interval_overlap(qs, qe, ms, me) for ms, me, _ in ov_music)
            if (music_ov / q_dur) < 0.25:
                # 歌间插话未被官方 ♪ 行覆盖：保留 Qwen3 更高精度口语
                pass
            else:
                q_raw_content = str(q.get("content") or "")
                if _is_foreign_singing_line(q_raw_content):
                    # Qwen3 识别出真实日/韩/英文外语歌词：绝不被官方中文音译 ♪ 行覆盖
                    pass
                else:
                    q_cleaned = clean_subtitle_text(
                        q_raw_content,
                        up_name=up_name,
                        pub_date=pub_date,
                    )
                    q_hot = _count_domain_hotwords(q_cleaned)
                    m_hot_total = sum(m_hot for _, _, m_hot in ov_music)
                    if q_hot > m_hot_total:
                        # Qwen3 命中了官方未识出的专有名词热词：绝不被官方错词覆盖
                        stats.qwen_hotword_protected += 1
                    else:
                        continue
        item = dict(q)
        item["source"] = str(q.get("source")) if q_is_manual else FUSED_SUBTITLE_SOURCE
        item["_origin"] = "manual" if q_is_manual else "qwen3"
        item["_is_manual"] = q_is_manual
        kept_q.append(item)
    stats.qwen_kept = len(kept_q)

    # 2.5 双轨同音热词择优：利用同时段非音乐官方轨中命中的标准领域词，
    #     对 Qwen3 轨中的等长同音错字做安全原地纠偏（如 Qwen3「例会图/小白猫」<- 官方「立绘图/小白毛」）。
    o_spoken_idx = [
        (
            float(o["start_sec"]),
            float(o["end_sec"]),
            clean_subtitle_text(str(o.get("content") or ""), up_name=up_name, pub_date=pub_date),
        )
        for o in o_list
        if "♪" not in str(o.get("content") or "") and str(o.get("content") or "").strip()
    ]
    o_sp_starts = [x[0] for x in o_spoken_idx]
    o_sp_max_dur = max((max(0.0, x[1] - x[0]) for x in o_spoken_idx), default=0.0)
    if o_spoken_idx:
        for item in kept_q:
            if item.get("_is_manual"):
                continue
            qs, qe = float(item["start_sec"]), float(item["end_sec"])
            q_dur = max(0.05, qe - qs)
            lo = bisect.bisect_left(o_sp_starts, qs - o_sp_max_dur - 0.5)
            hi = bisect.bisect_right(o_sp_starts, qe + 0.5)
            ov_o_texts: List[str] = []
            for k in range(lo, hi):
                os_, oe, o_txt = o_spoken_idx[k]
                if not o_txt:
                    continue
                ov = _interval_overlap(qs, qe, os_, oe)
                o_dur = max(0.05, oe - os_)
                if ov >= 0.40 or (ov / min(q_dur, o_dur)) >= 0.45:
                    ov_o_texts.append(o_txt)
            if ov_o_texts:
                q_clean = clean_subtitle_text(
                    str(item.get("content") or ""),
                    up_name=up_name,
                    pub_date=pub_date,
                )
                rescued_txt, n_fix = _rescue_qwen_hotwords_from_official(q_clean, ov_o_texts)
                if n_fix > 0:
                    item["content"] = rescued_txt
                    stats.qwen_rescued_by_official_hotword += n_fix

    # 预建 Qwen3 索引（bisect 加速），确保 4~6 小时超长团播也能毫秒级完成融合
    q_starts = [float(q["start_sec"]) for q in kept_q]
    q_max_dur = max((max(0.0, float(q["end_sec"]) - float(q["start_sec"])) for q in kept_q), default=0.0)

    def _query_q_window(win_s: float, win_e: float) -> List[Dict[str, Any]]:
        if not kept_q:
            return []
        lo = bisect.bisect_left(q_starts, win_s - q_max_dur)
        hi = bisect.bisect_right(q_starts, win_e)
        return [
            kept_q[k]
            for k in range(lo, hi)
            if float(kept_q[k]["end_sec"]) >= win_s and float(kept_q[k]["start_sec"]) <= win_e
        ]

    def _overlaps_manual_edit(os_: float, oe: float, nearby: Sequence[Dict[str, Any]]) -> bool:
        """若官方字幕落在人工精校行的时间保护带内，直接跳过以防偏移的官方误识行与人工稿并存."""
        dur = max(0.05, oe - os_)
        o_mid = 0.5 * (os_ + oe)
        for q in nearby:
            if not q.get("_is_manual"):
                continue
            qs, qe = float(q["start_sec"]), float(q["end_sec"])
            ov = _interval_overlap(os_, oe, qs, qe)
            if ov >= 0.25 or (ov / dur) >= 0.20 or (qs - 0.45 <= o_mid <= qe + 0.45):
                return True
        return False

    # 2.5 构建两类“无 ♪ 官方 BGM 空耳拦截带”：
    #     (a) Qwen3 外语演唱/BGM 时间带（日/韩假名谚文行，或连续纯英文歌行）：拦截同窗口内不带 ♪ 的 ai-zh 空耳补漏；
    #     (b) 早期无 ♪ 官方字幕中的连续外语/破损拉丁乱码簇（如 2022 年 3D 舞蹈日语 BGM 被 ai-zh 整段空耳成中英乱码）：
    #         同一簇内夹在拉丁空耳锚点之间的纯汉字乱码行（如“你也s路痴太迟”“麦当劳的甜蜜安排...”）一并拦截。
    def _is_q_english_singing_line(text: str) -> bool:
        cjk_q, lat_q = _cjk_lat_counts(text)
        return lat_q >= 10 and cjk_q == 0 and _count_domain_hotwords(text) == 0

    def _q_non_foreign_cjk_between(t0: float, t1: float) -> int:
        if t1 <= t0:
            return 0
        mid_qs = _query_q_window(t0, t1)
        total_cjk = 0
        for mq in mid_qs:
            ms, me = float(mq["start_sec"]), float(mq["end_sec"])
            if ms < t0 or me > t1:
                continue
            mtxt = str(mq.get("content") or "")
            if _is_foreign_singing_line(mtxt) or _is_q_english_singing_line(mtxt):
                continue
            total_cjk += _cjk_lat_counts(mtxt)[0]
        return total_cjk

    foreign_q_spans: List[Tuple[float, float, bool]] = []
    for q in kept_q:
        qtxt = str(q.get("content") or "")
        if _is_foreign_singing_line(qtxt):
            foreign_q_spans.append((float(q["start_sec"]), float(q["end_sec"]), True))
        elif _is_q_english_singing_line(qtxt):
            foreign_q_spans.append((float(q["start_sec"]), float(q["end_sec"]), False))

    foreign_q_regions: List[Tuple[float, float]] = []
    if foreign_q_spans:
        fq_clusters: List[List[Tuple[float, float, bool]]] = []
        for sp in foreign_q_spans:
            if fq_clusters:
                prev_end = fq_clusters[-1][-1][1]
                if (sp[0] - prev_end) <= 25.0 and _q_non_foreign_cjk_between(prev_end, sp[0]) < 15:
                    fq_clusters[-1].append(sp)
                    continue
            fq_clusters.append([sp])
        for fcl in fq_clusters:
            has_cjk_foreign = any(is_jk for _, _, is_jk in fcl)
            if has_cjk_foreign or len(fcl) >= 2:
                foreign_q_regions.append((fcl[0][0] - 2.5, fcl[-1][1] + 2.5))

    unmarked_bgm_regions: List[Tuple[float, float]] = []
    o_bgm_anchors: List[Tuple[float, float, int]] = []
    for o in o_list:
        oc = str(o.get("content") or "")
        if "♪" in oc or not _is_unmarked_official_bgm_anchor(oc):
            continue
        os_, oe = float(o["start_sec"]), float(o["end_sec"])
        ov_q = _query_q_window(os_ - 0.5, oe + 0.5)
        has_zh_q = any(
            not _is_foreign_singing_line(str(q.get("content") or ""))
            and _cjk_lat_counts(str(q.get("content") or ""))[0] >= 2
            and _interval_overlap(os_, oe, float(q["start_sec"]), float(q["end_sec"])) >= 0.30
            for q in ov_q
        )
        if has_zh_q:
            continue
        _, lat_o = _cjk_lat_counts(oc)
        o_bgm_anchors.append((os_, oe, lat_o))

    if o_bgm_anchors:
        bgm_clusters: List[List[Tuple[float, float, int]]] = []
        for anc in o_bgm_anchors:
            if bgm_clusters:
                prev_end = bgm_clusters[-1][-1][1]
                if (anc[0] - prev_end) <= 35.0 and _q_non_foreign_cjk_between(prev_end, anc[0]) < 15:
                    bgm_clusters[-1].append(anc)
                    continue
            bgm_clusters.append([anc])
        for bcl in bgm_clusters:
            total_lat = sum(x[2] for x in bcl)
            span_ok = (len(bcl) >= 3) or (
                len(bcl) >= 2 and total_lat >= 35 and (bcl[-1][0] - bcl[0][1]) <= 25.0
            )
            if span_ok:
                unmarked_bgm_regions.append((bcl[0][0] - 1.5, bcl[-1][1] + 1.5))

    def _in_suppressed_bgm_region(s: float, e: float) -> bool:
        mid = 0.5 * (s + e)
        for rs, re_ in foreign_q_regions:
            if rs <= mid <= re_:
                return True
        for rs, re_ in unmarked_bgm_regions:
            if rs <= mid <= re_:
                return True
        return False

    # 3. 补齐层：
    #    - 在官方中文演唱覆盖区内：采用官方有效演唱/歌词行（但不覆盖已被热词/插话/人工精校护栏保留的 Qwen3 行）；
    #    - 非音乐行（含歌间插话与普通口语区）：统一做时间重叠 + 文本/同音去重 + 粗口幻觉拦截，严防官方错词重复污染 Qwen3 主轨。
    rescued_o: List[Dict[str, Any]] = []
    for idx, o in enumerate(o_list):
        os_, oe = float(o["start_sec"]), float(o["end_sec"])
        content = str(o.get("content") or "")
        is_music = "♪" in content

        if is_music:
            if idx not in valid_music_idx:
                continue
            ov_q = _query_q_window(os_ - 0.5, oe + 0.5)
            if _overlaps_manual_edit(os_, oe, ov_q):
                continue
            ov = sum(_interval_overlap(os_, oe, float(q["start_sec"]), float(q["end_sec"])) for q in ov_q)
            dur = max(0.05, oe - os_)
            if _in_singing_region(os_, oe):
                # 若该时间段已被受保护的 Qwen3 正确热词/插话行覆盖，则跳过劣质官方 ♪ 行
                if (ov / dur) >= 0.30 or ov >= 0.65:
                    continue
                item = dict(o)
                item["source"] = FUSED_SUBTITLE_SOURCE
                item["_origin"] = "official_singing"
                rescued_o.append(item)
                stats.official_singing_kept += 1
                continue
            # 演唱覆盖区之外的零星有效中文 ♪ 行：仅在 Qwen3 完全无覆盖时补入
            if ov / dur < 0.15:
                item = dict(o)
                item["source"] = FUSED_SUBTITLE_SOURCE
                item["_origin"] = "official_singing"
                rescued_o.append(item)
                stats.official_singing_kept += 1
            continue

        # 非音乐口语行（无论是否在演唱区内，均严格尊重已保留的 Qwen3 主轨，绝不覆盖 Qwen3 口语）
        dur = max(0.05, oe - os_)
        nearby_q = _query_q_window(os_ - 2.5, oe + 2.5)
        if _overlaps_manual_edit(os_, oe, nearby_q):
            continue
        ov = sum(_interval_overlap(os_, oe, float(q["start_sec"]), float(q["end_sec"])) for q in nearby_q)
        if (ov / dur) >= 0.30 or ov >= 0.65:
            continue

        # 先按词表纠错再检查粗口/怪话幻觉防火墙：可修复的空耳（如 打死给的->たすけて）照常纠偏，
        # 无法修复的官方粗口/低俗幻觉（如 我他妈从热门滑的呀 / 天尼玛 / 卧槽 / 干屁眼 / 我你吗）直接拦截不污染融合稿
        o_cleaned = clean_subtitle_text(content, up_name=up_name, pub_date=pub_date)
        if is_noise_line(o_cleaned):
            continue
        if is_official_profanity_hallucination(o_cleaned):
            stats.official_profanity_dropped += 1
            continue
        if _count_domain_hotwords(o_cleaned) == 0 and (
            is_official_broken_latin_gibberish(content) or _in_suppressed_bgm_region(os_, oe)
        ):
            stats.official_music_dropped += 1
            stats.official_foreign_music_dropped += 1
            continue

        raw_o_norm = _norm_text(content)
        o_norm = _norm_text(o_cleaned)
        if not o_norm:
            continue
        o_canon = _homophone_dedup_key(o_cleaned)
        o_rewritten = bool(raw_o_norm and raw_o_norm != o_norm)

        # 检查是否完全包覆了时间轴内的某条 Qwen3 短句（避免官方长框包住 Qwen3 短句造成双行时间重叠，
        # 如官方 "我C"(3578.46-3580.10) 包住 Qwen3 "我开。"(3578.70-3579.18)，或 "我好HOMI" 包住残片 "咪。"）
        encloses_solid_q = False
        enclosed_frag_qs: List[Dict[str, Any]] = []
        for q in nearby_q:
            qs, qe = float(q["start_sec"]), float(q["end_sec"])
            q_dur = max(0.05, qe - qs)
            q_ov = _interval_overlap(os_, oe, qs, qe)
            if (q_ov / q_dur) >= 0.75:
                q_norm_len = len(_norm_text(str(q.get("content") or "")))
                if q.get("_is_manual") or q_norm_len >= 2:
                    encloses_solid_q = True
                    break
                elif q_norm_len <= 1 and len(o_norm) >= 3:
                    enclosed_frag_qs.append(q)
        if encloses_solid_q:
            continue

        is_dup = False
        is_homophone_dup = False
        if nearby_q:
            q_cleaned_list = [
                str(q.get("content") or "")
                if q.get("_is_manual")
                else clean_subtitle_text(str(q.get("content") or ""), up_name=up_name, pub_date=pub_date)
                for q in nearby_q
                if not q.get("_superseded")
            ]
            combined_q_norm = "".join(_norm_text(qc_txt) for qc_txt in q_cleaned_list)
            combined_q_canon = "".join(_homophone_dedup_key(qc_txt) for qc_txt in q_cleaned_list)
            if len(o_norm) >= 3 and o_norm in combined_q_norm:
                is_dup = True
                if o_rewritten and raw_o_norm not in combined_q_norm:
                    is_homophone_dup = True
            elif len(o_canon) >= 3 and o_canon in combined_q_canon:
                is_dup = True
                is_homophone_dup = True
            else:
                for qc_txt in q_cleaned_list:
                    qn = _norm_text(qc_txt)
                    if not qn:
                        continue
                    # 子串包含或高相似度视为重复句
                    if len(o_norm) >= 4 and (o_norm in qn or qn in o_norm):
                        is_dup = True
                        if o_rewritten and raw_o_norm not in qn and qn not in raw_o_norm:
                            is_homophone_dup = True
                        break
                    if difflib.SequenceMatcher(None, o_norm, qn).ratio() >= 0.58:
                        is_dup = True
                        if o_rewritten and difflib.SequenceMatcher(None, raw_o_norm, qn).ratio() < 0.58:
                            is_homophone_dup = True
                        break
                    # 同音热词折叠后去重（防“家人跑了”与“嘉然跑了”、“假心它能飞”与“嘉心糖能飞”因时间略偏而并存）
                    qc = _homophone_dedup_key(qc_txt)
                    if qc and (
                        (len(o_canon) >= 4 and (o_canon in qc or qc in o_canon))
                        or difflib.SequenceMatcher(None, o_canon, qc).ratio() >= 0.65
                    ):
                        is_dup = True
                        is_homophone_dup = True
                        break
        if is_dup:
            if is_homophone_dup:
                stats.official_homophone_deduped += 1
            continue

        # 若官方补漏行完整覆盖了 Qwen3 孤立单字残片（如 "我好HOMI" 包住 "咪。"），标记替换该残片避免时间重叠
        for frag_q in enclosed_frag_qs:
            frag_q["_superseded"] = True

        # 轻微裁剪边界，防止与紧邻 Qwen3 行重叠
        adj_s, adj_e = os_, oe
        for q in nearby_q:
            if q.get("_superseded"):
                continue
            qs, qe = float(q["start_sec"]), float(q["end_sec"])
            if qs <= adj_s < qe:
                adj_s = qe
            if qs < adj_e <= qe:
                adj_e = qs
        if adj_e < adj_s:
            adj_s, adj_e = os_, oe

        item = dict(o)
        item["start_sec"] = adj_s
        item["end_sec"] = adj_e
        item["source"] = FUSED_SUBTITLE_SOURCE
        item["_origin"] = "official_singing" if _in_singing_region(os_, oe) else "official_gap"
        rescued_o.append(item)
        if _in_singing_region(os_, oe):
            stats.official_singing_kept += 1
        else:
            stats.official_gap_filled += 1

    # 4. 合并清洗、标准化与去重
    active_q = [q for q in kept_q if not q.get("_superseded")]
    stats.qwen_kept = len(active_q)
    merged = active_q + rescued_o
    merged.sort(key=lambda x: (float(x["start_sec"]), float(x["end_sec"])))

    # 5. 从已有声纹标注的源轨按时间重叠投影继承 speaker_name / speaker_conf，避免单播场次重复跑声纹
    donors = sorted(
        [
            (
                float(d["start_sec"]),
                float(d["end_sec"]),
                str(d.get("speaker_name") or "").strip(),
                float(d.get("speaker_conf") or 0.0),
            )
            for d in (*q_list, *o_list, *(speaker_donors or ()))
            if str(d.get("speaker_name") or "").strip()
        ],
        key=lambda x: (x[0], x[1]),
    )
    d_starts = [d[0] for d in donors]
    d_max_dur = max((max(0.0, d[1] - d[0]) for d in donors), default=0.0)
    solo_members = {"嘉然", "贝拉", "乃琳", "向晚", "心宜", "思诺"}
    eff_scene = str(scene_type or "").strip().lower()
    solo_fallback_spk = str(up_name or "").strip() if (eff_scene == "solo" and str(up_name or "").strip() in solo_members) else ""

    final_rows: List[Dict[str, Any]] = []
    seen: set[Tuple[float, float, str]] = set()
    for item in merged:
        item_is_manual = bool(item.get("_is_manual"))
        if item_is_manual:
            text = str(item.get("content") or "").strip()
        else:
            text = clean_subtitle_text(
                str(item.get("content") or ""),
                up_name=up_name,
                pub_date=pub_date,
            )
        if not text or (not item_is_manual and is_noise_line(text)):
            continue
        s_sec, e_sec = normalize_timestamp(item.get("start_sec", 0.0), item.get("end_sec", 0.0))
        if e_sec <= s_sec:
            e_sec = round(s_sec + max(0.3, min(2.0, len(text) * 0.2)), 2)
        key = (s_sec, e_sec, text)
        if key in seen:
            continue
        seen.add(key)

        spk = str(item.get("speaker_name") or "").strip()
        conf = float(item.get("speaker_conf") or 0.0)
        if not spk and donors:
            lo = bisect.bisect_left(d_starts, s_sec - d_max_dur - 1.5)
            hi = bisect.bisect_right(d_starts, e_sec + 1.5)
            ov_by_spk: Dict[str, Tuple[float, float]] = {}
            nearest_spk = ""
            nearest_conf = 0.0
            nearest_dist = 1.51
            for k in range(lo, hi):
                ds, de, dspk, dconf = donors[k]
                ov = _interval_overlap(s_sec, e_sec, ds, de)
                if ov > 0.0:
                    prev_ov, prev_c = ov_by_spk.get(dspk, (0.0, 0.0))
                    ov_by_spk[dspk] = (prev_ov + ov, max(prev_c, dconf))
                else:
                    dist = min(abs(s_sec - de), abs(ds - e_sec))
                    if dist < nearest_dist:
                        nearest_dist = dist
                        nearest_spk = dspk
                        nearest_conf = dconf
            if ov_by_spk:
                if len(ov_by_spk) >= 2:
                    stats.speakers_ambiguous += 1
                best_spk, (_, best_c) = max(ov_by_spk.items(), key=lambda kv: (kv[1][0], kv[1][1]))
                spk = best_spk
                conf = round(best_c, 4)
                stats.speakers_inherited += 1
            elif nearest_spk:
                spk = nearest_spk
                conf = round(nearest_conf * 0.9, 4)
                stats.speakers_inherited += 1
            elif solo_fallback_spk:
                spk = solo_fallback_spk
                conf = 0.65
                stats.speakers_inherited += 1

        if not spk:
            stats.speakers_unlabeled += 1

        final_rows.append(
            {
                "start_sec": s_sec,
                "end_sec": e_sec,
                "content": text,
                "speaker_name": spk,
                "speaker_conf": conf,
                "source": str(item.get("source")) if item_is_manual else FUSED_SUBTITLE_SOURCE,
            }
        )

    stats.output_total = len(final_rows)
    return final_rows, stats
