"""Static invariants and regression guards for config/correction_rules.json."""

from __future__ import annotations

import json
import re
from collections import Counter

from zhijiang_corpus.normalizer import (
    DEFAULT_RULES_PATH,
    apply_domain_corrections,
    load_rules,
)

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_REGEX_META_RE = re.compile(r"[\\\(\)\[\]\?\*\+\{\}\^\$\.]")


def _load_raw_rules() -> dict:
    return json.loads(DEFAULT_RULES_PATH.read_text(encoding="utf-8"))


def test_replace_rules_schema_and_probes():
    raw = _load_raw_rules()
    rules = raw.get("replace_rules", [])
    assert len(rules) > 0

    id_counts = Counter(r["id"] for r in rules)
    dup_ids = [rid for rid, cnt in id_counts.items() if cnt > 1]
    assert not dup_ids, f"Duplicate rule IDs: {dup_ids}"

    missing_probes = []
    short_probes = []
    uncovered_literal_branches = []

    for r in rules:
        rid = r["id"]
        assert r.get("tier") in (1, 2), f"Invalid tier on {rid}: {r.get('tier')}"
        assert str(r.get("target") or "").strip(), f"Empty target on {rid}"
        pat = str(r.get("pattern") or "")
        assert pat, f"Empty pattern on {rid}"

        min_d = r.get("min_pub_date")
        max_d = r.get("max_pub_date")
        if min_d:
            assert _DATE_RE.match(min_d), f"Bad min_pub_date on {rid}: {min_d}"
        if max_d:
            assert _DATE_RE.match(max_d), f"Bad max_pub_date on {rid}: {max_d}"
        if min_d and max_d:
            assert min_d <= max_d, f"min_pub_date > max_pub_date on {rid}"

        probes = [str(p).strip() for p in r.get("fts_probes", []) if str(p).strip()]
        if not probes:
            missing_probes.append(rid)
        for pr in probes:
            if len(pr) <= 1:
                short_probes.append((rid, pr))

        if not _REGEX_META_RE.search(pat):
            probes_l = [pr.lower() for pr in probes]
            alts = [a.strip() for a in pat.split("|") if a.strip()]
            uncovered = [a for a in alts if not any(pr in a.lower() for pr in probes_l)]
            if uncovered:
                uncovered_literal_branches.append((rid, uncovered[:5]))

    assert not missing_probes, f"Rules missing fts_probes: {missing_probes}"
    assert not short_probes, f"Single-char fts_probes hurt FTS5 perf: {short_probes}"
    assert not uncovered_literal_branches, (
        f"Literal branches uncovered by fts_probes: {uncovered_literal_branches[:10]}"
    )


def test_replace_rules_no_empty_match_and_no_cross_corruption():
    bundle = load_rules(DEFAULT_RULES_PATH)
    empty_matches = []
    self_mutations = []
    cross_mutations = []

    for i, r in enumerate(bundle.replace_rules):
        if r.regex.search(""):
            empty_matches.append(r.rule_id)
        once = r.regex.sub(r.target, r.target)
        if once != r.target:
            self_mutations.append((r.rule_id, r.target, once))

        for j, other in enumerate(bundle.replace_rules):
            if i == j:
                continue
            if other.regex.search(r.target):
                mut = other.regex.sub(other.target, r.target)
                if mut != r.target:
                    cross_mutations.append((r.rule_id, r.target, other.rule_id, mut))

    assert not empty_matches, f"Rules matching empty string: {empty_matches}"
    assert not self_mutations, f"Non-idempotent self-mutating targets: {self_mutations}"
    assert not cross_mutations, f"Cross-rule target corruption: {cross_mutations[:10]}"


def test_fuzzy_groups_deduplicated_and_clean():
    raw = _load_raw_rules()
    groups = raw.get("fuzzy_groups", [])
    assert len(groups) > 0

    canon_seen = {}
    dup_canonicals = []
    intra_dups = []
    too_short = []
    lower_sets = []

    for idx, grp in enumerate(groups):
        cleaned = [str(x).strip() for x in grp if str(x).strip()]
        if len(cleaned) < 2:
            too_short.append((idx, grp))
            continue
        lows = [x.lower() for x in cleaned]
        if len(set(lows)) != len(lows):
            intra_dups.append((idx, cleaned))
        canon_key = lows[0]
        if canon_key in canon_seen:
            dup_canonicals.append((cleaned[0], canon_seen[canon_key], idx))
        else:
            canon_seen[canon_key] = idx
        lower_sets.append((idx, cleaned[0], set(lows)))

    subset_groups = []
    for i, c1, s1 in lower_sets:
        for j, c2, s2 in lower_sets:
            if i != j and s1 <= s2:
                subset_groups.append((i, c1, "subset_of", j, c2))

    assert not too_short, f"Fuzzy groups with <2 entries: {too_short}"
    assert not intra_dups, f"Case-insensitive duplicates inside fuzzy group: {intra_dups}"
    assert not dup_canonicals, f"Duplicate canonical fuzzy groups: {dup_canonicals}"
    assert not subset_groups, f"Redundant subset fuzzy groups: {subset_groups}"


def test_v21_recent_audit_additions_and_protections():
    assert (
        apply_domain_corrections(
            "迎接漂泊者来到新年邦，这次重回新连帮", up_name="乃琳", pub_date="2026-12-11"
        )
        == "迎接漂泊者来到新联邦，这次重回新联邦"
    )
    assert (
        apply_domain_corrections("异剧塔终将降临这个世界", up_name="贝拉", pub_date="2026-12-05")
        == "异聚塔终将降临这个世界"
    )
    assert (
        apply_domain_corrections("处理灰领能源的越界行为", up_name="嘉然", pub_date="2026-12-11")
        == "处理灰岭能源的越界行为"
    )
    assert (
        apply_domain_corrections("在碎波时聊碎波是居民", up_name="思诺", pub_date="2026-11-29")
        == "在穗波市聊穗波市居民"
    )
    assert (
        apply_domain_corrections("我是为海伦听配音的演员", up_name="贝拉", pub_date="2026-12-05")
        == "我是为海伦汀配音的演员"
    )
    assert (
        apply_domain_corrections("海伦听到声音后回头", up_name="贝拉", pub_date="2026-12-05")
        == "海伦听到声音后回头"
    )
    assert (
        apply_domain_corrections("心宜用上星球一同款了", up_name="心宜", pub_date="2026-12-11")
        == "心宜用上心球仪同款了"
    )
    assert (
        apply_domain_corrections("与这颗星球一同诞生", up_name="思诺", pub_date="2026-08-12")
        == "与这颗星球一同诞生"
    )
    assert (
        apply_domain_corrections(
            "欢迎来到乃一工作室、奶一工作室、乃艺工作室、南一工作室、南艺工作室、我们哪一工作室",
            up_name="乃琳",
            pub_date="2023-06-30",
        )
        == "欢迎来到乃依工作室、乃依工作室、乃依工作室、乃依工作室、乃依工作室、我们乃依工作室"
    )
    assert (
        apply_domain_corrections(
            "我叫嘉然艾迟凡，也叫爱吃凡、爱迟凡、爱吃烦、艾食凡、嘉然爱吃饭和家人爱吃粉，欢迎爱吃饭同学！",
            up_name="嘉然",
            pub_date="2026-11-27",
        )
        == "我叫嘉然艾池繁，也叫艾池繁、艾池繁、艾池繁、艾池繁、嘉然艾池繁和嘉然艾池繁，欢迎艾池繁同学！"
    )
    assert (
        apply_domain_corrections(
            "小然不爱吃番茄，平时也不怎么爱吃饭，但宝宝爱吃饭团，只有家人爱吃的东西。",
            up_name="嘉然",
            pub_date="2026-11-27",
        )
        == "小然不爱吃番茄，平时也不怎么爱吃饭，但宝宝爱吃饭团，只有家人爱吃的东西。"
    )
    # v2.2 心宜纯ASR审计新增规则与误伤护栏
    assert (
        apply_domain_corrections(
            "我是来自江鱼的心宜 Fiona，大家知道我们浙江的技术一向容易出问题。",
            up_name="心宜",
            pub_date="2026-12-29",
        )
        == "我是来自枝江娱乐的心宜 Fiona，大家知道我们枝江的技术一向容易出问题。"
    )
    assert (
        apply_domain_corrections(
            "♪ 尝一口江鱼 ♪ 浙江省杭州市和浙江卫视",
            up_name="贝拉",
            pub_date="2026-03-05",
        )
        == "♪ 尝一口江鱼 ♪ 浙江省杭州市和浙江卫视"
    )
    assert (
        apply_domain_corrections(
            "当时是婆姐给了备选，驼爷说加一，正好妥妥没产能，富婆姐姐和老婆姐姐不算，稳妥妥的。",
            up_name="心宜",
            pub_date="2026-12-29",
        )
        == "当时是驼姐给了备选，驼姐说加一，正好驼驼没产能，富婆姐姐和老婆姐姐不算，稳妥妥的。"
    )
    assert (
        apply_domain_corrections(
            "今天我要看然东，最新出炉的然冬，虽然冬天很冷、嘉然冬天也要吃饭。",
            up_name="心宜",
            pub_date="2026-12-29",
        )
        == "今天我要看燃冬，最新出炉的燃冬，虽然冬天很冷、嘉然冬天也要吃饭。"
    )
    assert (
        apply_domain_corrections(
            "一包游戏牌很长，以往自己都回忆不起来；吃完一包薯片，买了一包纸巾，长此以往和比以往不同。",
            up_name="心宜",
            pub_date="2026-12-29",
        )
        == "宜宝游戏牌很长，宜宝自己都回忆不起来；吃完一包薯片，买了一包纸巾，长此以往和比以往不同。"
    )
    # v2.3 思诺歌回审计新增规则与误伤护栏
    assert (
        apply_domain_corrections(
            "沙海诺在波波间听那宝唱一人一爆炸，小鹿说谢谢小龙，小螺嗦想听黄轩老师的读上C楼和带头鸟，还有仙约电台的荣光定选。",
            up_name="思诺",
            pub_date="2026-12-30",
        )
        == "小海诺在播播间听诺宝唱易燃易爆炸，小螺说谢谢小螺，小螺说想听黄宣老师的独上C楼和呆头鸟，还有先约电台的荣光定弦。"
    )
    assert (
        apply_domain_corrections(
            "那宝宝拿着那宝石和那宝贝女儿，给小鹿咪喂饭，丝之歌事件不算做歌事，这首歌是无言独上西楼。",
            up_name="思诺",
            pub_date="2026-12-30",
        )
        == "那宝宝拿着那宝石和那宝贝女儿，给小鹿咪喂饭，丝之歌事件不算做歌势，这首歌是无言独上西楼。"
    )
    assert (
        apply_domain_corrections(
            "你不是歌是吗？想成为歌士唱苦情哥和小情哥。",
            up_name="思诺",
            pub_date="2026-12-30",
        )
        == "你不是歌势吗？想成为歌势唱苦情歌和小情歌。"
    )
    # 姐仨 vs 解散 扩展口语护栏（覆盖嘉然单播及全员真实语境，零误伤真正解散/日语/散华）
    assert (
        apply_domain_corrections(
            "即使解散没有第一时间跟上热度，现在是解散一起翻跳，还有解散的战双音乐会一日游，解散，好棒！",
            up_name="嘉然",
            pub_date="2026-12-30",
        )
        == "即使姐仨没有第一时间跟上热度，现在是姐仨一起翻跳，还有姐仨的战双音乐会一日游，姐仨，好棒！"
    )
    assert (
        apply_domain_corrections(
            "为什么要解散工会？克拉西克没有彻底解散，正式解散之前请谅解散华的所为，それじゃ今日は解散だ。",
            up_name="贝拉",
            pub_date="2026-12-30",
        )
        == "为什么要解散工会？克拉西克没有彻底解散，正式解散之前请谅解散华的所为，それじゃ今日は解散だ。"
    )
    from zhijiang_corpus.normalizer import build_fuzzy_fts_query

    _, exp_jiesan = build_fuzzy_fts_query("姐三", fuzzy=True)
    assert "姐仨" in exp_jiesan["姐三"] and "姐三个" in exp_jiesan["姐三"]
    _, exp_3d = build_fuzzy_fts_query("3D", fuzzy=True)
    assert "三D" in exp_3d["3D"]
    _, exp_5th = build_fuzzy_fts_query("5周年", fuzzy=True)
    assert "五周年" in exp_5th["5周年"]
    _, exp_ashou = build_fuzzy_fts_query("阿手", fuzzy=True)
    assert "A-SOUL" in exp_ashou["阿手"]
    # 反馈 #14：巨龙（巨楼/聚龙）与逐字母 A B C C -> ABCC
    assert (
        apply_domain_corrections(
            "那如果说巨楼想看A B C C呢？主要是巨楼他说，欢迎聚龙联系枝江娱乐，a b c c 还不算违法吗？",
            up_name="贝拉",
            pub_date="2026-05-19",
        )
        == "那如果说巨龙想看ABCC呢？主要是巨龙他说，欢迎巨龙联系枝江娱乐，ABCC 还不算违法吗？"
    )
    assert (
        apply_domain_corrections(
            "走，向巨楼，巨楼里等着，我们在聚龙湾公园集合。",
            up_name="心宜",
            pub_date="2026-12-27",
        )
        == "走，向巨楼，巨楼里等着，我们在聚龙湾公园集合。"
    )
    # v2.4 全库巡检与零命中搜索日志挖掘修复与误伤护栏
    assert (
        apply_domain_corrections(
            "我们浙江大学研毕生不要言毕喽，找带肝代干不如看超时空灰机和灰夜姬，请看 B C R，此时 B J M 和 P G M 响起，在 OPS 里调 R N B。",
            up_name="贝拉",
            pub_date="2026-05-28",
        )
        == "我们枝江大学延毕生不要延毕喽，找代肝代肝不如看超时空辉夜姬和辉夜姬，请看 VCR，此时 BGM 和 BGM 响起，在 OBS 里调 R&B。"
    )
    assert (
        apply_domain_corrections(
            "我们浙江卫视和我们浙江这边的方言，spec ops 里的灰机涂装，It's a personal thing, I'm a kid.",
            up_name="贝拉",
            pub_date="2026-05-28",
        )
        == "我们浙江卫视和我们浙江这边的方言，spec ops 里的灰机涂装，It's a personal thing, I'm a kid."
    )
    assert (
        apply_domain_corrections(
            "男老师还是一如既往强，火男老师封锁视野，喜欢男老师还是女老师，思诺是男老师。",
            up_name="乃琳",
            pub_date="2026-09-05",
        )
        == "乃老师还是一如既往强，火男老师封锁视野，喜欢男老师还是女老师，思诺是男老师。"
    )
    assert (
        apply_domain_corrections(
            "不要念那种 S C 来伤害 M C，看一下涂装 P V，这是小宜放电视和男老师放电视，A V A 懒羊羊，G A V A，P V P 和 P V P V。",
            up_name="心宜",
            pub_date="2026-02-13",
        )
        == "不要念那种 SC 来伤害 MC，看一下涂装 PV，这是小宜放映室和乃老师放映室，Ava 懒羊羊，G A V A，PVP 和 P V P V。"
    )
    from zhijiang_corpus.normalizer import expand_numeral_variants

    assert "六点三" in expand_numeral_variants("6.3")
    assert "6.3" in expand_numeral_variants("六点三")
    assert "零六号火车" in expand_numeral_variants("06号火车")
    assert "06号火车" in expand_numeral_variants("零六号火车")
    q_asoul, _ = build_fuzzy_fts_query("我们是ASOUL", fuzzy=True)
    assert '"a soul"' in q_asoul and '"我 们 是"' in q_asoul
    q_hot, _ = build_fuzzy_fts_query("hot男团", fuzzy=True)
    assert '"hot"' in q_hot and '"男 团"' in q_hot
    q_op, _ = build_fuzzy_fts_query("卧槽op", fuzzy=True)
    assert '"我 超"' in q_op and '"op"' in q_op
    q_tun, _ = build_fuzzy_fts_query("然tun的魅力", fuzzy=True)
    assert '"然 臀 的 魅 力"' in q_tun and '"然 t u n 的 魅 力"' in q_tun
    q_tian, _ = build_fuzzy_fts_query("天呐你太帅了", fuzzy=True)
    assert '"天 啊"' in q_tian and '"你 太 帅 了"' in q_tian
    q_zb, _ = build_fuzzy_fts_query("铸币吧", fuzzy=True)
    assert '"猪 鼻"' in q_zb
    q_99, _ = build_fuzzy_fts_query("奶淇琳99", fuzzy=True)
    assert '"久 久"' in q_99

    # v2.5 全库精修与防复发回归断言
    assert (
        apply_domain_corrections(
            "浙江大学习和浙江大学，这样大学延毕了；经济驼、杨小驼、吴美驼、五美驼、武美驼和山小姐、山羊姐都在。",
            up_name="心宜",
            pub_date="2026-12-30",
        )
        == "枝江大学习和枝江大学，枝江大学延毕了；经纪驼、羊小驼、舞美驼、舞美驼、舞美驼和山药姐、山药姐都在。"
    )
    assert (
        apply_domain_corrections(
            "欢迎巨狼，巨狼腾飞，感谢巨狼；定死于巨狼芬里尔之口，巨狼，把糖还给人家小孩儿，巨狼你吓人。",
            up_name="贝拉",
            pub_date="2026-12-31",
        )
        == "欢迎巨龙，巨龙腾飞，感谢巨龙；定死于巨狼芬里尔之口，巨狼，把糖还给人家小孩儿，巨狼你吓人。"
    )
    assert (
        apply_domain_corrections(
            "哎，七十是七十是谁来着？骑士将会超越光速，但是七十的邀请嘛，在七十分钟之后我抽了七十抽和卡面骑士。",
            up_name="贝拉",
            pub_date="2026-08-15",
        )
        == "哎，七实是七实是谁来着？七实将会超越光速，但是七实的邀请嘛，在七十分钟之后我抽了七十抽和卡面骑士。"
    )
    assert (
        apply_domain_corrections(
            "恋爱的过命远，要在你身边，恋爱过敏原也叫恋爱过命远；哪一老师辛苦了。",
            up_name="嘉然",
            pub_date="2027-01-01",
        )
        == "恋爱的过敏源，药在你身边，恋爱过敏源也叫恋爱过敏源；乃琳老师辛苦了。"
    )
    assert (
        apply_domain_corrections(
            "八颗石和机密大爸，不会是叔叔跑道吧？去升光临，这两只糯米可以抓，欢迎光临，好的我来变走，我们随便走走。",
            up_name="心宜",
            pub_date="2026-12-15",
        )
        == "巴克什和机密大坝，不会是叔叔跑刀吧？去升光灵，这两只噜咪可以抓，欢迎光临，好的我来变奏，我们随便走走。"
    )
    from zhijiang_corpus.asr_backfill import MEMBER_QWEN3_CONTEXT
    from zhijiang_corpus.lyric_corrector import correct_part_lyrics

    assert "多贼啦" in MEMBER_QWEN3_CONTEXT["乃琳"]
    assert "东嘎西嘎哈米嘎" in MEMBER_QWEN3_CONTEXT["乃琳"]
    assert "多谢啦" not in MEMBER_QWEN3_CONTEXT["乃琳"]
    assert "哈密瓜" not in MEMBER_QWEN3_CONTEXT["乃琳"]

    sp_new, sp_edits = correct_part_lyrics(
        [
            (10.0, 13.0, "♪ 听见玫瑰的蛊惑 ♪"),
            (13.0, 16.0, "♪ 采摘城堡的花朵 ♪"),
            (16.0, 19.0, "♪ 我故事的结局be a secrazy m啊 ♪"),
            (19.0, 22.0, "♪ 扮演最浪漫的角色 ♪"),
        ]
    )
    assert any("在故事的结局 Be a secret dreamer" in line for line in sp_new)

    # 护栏：跨行残片不能把「和你一起苏醒」错改成「和你一起 辛」
    hd_new, _ = correct_part_lyrics(
        [
            (927.2, 928.4, "♪ 你的梦境 ♪"),
            (928.4, 930.6, "♪ 和你一起苏醒 ♪"),
            (989.6, 990.8, "♪ 你的梦境 ♪"),
            (990.8, 993.1, "♪ 和你一起苏醒 ♪"),
        ]
    )
    assert hd_new[1] == "♪ 和你一起苏醒 ♪" and hd_new[3] == "♪ 和你一起苏醒 ♪"

    # 护栏：短于查询的候选片段不能把末尾「宝贝/Baby」截断
    sc_new, _ = correct_part_lyrics(
        [
            (10.0, 13.0, "又在想念些什么"),
            (13.0, 16.0, "我不想做一个傻瓜"),
            (16.0, 19.0, "天都亮了，梦该醒了，宝贝。"),
            (19.0, 22.0, "倒数计时"),
        ]
    )
    assert sc_new[2] != "天都亮了 梦该醒了" and ("Baby" in sc_new[2] or "宝贝" in sc_new[2])

    # v2.6 跨场次与多视角深挖规则及误伤护栏
    assert (
        apply_domain_corrections(
            "关注乃琳 queen、贝拉 Kira 和思诺 snow；哪林和哪琳来了，奶梨老师和奶淇老师好。",
            up_name="嘉然",
            pub_date="2026-10-09",
        )
        == "关注乃琳Queen、贝拉kira 和思诺snow；乃琳和乃琳来了，乃琳老师和乃琳老师好。"
    )
    assert (
        apply_domain_corrections(
            "贝雷爸的家贝可以搜到哦，嘉北唱点老歌吧，欢迎报名加贝斯教课，静待贝雷和近代贝蕾，风雨花与风雨画，绽放不露、绽放不容、绽放不露木，跳心跳跳投屏。",
            up_name="嘉然",
            pub_date="2026-05-15",
        )
        == "蓓蕾Bud嘉贝可以搜到哦，嘉贝唱点老歌吧，欢迎报名嘉贝私教课，静待蓓蕾和静待蓓蕾，风与花与风与花，绽放Bloom、绽放Bloom、绽放Bloom，跳心跳同频。"
    )
    assert (
        apply_domain_corrections(
            "浙江永远的快和枝江送面儿宝，我是浙江H一姐，老天坨和睁眼坨加油，我是坨，再见了。加贝莉娜和小墨笔，小狗锁，小严沙老师。",
            up_name="嘉然",
            pub_date="2026-12-11",
        )
        == "枝江永远的困和枝江聪明二宝，我是枝江HE姐，老天驼和睁眼驼加油，我是驼，再见了。嘉贝莉娜和小莫比，小钩锁，小连杀老师。"
    )
    assert (
        apply_domain_corrections(
            "结局算是B E还是H E呢？先看O P再听E D，用 Q Q 音乐，把 A B C D 全调真心，恋爱 I N G 我的 L O V E，这是 Z Z Z。",
            up_name="嘉然",
            pub_date="2026-11-01",
        )
        == "结局算是BE还是HE呢？先看OP再听ED，用 QQ 音乐，把 ABCD 全调真心，恋爱 ING 我的 LOVE，这是 ZZZ。"
    )
    assert (
        apply_domain_corrections(
            "贝雷猫和贝雷帽、八十贝雷、贝雷亚坦、曾遇上几多风雨花、绽放不一样的光芒、枝江永远的快乐、我是坨空气、a b c d e f g、Be a secret dreamer, He is a boy, 我q他对q q他。",
            up_name="贝拉",
            pub_date="2026-11-16",
        )
        == "贝雷猫和贝雷帽、八十贝雷、贝雷亚坦、曾遇上几多风雨花、绽放不一样的光芒、枝江永远的快乐、我是坨空气、a b c d e f g、Be a secret dreamer, He is a boy, 我q他对q q他。"
    )

    # v2.7 多视角拼音深挖收敛规则及误伤护栏
    assert (
        apply_domain_corrections(
            "欢迎来 B K 零七幺七星云，淘汰解撒和解杀，谢谢小人莎和小人沙老师；请看B C二和VC 啊，听M P 三、M P 四、M P 五和T X T，抽S S 二，上路播，什么其他树也都可以。",
            up_name="贝拉",
            pub_date="2026-12-26",
        )
        == "欢迎来 BK0717星云，淘汰姐仨和姐仨，谢谢小连杀和小连杀老师；请看VCR和VCR，听MP3、MP4、MP5和TXT，抽SSR，上录播，什么其他塑也都可以。"
    )
    assert (
        apply_domain_corrections(
            "穿着碎凯和穗凯打金舟杯，领取环宇琼英礼盒，在新联方见银领和银铃的大头团；玩闪愿吧噜咪心要节心耀节，打普八，丢燃烧蛋，投一个头子，请上 P T T，吃 G A B A，R P甲方不是K Y，玩P C和C S。",
            up_name="嘉然",
            pub_date="2026-12-26",
        )
        == "穿着碎铠和碎铠打今州杯，领取寰宇琼英礼盒，在新联邦见吟霖和吟霖的大头团；玩闪耀吧噜咪星愿节星愿节，打普巴，丢燃烧弹，投一个骰子，请上 PTT，吃 GABA，RP甲方不是KY，玩PC和CS。"
    )
    assert (
        apply_domain_corrections(
            "化解杀气、了解撒娇、梦碎凯旋门、一路播到今晚、MVC啊和PVC啊、在浙江这里做菜、去浙江教育局。",
            up_name="嘉然",
            pub_date="2026-12-26",
        )
        == "化解杀气、了解撒娇、梦碎凯旋门、一路播到今晚、MVC啊和PVC啊、在浙江这里做菜、去浙江教育局。"
    )

    # v2.8 异体字 幺->么、6成员直播间自称同音与经典时期深挖规则及护栏
    from zhijiang_corpus.cleaner import clean_subtitle_text

    assert clean_subtitle_text("这枪什幺子弹？怎幺这幺正式，那幺多幺离谱！", apply_corrections=False) == "这枪什么子弹？怎么这么正式，那么多么离谱！"
    assert (
        apply_domain_corrections(
            "听你宝直播才好些，以宝生日前后看，意宝就是那束光；爱你宝宝，不要在意宝，所以宝宝膝盖怎么样了？",
            up_name="心宜",
            pub_date="2026-11-21",
        )
        == "听宜宝直播才好些，宜宝生日前后看，宜宝就是那束光；爱你宝宝，不要在意宝，所以宝宝膝盖怎么样了？"
    )
    assert (
        apply_domain_corrections(
            "来宝真棒！谢谢灵宝出道日快乐，来老师太强了；数来宝和接下来老师不改。",
            up_name="乃琳",
            pub_date="2026-12-28",
        )
        == "乃宝真棒！谢谢琳宝出道日快乐，乃老师太强了；数来宝和接下来老师不改。"
    )
    assert (
        apply_domain_corrections(
            "小然还给南宝发信息，蓝比戴好了吗？人比救救；蓝宝石和人比较少不改。",
            up_name="嘉然",
            pub_date="2026-06-27",
        )
        == "小然还给乃宝发信息，然比戴好了吗？然比救救；蓝宝石和人比较少不改。"
    )
    assert (
        apply_domain_corrections(
            "万宝怎么了，不怕不怕完宝，小万生日会，小完起床了，让小丸买汉堡；章鱼小丸子、小万一和跳完宝不改。",
            up_name="向晚",
            pub_date="2023-06-12",
        )
        == "晚宝怎么了，不怕不怕晚宝，小晚生日会，小晚起床了，让小晚买汉堡；章鱼小丸子、小万一和跳完宝不改。"
    )
    assert (
        apply_domain_corrections(
            "若宝都唱过，不能造谣落宝，小若降温了；掉落宝物不改。",
            up_name="思诺",
            pub_date="2026-11-01",
        )
        == "诺宝都唱过，不能造谣诺宝，小诺降温了；掉落宝物不改。"
    )
    assert (
        apply_domain_corrections(
            "晚知道多损啊，可爱的小象玩，A B A向晚，有我们搪瓷碗们，非常适合嘉乐，浙江的话就喊子龙，收收胃，刷安口，星球乙子；向晚知道、小象玩偶、泡大肠那个搪瓷碗和A手不改。",
            up_name="嘉然",
            pub_date="2022-02-05",
        )
        == "晚指导多损啊，可爱的小向晚，Ava向晚，有我们糖瓷碗们，非常适合珈乐，枝江的话就喊子龙，收收味，刷安可，心球仪子；向晚知道、小象玩偶、泡大肠那个搪瓷碗和A手不改。"
    )

    # v2.9 异体字揺/著、跨直播间男老师/男宝、心仪的->心宜的、开场白、浙江深挖、拍立得/亲签与缩写
    assert (
        clean_subtitle_text(
            "仿佛揺荡著，同一首旋律，重复著；耳根著、心宜所著、著名和精神的动揺",
            apply_corrections=False,
        )
        == "仿佛摇荡着，同一首旋律，重复着；耳根著、心宜所著、著名和精神的动摇"
    )
    assert (
        apply_domain_corrections(
            "我去找男老师和兰老师，蓝老师下次什么时候？跟男宝说一下，贝拉和家人、假家人、cos 家人、来到浙江、浙江食堂、我们浙江人均、A m o u l、这里是A社队长、S H E、T D A、P P D、R and B、Q N A、恋爱 I N G、生日例会、莱露德丽斯，最著贤明的代行者。",
            up_name="嘉然",
            pub_date="2026-10-30",
        )
        == "我去找乃老师和乃老师，乃老师下次什么时候？跟乃宝说一下，贝拉和嘉然、假嘉然、cos 嘉然、来到枝江、枝江食堂、我们枝江人均、A-SOUL、这里是A-SOUL队长、SHE、TDA、PPT、R&B、Q&A、恋爱 ING、生日立绘、芙露德莉斯，岁主神明的代行者。"
    )
    assert (
        apply_domain_corrections(
            "欢迎来到心仪的直播间，抽心仪的青铅派利德；我是来自漳州的思诺Gladys，我是心比una的晚上好。",
            up_name="心宜",
            pub_date="2026-10-18",
        )
        == "欢迎来到心宜的直播间，抽心宜的亲签拍立得；我是来自枝江娱乐的思诺Gladys，我是心宜 Fiona的晚上好。"
    )
    assert (
        apply_domain_corrections(
            "格兰老师、魏兰老师、铁男老师、数学老师是男老师、男宝宝、寝室男宝日常、心宜不是心仪、考上心仪的大学、选到你们心仪的电影、仁义之军来到浙江，你怎敢、我们的浙江一中、十二床、穿破房顶了、HOMME加油、le homme。",
            up_name="心宜",
            pub_date="2026-10-18",
        )
        == "格兰老师、魏兰老师、铁男老师、数学老师是男老师、男宝宝、寝室男宝日常、心宜不是心仪、考上心仪的大学、选到你们心仪的电影、仁义之军来到浙江，你怎敢、我们的浙江一中、十二床、穿破房顶了、HOMME加油、le homme。"
    )
