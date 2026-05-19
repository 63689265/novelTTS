"""
小说文本解析器 v3 —— 姓氏锚定 + AI 增强混合角色识别引擎

核心架构：
1. 配对式引号匹配（""「」 + ASCII ""，正确处理嵌套）
2. 姓氏锚定人名提取（百家姓 + 停用词过滤）
3. 7 层策略级联检测（S0-S6）
4. 可选 AI 增强层（Ollama / Cloud API）

v3 改进：
- S0: 宣告模式检测，不中断继承链
- S3.5: 段落主语追踪（泛称"少女/少年"→查找段落内最近人名）
- S4: 受话人称谓提取（TITLE_RE 匹配"XX小姐/哥哥"→上一句的受话人=本句说话人）
- parse_novel() 支持 enhancer 回调做 AI 二次修正
"""

import re
from dataclasses import dataclass
from typing import Optional, List, Tuple, Callable


# ══════════════════════════════════════════════════════════════
# 1. 引号匹配 —— 配对式，正确处理嵌套
# ══════════════════════════════════════════════════════════════

DIALOG_PAIRS = [
    ('\u201c', '\u201d'),  # "" 中文弯双引号（最常见）
    ('\u300c', '\u300d'),  # 「」 日式引号
    ('\u0022', '\u0022'),  # "" ASCII 直引号
]


def find_dialog_quotes(text: str) -> List[Tuple[int, int, str]]:
    """找出所有对话引号区域（配对匹配，支持嵌套同类型引号）"""
    all_q: List[Tuple[int, int, str]] = []
    for open_q, close_q in DIALOG_PAIRS:
        all_q.extend(_find_pairs(text, open_q, close_q))
    all_q.sort(key=lambda x: x[0])
    return _dedup(all_q)


def _find_pairs(text: str, oq: str, cq: str) -> List[Tuple[int, int, str]]:
    result: List[Tuple[int, int, str]] = []
    i = 0
    while i < len(text):
        p = text.find(oq, i)
        if p < 0:
            break
        if oq == cq:
            p2 = text.find(cq, p + 1)
            if p2 >= 0:
                result.append((p, p2 + 1, text[p + 1 : p2]))
            i = (p2 + 1) if p2 >= 0 else p + 1
        else:
            depth, j = 1, p + 1
            while j < len(text) and depth > 0:
                if text[j] == oq:
                    depth += 1
                elif text[j] == cq:
                    depth -= 1
                j += 1
            if depth == 0:
                result.append((p, j, text[p + 1 : j - 1]))
            i = p + 1
    return result


def _dedup(quotes):
    out = []
    for q in quotes:
        if not out or q[0] >= out[-1][1]:
            out.append(q)
    return out


# ══════════════════════════════════════════════════════════════
# 2. 说话动词
# ══════════════════════════════════════════════════════════════

SPEAKING_VERBS = [
    # 4+ 字
    "微笑着柔声道", "低声说道", "轻声说道", "冷声说道", "沉声说道",
    "笑着说道", "哭着说道", "喃喃说道", "意兴阑珊的道",
    "苦笑着说", "冷笑着说", "大声喊道", "轻声问道",
    # 3 字
    "低声道", "轻声道", "冷声道", "沉声道", "微笑道", "苦笑道",
    "冷笑道", "大笑道", "轻笑道", "开口道", "继续道", "追问道",
    "回答道", "轻叹道", "喃喃道", "呢喃道", "叹息道",
    "补充道", "解释道", "提醒道", "告诫道", "警告道", "安慰道",
    "摇头道", "点头道", "皱眉道", "思索道", "沉吟道", "分析道",
    # 2 字
    "说道", "笑道", "叹道", "喊道", "叫道", "吼道", "哭道", "哼道",
    "怒道", "问道", "答道", "苦笑", "冷笑", "大笑", "轻笑",
    "回答", "追问", "质问", "反问", "怒吼", "嘀咕", "嘟囔",
    # 单字
    "道", "说", "问",
]

_vp = "|".join(re.escape(v) for v in SPEAKING_VERBS)
VERB_RE = re.compile(_vp)
CJK = r'\u4e00-\u9fff'


# ══════════════════════════════════════════════════════════════
# 3. 人名识别 —— 姓氏锚定 + 停用词过滤
# ══════════════════════════════════════════════════════════════

_SURNAMES = set(
    '赵钱孙李周吴郑王冯陈褚卫蒋沈韩杨朱秦尤许何吕施张'
    '孔曹严华金魏陶姜戚谢邹喻柏窦章苏潘葛范彭郎鲁韦'
    '马苗方俞任袁柳史唐薛雷贺倪汤殷罗毕郝邬安常'
    '于傅皮齐康伍余卜顾孟黄穆萧尹姚邵汪'
    '祁毛狄米贝明计伏成戴宋庞熊纪舒屈祝董梁'
    '杜阮蓝闵席季强贾路娄江童颜郭梅盛林钟徐邱'
    '骆高夏蔡田樊胡凌霍柯管卢程邢裴陆荣翁'
    '于甄曲封储靳段富巫焦巴牧山车侯'
    '全仲伊宫宁仇栾甘戎武符刘景'
    '詹叶司黎蒲白邰索赖'
    '卓屠蒙池乔胥双翟谭贡姬申'
    '扶冉宰桑桂濮牛通边燕浦尚温'
    '庄晏柴瞿阎慕连茹习容古易廖'
    '聂敖冷辛饶空曾沙养关'
    '查荆游权盖益公'
)

_COMPOUND_SURNAMES = {
    '欧阳', '司马', '上官', '诸葛', '东方', '西门', '皇甫', '尉迟',
    '公孙', '令狐', '慕容', '长孙', '宇文', '独孤', '南宫', '司徒',
    '轩辕', '端木',
}

# 常见人名后缀字（用于判断名字边界）
_NAME_SUFFIXES = set('儿子女哥姐弟妹翁婆爷奶君')

# 高频停用词
STOP = {
    # 虚词
    '的', '了', '在', '是', '我', '他', '她', '它', '这', '那',
    '有', '没有', '不', '会', '能', '要', '可', '与', '和', '也',
    '都', '就', '而', '却', '但', '因', '为', '所', '以', '从',
    '到', '对', '被', '把', '给', '让', '比', '又', '很', '最',
    '更', '已', '还', '只', '才', '来', '去', '过', '着',
    # 代词
    '什么', '怎么', '如何', '哪里', '谁', '自己', '我们', '他们',
    '你们', '她们', '这个', '那个', '这些', '那些', '如此', '何人',
    # 连词/副词
    '因为', '所以', '虽然', '但是', '如果', '然后', '接着', '于是',
    '突然', '忽然', '竟然', '居然', '可是', '然而', '不过', '否则',
    '或许', '大概', '也许', '似乎', '仿佛', '正在', '已经', '曾经',
    '一直', '仍然', '依然', '只是', '不是', '便是', '果然', '自然',
    '不出', '不免', '不禁', '不由', '当然',
    # 动词（非说话类）
    '知道', '认为', '觉得', '看到', '听到', '想到', '希望', '相信',
    '望着', '看着', '听着', '盯着', '感到', '发现', '感觉', '明白',
    '清楚', '了解', '经过', '出来', '进来', '出去', '回来', '起来',
    '下来', '上来', '下去', '来到', '到达', '出现', '消失', '响起',
    '传来', '露出', '扬起', '行到', '回到', '追上', '走向', '退后',
    '转身', '抬头', '低头', '点头', '摇头', '皱眉', '握拳', '松手',
    '迈步', '快步', '缓缓', '静静', '悄悄', '默默', '微微', '轻轻',
    '对着', '盯着', '瞥见', '掠过', '扫过', '路过', '走过', '修炼',
    '突破', '凝聚', '提升', '运转', '催动', '释放', '发布', '公布',
    # 情绪/状态
    '认真', '略微', '恭声', '漠然', '自嘲', '苦涩', '落寞', '尴尬',
    '清雅', '火热', '嫉妒', '淡然', '妩媚', '清纯', '好奇', '惊异',
    '温柔', '冷淡', '冷漠', '平静', '沉默', '苍白', '罕见', '愤怒',
    '悲伤', '高兴', '得意', '奇怪', '疑惑', '吃惊', '害怕', '震惊',
    '震动', '激动', '兴奋', '紧张', '焦虑', '心酸', '无奈', '无力',
    '茫然', '木然', '淡漠', '冷酷', '冷厉', '凌厉', '安静',
    # 人物描述
    '少年', '少女', '男子', '女子', '老者', '老妪', '妇人', '小孩',
    '人们', '人群', '围观', '一人', '对方', '旁人', '众人', '族人',
    '中年', '青年', '孩子', '婴儿', '长老', '弟子', '护卫', '测验',
    # 场景/物体
    '石碑', '广场', '目光', '视线', '声音', '气息', '脸庞', '身影',
    '位置', '地方', '方向', '上面', '下面', '前面', '后面', '一旁',
    '不远', '天空', '地面', '空气', '周围', '旁边', '中间',
    # 身体部位
    '脸上', '眼中', '心头', '胸口', '嘴角', '眉头', '手掌', '身形',
    '娇躯', '身体', '脚步', '气势', '威压', '腰间', '手中',
    '纤细', '脸颊', '俏脸', '面容', '眸子', '眼眸', '双眸',
    # 修饰词
    '一丝', '一阵', '一股', '一道', '一些', '几分', '淡淡', '浓浓',
    '深深', '隐隐', '赫然', '猛然', '骤然', '蓦然', '悄然', '暗暗',
    '当年', '昔年', '如今', '此刻', '此时', '当时', '曾经', '从前',
    '以前', '以后', '之后', '之前', '片刻', '瞬间',
    '心中', '体内', '身上', '脑中', '耳中', '口中', '脚下',
    '笑意', '怒意', '杀意', '寒意', '战意', '敌意', '善意',
    # 小说名词
    '家族', '宗门', '势力', '帝国', '城市', '大陆', '山脉', '森林',
    '天赋', '实力', '境界', '级别', '修为', '斗气', '斗者', '功法',
    '信息', '显示', '成绩', '结果', '数据', '十年', '百年', '千年',
    '万年', '三年', '四年', '五年', '第一', '第二', '第三',
    '其中', '之内', '之外', '之中', '之间', '一位', '一个', '一名',
    '无人', '有人', '只见', '只听', '只觉', '但见', '但闻',
    '究竟', '到底', '毕竟', '终究', '最终', '最初', '最先',
    '不曾', '未曾', '从未', '先天', '后天', '当中',
    # 动作词碎片
    '顿下', '弯腰', '恭敬', '经过', '身旁', '出现', '消失', '露出',
    '扬起', '坐落', '矗立', '弥漫', '笼罩', '横跨', '延伸',
    # 其他
    '这般', '那样', '嘿嘿', '呵呵', '嗯嗯', '呜呜', '哈哈',
    # 常见 2 字非人名词（容易被误识别）
    '安静', '公布', '显示', '测验', '对着', '望着', '经过', '听着',
    '信息', '成绩', '结果', '脸庞', '罕见', '略微', '纤细', '恭敬',
    '露出', '传来', '出现', '消失', '扬起', '行到', '回到', '来到',
    '身旁', '脚步', '弯腰', '顿下', '皱了', '对着', '弯了', '出来',
    '进去', '上前', '退后', '起身', '坐下', '站起', '跪下',
}


def _check_name_token(token: str) -> Optional[str]:
    """从 token 起始位置提取人名（姓氏锚定法）。

    逻辑：
    1. 如果 token 以复姓开头（欧阳/司马…），提取 3-4 字
    2. 如果以单姓开头：
       - 先试 2 字（如 萧炎）
       - 若第 3 字是人名常见后缀（儿/子/女…），扩展为 3 字（如 萧薰儿）
       - 若 2 字组合在停用词中，放弃（如 安→安静 在 STOP 中）
    """
    if not token or len(token) < 2:
        return None

    # 复姓检查
    if len(token) >= 3 and token[:2] in _COMPOUND_SURNAMES:
        if len(token) >= 3 and token[:3] not in STOP:
            return token[:3]
        if len(token) >= 4 and token[:4] not in STOP:
            return token[:4]
        return None

    # 单姓检查
    if token[0] not in _SURNAMES:
        return None

    # 尝试 2 字人名
    if len(token) >= 2:
        c2 = token[:2]
        if c2 not in STOP:
            # 检查是否可扩展为 3 字（第 3 字是人名后缀）
            if len(token) >= 3 and token[2] in _NAME_SUFFIXES:
                c3 = token[:3]
                if c3 not in STOP:
                    return c3
            return c2
        # c2 在停用词中 → 姓氏+此字不构成人名，放弃

    return None


def _find_name_in_text(text: str) -> Optional[str]:
    """在文本中搜索姓氏开头的人名。

    两阶段搜索：
    Phase 1: 对整段文本做姓氏锚定（正确处理"萧薰儿" vs "萧炎落寞"）
    Phase 2: 按分隔符切分文本，对每段起点做姓氏锚定（避免从词中间截取）
    """
    if not text or len(text) < 2:
        return None

    # Phase 1: 整段文本做姓氏锚定
    name = _check_name_token(text)
    if name:
        return name

    # Phase 2: 按分隔符切分（标点 + 的着了过地得），对每段起点检查
    segments = re.split(r'[，,。！？、：；\s\u3000—…\t的着了过地得]+', text)
    # 从后往前（靠近动词的优先）
    for seg in reversed(segments):
        seg = seg.strip()
        if len(seg) >= 2:
            name = _check_name_token(seg)
            if name:
                return name

    return None


def _find_all_names_in_text(text: str) -> List[str]:
    """在文本中找出所有可能的姓氏开头人名（用于段落主语追踪）。"""
    if not text or len(text) < 2:
        return []
    seen = set()
    names = []
    segments = re.split(r'[，,。！？、：；\s\u3000—…\t的着了过地得]+', text)
    for seg in segments:
        seg = seg.strip()
        if len(seg) >= 2:
            name = _check_name_token(seg)
            if name and name not in seen:
                seen.add(name)
                names.append(name)
    return names


# ══════════════════════════════════════════════════════════════
# 4. 数据结构
# ══════════════════════════════════════════════════════════════

@dataclass
class Segment:
    text: str
    speaker: str = "旁白"
    is_dialog: bool = False
    paragraph_idx: int = 0


# ══════════════════════════════════════════════════════════════
# 5. 说话人检测（7 层策略级联）
# ══════════════════════════════════════════════════════════════

# 称谓模式 —— 检测对话中的受话人（被称呼的对象）
TITLE_RE = re.compile(
    r'([' + CJK + r']{2,4})(小姐|哥哥|姐姐|弟弟|妹妹|大人|前辈|师傅|师父|师姐|师妹|师弟|师兄|公子|姑娘)'
)

# 泛称 —— 用于段落主语追踪（少年/少女/老者… → 查找段落内最近人名）
GENERIC_SUBJECTS = re.compile(r'(少女|少年|老者|老妪|妇人|男子|女子|女孩|男孩)')


def _detect_speaker(
    para: str,
    qs: int,
    qe: int,
    last_speaker: Optional[str],
    prev_quote_text: str = "",
    is_para_start: bool = False,
) -> Tuple[str, bool]:
    """检测说话人。返回 (speaker, is_announcement)。

    is_announcement=True 时调用方不应重置 last_speaker（让后续短回应能继承上下文）。
    """
    qt = para[qs + 1 : qe - 1] if qe > qs + 1 else ""
    bc = para[max(0, qs - 80) : qs]
    ac = para[qe : min(len(para), qe + 100)]

    # S0: 宣告模式 —— "XX，YY，级别：ZZ！" → 旁白（不中断继承链）
    if _is_announcement(qt):
        return "旁白", True

    # S1: 前文紧邻 NAME + [间隔] + VERB
    sp = _s1_name_before_verb(bc)
    if sp:
        return sp, False

    # S2: 后文 NAME + [间隔] + VERB
    sp = _s2_name_after_verb(ac)
    if sp:
        return sp, False

    # S3: 扩展上下文 —— 动词锚定 + 远距离人名搜索
    sp = _s3_extended_anchor(para, qs, qe)
    if sp:
        return sp, False

    # S4: 受话人称谓提取 —— 上一句包含称谓，当前短回应归属于被称呼人
    # 段首引号也可以触发（跨段落对话）
    addressee_hint = None
    if prev_quote_text:
        addressee_hint = _s4_addressee_title(qt, prev_quote_text)
        if addressee_hint:
            # 如果提取到了完整的姓氏人名，直接返回
            if _check_name_token(addressee_hint):
                return addressee_hint, False
            # 否则作为线索传给 S5 做段落主语匹配

    # S5: 段落主语追踪 —— 引号后紧跟"少女/少年"+动作，查找段落内最近人名
    sp = _s5_subject_track(para, ac)
    if sp:
        return sp, False

    # S5.5: 称谓线索匹配 —— 用 S4 的称谓片段匹配段落内的完整人名
    if addressee_hint:
        sp = _s5_5_name_hint(para, addressee_hint)
        if sp:
            return sp, False

    # S6: 继承上一说话人
    # 段首引号：仅在短回应（<=15字）时继承
    # 段内引号：无长度限制
    if last_speaker and last_speaker != "旁白":
        if not is_para_start:
            return last_speaker, False
        elif len(qt) <= 15:
            return last_speaker, False

    return "旁白", False


def _s1_name_before_verb(bc: str) -> Optional[str]:
    """S1: 在前文中找最后的说话动词，然后向前找人名。"""
    vms = list(VERB_RE.finditer(bc))
    if not vms:
        return None

    lv = vms[-1]
    bv = bc[: lv.start()].rstrip("的着了过地得起来去上下中里外前后 ")
    if not bv:
        return None

    for tok in reversed(re.split(r'[，,。！？、：；\s\u3000—…\t]+', bv)):
        tok = tok.strip()
        if not tok:
            continue
        tok = re.sub(r'[的着了过地得]+$', '', tok)
        if not tok:
            continue
        name = _find_name_in_text(tok)
        if name:
            return name
    return None


def _s2_name_after_verb(ac: str) -> Optional[str]:
    """S2: 在后文中找第一个说话动词，然后向前找人名。"""
    m = VERB_RE.search(ac)
    if not m:
        return None

    bv = ac[: m.start()].lstrip("，,。！？、：；\u3000—…\t ")
    for tok in reversed(re.split(r'[，,。！？、：；\s\u3000—…\t]+', bv)):
        tok = tok.strip()
        if not tok:
            continue
        tok = re.sub(r'[的着了过地得]+$', '', tok)
        if not tok:
            continue
        name = _find_name_in_text(tok)
        if name:
            return name
    return None


def _s3_extended_anchor(para: str, qs: int, qe: int) -> Optional[str]:
    """S3: 扩展到 150 字，找动词锚点后搜索人名。"""
    # 扩展前文
    eb = para[max(0, qs - 150) : qs]
    vms = list(VERB_RE.finditer(eb))
    if vms:
        st = eb[: vms[-1].start()]
        for seg in reversed(re.split(r'[，,。！？]+', st)):
            seg = seg.strip()
            if not seg:
                continue
            seg = re.sub(r'[的着了过地得]+$', '', seg)
            name = _find_name_in_text(seg)
            if name:
                return name

    # 扩展后文
    ea = para[qe : min(len(para), qe + 150)]
    m = VERB_RE.search(ea)
    if m:
        st = ea[: m.start()].lstrip("，,。！？、：；\u3000—…\t ")
        for seg in reversed(re.split(r'[，,。！？]+', st)):
            seg = seg.strip()
            if not seg:
                continue
            name = _find_name_in_text(seg)
            if name:
                return name

    return None


def _s4_addressee_title(qt: str, prev_quote: str) -> Optional[str]:
    """S4: 受话人称谓提取。

    如果当前对话是短回应（<=20字），且上一句对话中包含称谓（如"薰儿小姐"），
    则从称谓中提取人名，当前说话人就是被称呼的人。

    示例：
      上一句："薰儿小姐，半年之后…"  → 称谓 "薰儿小姐"
      当前句："谢谢。"               → 说话人 = 萧薰儿
    """
    if len(qt) > 20:
        return None

    # 从上一句中查找称谓
    m = TITLE_RE.search(prev_quote)
    if not m:
        return None

    titled_name = m.group(1)
    # 用姓氏锚定验证这个人名
    name = _check_name_token(titled_name)
    if name:
        return name

    # 称谓名字不含姓氏（如"薰儿"）→ 返回原称谓名
    # 后续 S5 段落主语追踪会匹配到段落中的完整人名
    return titled_name if len(titled_name) >= 2 else None


def _s5_subject_track(para: str, ac: str) -> Optional[str]:
    """S5: 段落主语追踪。

    引号后紧跟"少女/少年"+动作时，在整个段落中查找最近引用的人名。
    """
    short = ac[:30]
    gm = GENERIC_SUBJECTS.search(short)
    if not gm:
        return None

    all_names = _find_all_names_in_text(para)
    if len(all_names) == 1:
        return all_names[0]

    if all_names:
        after_names = _find_all_names_in_text(ac[:200])
        if after_names:
            return after_names[0]
        return all_names[-1]

    return None


def _s5_5_name_hint(para: str, hint: str) -> Optional[str]:
    """S5.5: 称谓线索匹配。

    用 S4 提取的称谓片段（如"薰儿"）在整个段落中搜索包含该片段的完整人名。

    示例：hint="薰儿" → 段落中有"萧薰儿" → 返回 "萧薰儿"
    """
    all_names = _find_all_names_in_text(para)
    for name in reversed(all_names):  # 从后往前（最近优先）
        if hint in name:
            return name
    return None


def _is_announcement(qt: str) -> bool:
    """S0: 检测宣告格式 —— 包含'级别'且以人名开头。
    如 "萧炎，斗之力，三段！级别：低级！"
    """
    if '级别' not in qt:
        return False
    name = _find_name_in_text(qt)
    return name is not None


# ══════════════════════════════════════════════════════════════
# 6. 主解析逻辑
# ══════════════════════════════════════════════════════════════

def parse_novel(
    text: str,
    enhancer: Optional[Callable] = None,
) -> List[Segment]:
    """解析小说文本，返回分段列表。

    Args:
        text: 小说原始文本
        enhancer: 可选的 AI 增强回调函数。
            签名: enhancer(segments: List[Segment], raw_text: str) -> List[Segment]
            收到规则引擎的完整结果，返回修正后的列表。
    """
    segments: List[Segment] = []
    paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    last_speaker: Optional[str] = None
    prev_quote_text: str = ""

    for pi, para in enumerate(paragraphs):
        quotes = find_dialog_quotes(para)
        if not quotes:
            # 纯旁白段落：重置继承链
            last_speaker = None
            prev_quote_text = ""
            segments.append(Segment(text=para, paragraph_idx=pi))
        else:
            new_segs, last_speaker, prev_quote_text = _parse_para(
                para, pi, last_speaker, prev_quote_text
            )
            segments.extend(new_segs)

    # AI 增强层（可选）
    if enhancer is not None:
        try:
            segments = enhancer(segments, text)
        except Exception:
            pass  # 增强层失败不阻塞，使用规则引擎结果

    return segments


def _parse_para(
    para: str, pi: int, last_speaker: Optional[str], prev_quote_text: str
) -> Tuple[List[Segment], Optional[str], str]:
    """解析含对话的段落。返回 (segments, last_speaker, prev_quote_text)。"""
    segs: List[Segment] = []
    quotes = find_dialog_quotes(para)

    if not quotes:
        return [Segment(text=para, paragraph_idx=pi)], last_speaker, prev_quote_text

    cursor = 0
    for qs, qe, qt in quotes:
        before = para[cursor:qs].strip()
        if before:
            cleaned = re.sub(
                r'([' + CJK + r']{2,6})([^.。！？\n]{0,25}?)(' + _vp + r')[：:]*$',
                "", before,
            ).strip()
            if cleaned:
                segs.append(Segment(text=cleaned, paragraph_idx=pi))

        is_start = cursor == 0 and qs == 0
        sp, is_announcement = _detect_speaker(
            para, qs, qe, last_speaker, prev_quote_text, is_start
        )
        segs.append(Segment(text=qt, speaker=sp, is_dialog=True, paragraph_idx=pi))

        if is_announcement:
            # 宣告模式：不更新 last_speaker（让后续短回应能继承上下文角色）
            # 但也不重置 prev_quote_text
            pass
        elif sp != "旁白":
            last_speaker = sp
        else:
            last_speaker = None

        prev_quote_text = qt
        cursor = qe

    tail = para[cursor:].strip()
    if tail:
        cleaned = re.sub(
            r'^([' + CJK + r']{2,6})([^.。！？\n]{0,25}?)(' + _vp + r')[，。]?',
            "", tail,
        ).strip()
        if cleaned:
            segs.append(Segment(text=cleaned, paragraph_idx=pi))

    return segs, last_speaker, prev_quote_text


def extract_speakers(segments: List[Segment]) -> List[str]:
    seen: set = set()
    result: List[str] = []
    for seg in segments:
        if seg.speaker not in seen:
            seen.add(seg.speaker)
            result.append(seg.speaker)
    return result
