"""Real-time Lip-Sync Viseme generator (Oculus / ARKit 15-viseme standard).

Supports two complementary sources so Lip-Sync works across ALL providers:
  1. Phonetic linguistic visemes from `WordTimestamp`:
     - English grapheme/digraph -> viseme mapping
     - Mandarin Chinese Pinyin initial + final -> viseme mapping (uses `pypinyin`
       when installed, backed by a built-in high-frequency Chinese pinyin lexicon).
  2. Acoustic visemes directly from raw PCM16 frames (RMS energy + zero-crossing rate)
     as fallback for providers without word timestamps.
"""

from __future__ import annotations

import numpy as np

from .types import AudioFormat, VisemeEvent, WordTimestamp

try:
    from pypinyin import Style as _PyStyle
    from pypinyin import lazy_pinyin as _lazy_pinyin
except ImportError:  # pragma: no cover
    _lazy_pinyin = None
    _PyStyle = None

# Mandarin Pinyin Initials -> Oculus 15-viseme
_PINYIN_INITIAL_MAP: dict[str, str] = {
    "zh": "CH",
    "ch": "CH",
    "sh": "CH",
    "b": "PP",
    "p": "PP",
    "m": "PP",
    "f": "FF",
    "d": "DD",
    "t": "DD",
    "l": "DD",
    "n": "nn",
    "g": "kk",
    "k": "kk",
    "h": "kk",
    "j": "CH",
    "q": "CH",
    "x": "CH",
    "z": "SS",
    "c": "SS",
    "s": "SS",
    "r": "RR",
    "w": "ou",
    "y": "ih",
}

# Mandarin Pinyin Finals -> Oculus 15-viseme (ordered longest-first for suffix match)
_PINYIN_FINAL_RULES: tuple[tuple[str, str], ...] = (
    ("uang", "aa"),
    ("iang", "aa"),
    ("iong", "oh"),
    ("ang", "aa"),
    ("eng", "E"),
    ("ing", "ih"),
    ("ong", "oh"),
    ("uai", "aa"),
    ("uan", "aa"),
    ("ian", "aa"),
    ("iao", "oh"),
    ("ai", "aa"),
    ("an", "aa"),
    ("ao", "oh"),
    ("ei", "E"),
    ("en", "E"),
    ("er", "RR"),
    ("ia", "aa"),
    ("ie", "E"),
    ("in", "ih"),
    ("iu", "ou"),
    ("ou", "ou"),
    ("ua", "aa"),
    ("ui", "ih"),
    ("un", "ou"),
    ("uo", "oh"),
    ("ue", "E"),
    ("ve", "E"),
    ("a", "aa"),
    ("o", "oh"),
    ("e", "E"),
    ("i", "ih"),
    ("u", "ou"),
    ("v", "ou"),
)

# Built-in high-frequency spoken Chinese character -> pinyin lexicon (zero-dependency fallback)
_COMMON_ZH_PINYIN: dict[str, str] = {
    "你": "ni", "好": "hao", "我": "wo", "是": "shi", "的": "de", "了": "le",
    "一": "yi", "不": "bu", "在": "zai", "有": "you", "人": "ren", "这": "zhe",
    "中": "zhong", "大": "da", "为": "wei", "上": "shang", "个": "ge", "国": "guo",
    "以": "yi", "要": "yao", "他": "ta", "她": "ta", "它": "ta", "时": "shi",
    "来": "lai", "用": "yong", "们": "men", "生": "sheng", "到": "dao", "作": "zuo",
    "地": "di", "于": "yu", "出": "chu", "就": "jiu", "分": "fen", "对": "dui",
    "成": "cheng", "会": "hui", "可": "ke", "主": "zhu", "发": "fa", "年": "nian",
    "动": "dong", "同": "tong", "工": "gong", "也": "ye", "能": "neng", "下": "xia",
    "过": "guo", "子": "zi", "说": "shuo", "产": "chan", "种": "zhong", "面": "mian",
    "而": "er", "方": "fang", "后": "hou", "多": "duo", "定": "ding", "行": "xing",
    "学": "xue", "法": "fa", "所": "suo", "民": "min", "得": "de", "经": "jing",
    "十": "shi", "三": "san", "之": "zhi", "进": "jin", "着": "zhe", "等": "deng",
    "部": "bu", "度": "du", "家": "jia", "电": "dian", "力": "li", "里": "li",
    "如": "ru", "水": "shui", "化": "hua", "高": "gao", "自": "zi", "二": "er",
    "理": "li", "起": "qi", "小": "xiao", "物": "wu", "现": "xian", "实": "shi",
    "加": "jia", "量": "liang", "都": "dou", "两": "liang", "体": "ti", "制": "zhi",
    "机": "ji", "当": "dang", "使": "shi", "点": "dian", "从": "cong", "业": "ye",
    "本": "ben", "去": "qu", "把": "ba", "性": "xing", "应": "ying", "开": "kai",
    "合": "he", "还": "hai", "因": "yin", "由": "you", "其": "qi", "些": "xie",
    "然": "ran", "前": "qian", "外": "wai", "天": "tian", "四": "si", "日": "ri",
    "那": "na", "事": "shi", "平": "ping", "全": "quan", "表": "biao", "间": "jian",
    "样": "yang", "与": "yu", "关": "guan", "各": "ge", "重": "zhong", "新": "xin",
    "线": "xian", "内": "nei", "数": "shu", "正": "zheng", "心": "xin", "反": "fan",
    "明": "ming", "看": "kan", "原": "yuan", "又": "you", "么": "me", "利": "li",
    "比": "bi", "或": "huo", "但": "dan", "质": "zhi", "气": "qi", "第": "di",
    "向": "xiang", "道": "dao", "此": "ci", "变": "bian", "条": "tiao", "只": "zhi",
    "没": "mei", "结": "jie", "解": "jie", "问": "wen", "意": "yi", "建": "jian",
    "月": "yue", "公": "gong", "无": "wu", "系": "xi", "很": "hen", "情": "qing",
    "者": "zhe", "最": "zui", "立": "li", "代": "dai", "想": "xiang", "已": "yi",
    "通": "tong", "并": "bing", "提": "ti", "直": "zhi", "题": "ti", "程": "cheng",
    "展": "zhan", "五": "wu", "果": "guo", "位": "wei", "入": "ru", "常": "chang",
    "文": "wen", "总": "zong", "次": "ci", "品": "pin", "式": "shi", "活": "huo",
    "设": "she", "及": "ji", "管": "guan", "特": "te", "件": "jian", "长": "chang",
    "求": "qiu", "老": "lao", "头": "tou", "基": "ji", "路": "lu", "级": "ji",
    "少": "shao", "图": "tu", "统": "tong", "接": "jie", "知": "zhi", "将": "jiang",
    "组": "zu", "见": "jian", "计": "ji", "别": "bie", "手": "shou", "根": "gen",
    "运": "yun", "指": "zhi", "几": "ji", "九": "jiu", "区": "qu", "强": "qiang",
    "放": "fang", "决": "jue", "西": "xi", "被": "bei", "干": "gan", "做": "zuo",
    "必": "bi", "先": "xian", "回": "hui", "则": "ze", "任": "ren", "取": "qu",
    "据": "ju", "处": "chu", "给": "gei", "色": "se", "光": "guang", "门": "men",
    "即": "ji", "保": "bao", "北": "bei", "造": "zao", "百": "bai", "规": "gui",
    "热": "re", "七": "qi", "海": "hai", "口": "kou", "东": "dong", "导": "dao",
    "器": "qi", "世": "shi", "金": "jin", "增": "zeng", "思": "si", "术": "shu",
    "极": "ji", "交": "jiao", "受": "shou", "联": "lian", "什": "shen", "认": "ren",
    "六": "liu", "共": "gong", "收": "shou", "证": "zheng", "改": "gai", "清": "qing",
    "己": "ji", "美": "mei", "再": "zai", "转": "zhuan", "更": "geng", "单": "dan",
    "风": "feng", "切": "qie", "打": "da", "白": "bai", "教": "jiao", "速": "su",
    "花": "hua", "带": "dai", "安": "an", "场": "chang", "身": "shen", "车": "che",
    "例": "li", "真": "zhen", "务": "wu", "具": "ju", "万": "wan", "每": "mei",
    "目": "mu", "至": "zhi", "达": "da", "走": "zou", "示": "shi", "议": "yi",
    "声": "sheng", "报": "bao", "完": "wan", "类": "lei", "八": "ba", "离": "li",
    "华": "hua", "名": "ming", "确": "que", "才": "cai", "科": "ke", "张": "zhang",
    "信": "xin", "马": "ma", "节": "jie", "话": "hua", "空": "kong", "元": "yuan",
    "今": "jin", "集": "ji", "温": "wen", "传": "chuan", "步": "bu", "记": "ji",
    "需": "xu", "段": "duan", "界": "jie", "拉": "la", "叫": "jiao", "观": "guan",
    "越": "yue", "影": "ying", "算": "suan", "低": "di", "持": "chi", "音": "yin",
    "书": "shu", "布": "bu", "复": "fu", "容": "rong", "儿": "er", "非": "fei",
    "验": "yan", "连": "lian", "断": "duan", "深": "shen", "难": "nan", "近": "jin",
    "千": "qian", "周": "zhou", "技": "ji", "备": "bei", "半": "ban", "办": "ban",
    "列": "lie", "习": "xi", "响": "xiang", "约": "yue", "支": "zhi", "般": "ban",
    "感": "gan", "便": "bian", "往": "wang", "市": "shi", "克": "ke", "何": "he",
    "除": "chu", "消": "xiao", "构": "gou", "称": "cheng", "太": "tai", "准": "zhun",
    "精": "jing", "值": "zhi", "号": "hao", "选": "xuan", "标": "biao", "写": "xie",
    "存": "cun", "候": "hou", "亲": "qin", "快": "kuai", "效": "xiao", "查": "cha",
    "眼": "yan", "王": "wang", "按": "an", "格": "ge", "易": "yi", "置": "zhi",
    "片": "pian", "始": "shi", "却": "que", "专": "zhuan", "状": "zhuang", "京": "jing",
    "识": "shi", "适": "shi", "属": "shu", "圆": "yuan", "包": "bao", "火": "huo",
    "住": "zhu", "调": "tiao", "满": "man", "照": "zhao", "参": "can", "红": "hong",
    "细": "xi", "引": "yin", "听": "ting", "该": "gai", "价": "jia", "严": "yan",
    # High-frequency voice-agent / TTS vocabulary
    "语": "yu", "网": "wang", "播": "bo", "欢": "huan", "迎": "ying", "谢": "xie",
    "请": "qing", "早": "zao", "晚": "wan", "微": "wei", "笑": "xiao", "帮": "bang",
    "助": "zhu", "测": "ce", "试": "shi", "服": "fu", "模": "mo", "型": "xing",
    "流": "liu", "阿": "a", "百": "bai", "炼": "lian", "双": "shuang", "轮": "lun",
    "句": "ju", "字": "zi", "帧": "zhen", "频": "pin", "爸": "ba", "妈": "ma",
    "朋": "peng", "友": "you", "棒": "bang", "赞": "zan", "嗯": "en", "哦": "o",
    "啊": "a", "呢": "ne", "吧": "ba", "吗": "ma", "呀": "ya", "哈": "ha",
}

# English grapheme -> Oculus 15-viseme table
_CHAR_VISEME_MAP: dict[str, str] = {
    "p": "PP", "b": "PP", "m": "PP",
    "f": "FF", "v": "FF",
    "t": "DD", "d": "DD", "l": "DD",
    "k": "kk", "g": "kk", "q": "kk",
    "c": "SS", "s": "SS", "z": "SS", "x": "SS",
    "j": "CH", "n": "nn", "r": "RR",
    "a": "aa", "e": "E", "i": "ih", "y": "ih", "o": "oh", "u": "ou", "w": "ou", "h": "aa",
}

_DIGRAPH_VISEME_MAP: dict[str, str] = {
    "th": "TH", "ch": "CH", "sh": "CH", "zh": "CH", "ng": "nn",
    "oo": "ou", "ee": "ih", "ou": "ou", "ai": "aa", "ao": "oh",
}


def pinyin_to_visemes(syllable: str) -> list[str]:
    """Convert a single Mandarin pinyin syllable (without tone) into [initial_viseme, final_viseme]."""
    s = syllable.strip().lower().replace("ü", "v")
    if not s or not s.isalpha():
        return []
    out: list[str] = []
    rest = s
    # Match 2-char initial first (zh, ch, sh), then 1-char initial
    if len(rest) >= 2 and rest[:2] in _PINYIN_INITIAL_MAP:
        out.append(_PINYIN_INITIAL_MAP[rest[:2]])
        rest = rest[2:]
    elif rest[0] in _PINYIN_INITIAL_MAP:
        out.append(_PINYIN_INITIAL_MAP[rest[0]])
        rest = rest[1:]

    if rest:
        for suffix, vis in _PINYIN_FINAL_RULES:
            if rest.endswith(suffix):
                if not out or out[-1] != vis:
                    out.append(vis)
                break
    return out or ["aa"]


def _cjk_char_to_pinyin(ch: str) -> str | None:
    if _lazy_pinyin is not None and _PyStyle is not None:
        res = _lazy_pinyin(ch, style=_PyStyle.NORMAL, errors="ignore")
        if res and res[0]:
            return res[0]
    return _COMMON_ZH_PINYIN.get(ch)


def word_to_visemes(word: str) -> list[str]:
    """Map an English or Chinese word/token into a phonetically grounded Oculus 15-viseme sequence."""
    w = word.strip().lower()
    if not w:
        return ["sil"]
    visemes: list[str] = []
    i = 0
    n = len(w)
    while i < n:
        ch = w[i]
        if "\u4e00" <= ch <= "\u9fff":
            py = _cjk_char_to_pinyin(ch)
            if py:
                for v in pinyin_to_visemes(py):
                    if not visemes or visemes[-1] != v:
                        visemes.append(v)
            else:
                # Unknown rare CJK character without pypinyin: neutral open vowel
                if not visemes or visemes[-1] != "aa":
                    visemes.append("aa")
            i += 1
        elif i + 1 < n and w[i : i + 2] in _DIGRAPH_VISEME_MAP:
            v = _DIGRAPH_VISEME_MAP[w[i : i + 2]]
            if not visemes or visemes[-1] != v:
                visemes.append(v)
            i += 2
        elif ch in _CHAR_VISEME_MAP:
            v = _CHAR_VISEME_MAP[ch]
            if not visemes or visemes[-1] != v:
                visemes.append(v)
            i += 1
        else:
            i += 1
    return visemes or ["sil"]


def timestamps_to_visemes(
    timestamps: list[WordTimestamp],
    *,
    offset_ms: float = 0.0,
    segment_index: int = 0,
) -> list[VisemeEvent]:
    """Convert WordTimestamps into globally time-aligned VisemeEvents."""
    events: list[VisemeEvent] = []
    for ts in timestamps:
        v_seq = word_to_visemes(ts.word)
        start = ts.start_ms + offset_ms
        end = max(start + 20.0, ts.end_ms + offset_ms)
        step = (end - start) / len(v_seq)
        for idx, viseme in enumerate(v_seq):
            events.append(
                VisemeEvent(
                    viseme=viseme,
                    start_ms=round(start + idx * step, 2),
                    end_ms=round(start + (idx + 1) * step, 2),
                    weight=0.0 if viseme == "sil" else 1.0,
                    segment_index=segment_index,
                )
            )
    return events


def acoustic_viseme_from_pcm(
    pcm_bytes: bytes,
    audio_format: AudioFormat,
    *,
    start_ms: float,
    segment_index: int = 0,
) -> VisemeEvent | None:
    """Estimate a frame-locked VisemeEvent directly from a raw PCM16 audio frame."""
    if not pcm_bytes or audio_format not in (
        AudioFormat.PCM_16KHZ_16BIT,
        AudioFormat.PCM_24KHZ_16BIT,
        AudioFormat.PCM_44KHZ_16BIT,
    ):
        return None
    usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
    if usable < 2:
        return None
    samples = np.frombuffer(pcm_bytes[:usable], dtype="<i2").astype(np.float32) / 32768.0
    duration_ms = (samples.size / audio_format.sample_rate) * 1000.0
    rms = float(np.sqrt(np.mean(samples * samples)))

    if rms < 0.015:
        return VisemeEvent(
            viseme="sil",
            start_ms=round(start_ms, 2),
            end_ms=round(start_ms + duration_ms, 2),
            weight=0.0,
            segment_index=segment_index,
        )

    zcr = float(np.mean(np.abs(np.diff(np.signbit(samples).astype(np.float32)))))
    weight = round(min(1.0, rms * 3.2), 3)

    if zcr > 0.25:
        viseme = "SS"
    elif rms > 0.18:
        viseme = "aa"
    elif zcr > 0.12:
        viseme = "ih"
    elif rms > 0.08:
        viseme = "oh"
    else:
        viseme = "E"

    return VisemeEvent(
        viseme=viseme,
        start_ms=round(start_ms, 2),
        end_ms=round(start_ms + duration_ms, 2),
        weight=weight,
        segment_index=segment_index,
    )
