"""Clean, filter for pure power-fantasy ('shuangwen') web novels, split by book,
and tokenize into uint16 memmap arrays for Stage 5 (G6-A) char-level GPT training.

Two-stage streaming pipeline (low RAM, multiprocessing across raw shards):
  1. `scan`: reads raw wdndev JSONL + ciweimao Parquet shards from a disposable
     directory (e.g. /mnt/d/web-novels-materials), cleans ads/watermarks/encoding,
     drops romance/farming/palace/BL/NSFW/Traditional-Chinese books, scores each
     book for 'shuangwen' dopamine density, and writes cleaned shards + manifest
     under <work-dir>/cleaned/.
  2. `tokenize`: deduplicates books globally by normalized title, keeps the highest
     shuangwen-score books up to --max-chars, performs a strict book-level
     train/val/test split (zero cross-book leakage), builds a character vocabulary
     strictly from `train`, and writes standalone uint16 binaries + metadata to
     --out-dir (e.g. ~/lxr/ai06/data/processed/).

Once `tokenize` finishes, the entire disposable raw/work directory on D: can be
deleted safely; training depends only on --out-dir.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import asdict, dataclass
import gc
import json
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import Iterable

import numpy as np

# Special token IDs (fixed across runs)
UNK_ID = 0
BOS_ID = 1
EOS_ID = 2
SPECIAL_TOKENS = ["<unk>", "<bos>", "<eos>"]

# ---- Cleaning regexes ----

CTRL_CHARS_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f\ufeff\u200b-\u200f\u202a-\u202e]")
MULTI_SPACE_RE = re.compile(r"[ \t\u00a0\u3000]+")
MULTI_NEWLINE_RE = re.compile(r"\n{2,}")
DOTS_ELLIPSIS_RE = re.compile(r"(?:\.{3,}|。{3,})")

# Pirate-site watermarks, URLs, and author begging/meta lines
AD_LINE_RE = re.compile(
    r"(?i)"
    r"(?:https?://|www\.|\.(?:com|cn|net|cc|org|vip|xyz|la|me)\b)"
    r"|(?:笔趣阁|起点中文网|创世中文网|纵横中文网|刺猬猫|欢乐书客|飞卢小说|晋江文学|潇湘书院|红袖添香|掌阅|番茄小说|七猫)"
    r"|(?:手机阅读|无弹窗|最快更新|最新章节|一秒记住|免费阅读|请记住本站|天才一秒|下载小说|本书由|独家首发|正版订阅|支持正版|阅读本书最新)"
    r"|(?:求月票|求推荐票|求推荐|求收藏|求订阅|求打赏|求鲜花|求评价|求追读|投推荐票|给张月票|书友群|读者群|qq群|加群|催更|加更规则)"
    r"|(?:作者有话说|作者菌|作者的话|上架感言|完本感言|请假条|请假一天|今天请假|推一本新书|推书|感谢.*打赏|感谢书友|感谢各位大佬)"
    r"|(?:^\s*(?:ps|p\.s\.?|注|备注)\s*[:：])"
    r"|(?:^\s*[（(【\[].*(?:本章完|未完待续|求票|求订阅|求月票|求推荐|未完).*[）)】\]]\s*$)"
    r"|(?:^\s*(?:本章完|未完待续|点击下一页|继续阅读)\s*[。！!]*\s*$)"
)

META_CHAPTER_TITLE_RE = re.compile(
    r"(?:请假|感言|上架|公告|通知|推书|单章|抱歉|卡文|活动|福利|致读者|番外通知|新书发布|更新说明|设定集|人物卡|书友群|防盗|章节名错了|修改通知)"
)

# High-frequency strictly Traditional-only characters (never appear in Simplified Chinese)
TRAD_CHARS = set(
    "這說來時會過們個為進後從還對發經點見現開動頭國長問氣無實當機給與裡讓體業義場樣將師門飛雲劍龍殺戰"
    "聽話書寫畫買賣車馬風電學親愛覺裏東麼應該題關準備驗響決選變條運組結構設計廣術萬億係雙難離聲靈強聖"
    "異獸寶鐵銀錢極絕斷滅擊壓驚懼險護斬鋒鎮煉藥眾視認識語請誰論談記許試講謝議讀財敗貨質貧貴費資賞賢賴"
    "賺賽贊贈贏"
)

# ---- Book-level style filtering & 'shuangwen' scoring ----

# Hard-reject title patterns: romance, farming, palace/household intrigue, BL, period family drama
REJECT_TITLE_RE = re.compile(
    r"(?:"
    r"种田|农家|农女|农妇|田园|悍妻|弃妇|庶女|嫡女|王妃|毒妃|医妃|世子妃|皇妃|贵妃|皇后|太后"
    r"|宫斗|宅斗|后宅|冲喜|团宠|萌宝|奶团|甜宠|宠妻|盛宠|娇妻|错嫁|替嫁|隐婚|闪婚|婚后|前妻|先婚后爱"
    r"|总裁的|霸总|首席的|豪门千金|豪门蜜爱|契约娇妻|亿万甜妻|闪婚厚爱|带球跑|一胎两宝|一胎三宝|爹地|妈咪"
    r"|快穿|穿书女配|恶毒女配|炮灰女配|女配逆袭|炮灰逆袭|女尊|耽美|百合|双男主|恋综"
    r"|小娇妻|心尖宠|掌心宠|蜜宠|独宠|娇软|诱宠|偏执.*宠|糙汉|福宝|小福女|锦绣良缘|良缘"
    r"|娘子|夫君|相公|嫁给|和离|休夫|追妻|火葬场|白月光|替身|病娇|攻略反派|反派大佬的|嫁给反派"
    r"|红楼|民国|清穿|宅门|闺秀|将军夫人|世子夫人|世子爷|王爷的|摄政王|太子妃|小妾|通房|丫鬟|绣娘|厨娘"
    r"|医女|神医弃女|废柴小姐|嫡小姐|大小姐的|千金归来|空间之农|随身空间.*农|空间农"
    r"|年代文|七零|八零|六零|知青|下乡|婆家|寡妇|秀才娘子|猎户娘子|首辅的|权臣的|侯门|国公府|相府千金"
    r"|将门毒后|凰权|凤唳|倾世皇妃|绝世宠妃|魅王|邪王宠|腹黑王爷|冷王|鬼王的|战王妃|残王|军婚|首长的小"
    r"|女主她|她又美又飒|马甲大佬.*她|穿成.*女配|穿成.*亲妈|穿成.*后妈|穿成.*恶毒|穿成.*娇气"
    r")"
)

# Bonus title patterns: classic high-dopamine power-fantasy web novels
BOOST_TITLE_RE = re.compile(
    r"(?:"
    r"无敌|系统|签到|开局|吞噬|神豪|战神|仙帝|武神|斗破|斗罗|遮天|玄幻|修仙|修真|异界|末世|网游"
    r"|神级|满级|最强|至尊|大帝|剑神|刀神|魔神|龙神|圣尊|主宰|天尊|万界|诸天|模拟|加点|暴击|秒杀"
    r"|进化|觉醒|御兽|异能|兵王|神医|透视|废材|逆天|傲世|绝世|霸主|吞天|噬魂|狂神|邪神|杀神|妖孽"
    r"|无限|轮回|魔王|领主|召唤|星际|机甲|诡异|灵气复苏|高武|武道|仙尊|剑尊|帝尊|圣王|天帝|神王"
    r")"
)

CIWEIMAO_REJECT_CATS = {"言情", "耽美", "百合", "女频", "纯爱"}

# Negative content lexicon: romance, farming, palace/household drama, period family
REJECT_WORDS = [
    "王妃", "夫君", "相公", "娘子", "庶妹", "庶女", "嫡姐", "嫡女", "后宅", "宅斗", "宫斗",
    "小产", "嫁妆", "丫鬟", "奴婢", "婆母", "婆婆", "大嫂", "二嫂", "分家", "媒婆", "定亲",
    "和离", "休书", "小娇妻", "霸总", "怀了", "孕吐", "萌宝", "爹地", "妈咪", "离婚协议",
    "白月光", "追妻", "侧妃", "姨娘", "通房", "绣花", "织布", "种地", "开荒", "极品亲戚",
    "摄政王", "世子妃", "太子妃", "本宫", "臣妾", "奴才", "小主", "宠幸", "侍寝", "凤冠霞帔",
    "十里红妆", "主母", "当家主母", "老夫人", "姨太太", "少奶奶", "喜婆", "洞房花烛",
    "娇嗔", "小脸一红", "心肝", "乖宝", "崽崽", "知青", "工分", "生产队", "供销社", "粮票", "布票",
]

# Explicit NSFW filter (keep corpus clean for university course project)
NSFW_WORDS = [
    "肉棒", "阴茎", "淫水", "嫩穴", "蜜穴", "高潮", "潮吹", "射精", "精液", "巨乳", "揉捏",
    "抽插", "操得", "骚逼", "淫荡", "淫叫", "呻吟", "花穴", "肉穴", "阴唇", "龟头", "做爱", "群交",
]

# Positive high-dopamine 'shuangwen' lexicons with weights
SHUANG_TIERS: list[tuple[float, list[str]]] = [
    # Tier 1: System / cheat / invincible / instant-gratification power fantasy (weight 3.0)
    (
        3.0,
        [
            "系统", "叮！", "叮，", "【叮", "宿主", "恭喜宿主", "签到", "抽奖", "属性面板", "面板",
            "经验值", "技能点", "任务奖励", "系统商城", "金手指", "百倍", "万倍", "千倍",
            "暴击", "熟练度", "模拟器", "无敌", "秒杀", "越级", "神豪", "返利", "加点",
            "吞噬", "进化点", "外挂", "满级", "神级", "亿万", "十倍", "词条", "升级", "开局",
        ],
    ),
    # Tier 2: Face-slapping / shock / hype / dominance pacing (weight 2.5)
    (
        2.5,
        [
            "冷笑", "嗤笑", "震惊", "骇然", "倒吸一口凉气", "瞳孔骤缩", "满脸不可思议",
            "恐怖如斯", "蝼蚁", "废物", "跪下", "一拳", "轰飞", "碾压", "杀意", "霸气",
            "震撼", "鸦雀无声", "全场寂静", "死寂", "惊骇", "脸色大变", "目瞪口呆", "惊呼",
            "打脸", "嚣张", "狂妄", "找死", "装逼", "霸道", "吊打", "瑟瑟发抖", "跪地求饶",
            "不敢置信", "骇人听闻", "狂喜", "嘴角勾起", "不屑", "蔑视", "爆裂", "炸裂",
        ],
    ),
    # Tier 3: Xuanhuan / Xianxia / cultivation progression (weight 1.8)
    (
        1.8,
        [
            "灵气", "斗气", "真气", "灵力", "修为", "突破", "炼气", "筑基", "金丹", "元婴",
            "化神", "渡劫", "宗门", "丹药", "功法", "武技", "法宝", "秘境", "妖兽", "灵石",
            "剑意", "圣地", "仙界", "神界", "血脉", "传承", "武魂", "大帝", "天骄", "圣子",
            "神体", "境界", "强者", "至尊", "法则", "神通", "飞升", "魔兽", "圣人", "仙帝",
            "神帝", "准帝", "剑气", "灵脉", "阵法", "炼丹", "天劫", "雷劫", "洞天", "斗宗",
        ],
    ),
    # Tier 4: Apocalypse / LitRPG / superpower / urban war-god / infinite-flow (weight 1.8)
    (
        1.8,
        [
            "丧尸", "末世", "异能", "觉醒", "副本", "BOSS", "Boss", "boss", "爆率", "装备", "公会", "玩家",
            "转职", "战力", "属性", "机甲", "星际", "虫族", "战神", "龙王", "兵王", "神医",
            "透视", "赌石", "鉴宝", "灵异", "诡异", "轮回", "主神", "无限流", "御兽", "灵宠",
            "精灵", "进化", "技能", "魔法", "魔力", "地下城", "领主", "召唤", "卡牌", "超凡",
        ],
    ),
]

REJECT_WORDS_RE = re.compile("|".join(re.escape(w) for w in REJECT_WORDS))
NSFW_WORDS_RE = re.compile("|".join(re.escape(w) for w in NSFW_WORDS))
SHUANG_TIER_RES = [
    (w, re.compile("|".join(re.escape(tok) for tok in words))) for w, words in SHUANG_TIERS
]

NORM_TITLE_STRIP_RE = re.compile(
    r"(?:[\s\-_·•:：\[\]【】()（）《》<>]|全本|完结|精校版?|无删减|校对版|最新章节)+"
)


@dataclass
class FilterConfig:
    min_chapter_chars: int = 400
    max_chapter_chars: int = 30_000
    min_book_chapters: int = 15
    min_book_chars: int = 50_000
    min_cjk_ratio: float = 0.70
    max_trad_ratio: float = 0.025
    max_reject_density: float = 4.5
    max_nsfw_density: float = 2.0
    min_shuang_score: float = 15.0
    min_shuang_to_reject_ratio: float = 4.0


@dataclass
class BookRecord:
    book_id: str
    norm_title: str
    title: str
    source: str
    category: str
    clean_chapters: int
    clean_chars: int
    shuang_score: float
    reject_density: float
    nsfw_density: float
    she_ratio: float
    dialogue_ratio: float
    status: str
    reason: str
    shard_path: str


def normalize_title(title: str) -> str:
    """Normalize a book title for cross-shard / cross-dataset deduplication."""
    t = title.strip()
    # wdndev titles frequently look like '书名-作者'
    if "-" in t:
        left, right = t.rsplit("-", 1)
        if len(left.strip()) >= 2 and 1 <= len(right.strip()) <= 12:
            t = left.strip()
    t = NORM_TITLE_STRIP_RE.sub("", t).lower()
    return t


def is_cjk_or_punct(ch: str) -> bool:
    code = ord(ch)
    return (
        (0x4E00 <= code <= 0x9FFF)
        or (0x3000 <= code <= 0x303F)
        or (0xFF00 <= code <= 0xFFEF)
        or ch in "\n\r\t，。！？：；、“”‘’（）《》……——,.!?:;\"'()0123456789"
    )


def strip_non_bmp(text: str) -> str:
    """Drop supplementary (>0xFFFF) and surrogate code points so UTF-16LE is 1:1 with chars."""
    if text.isascii():
        return text
    # Fast check: most Chinese novel strings are purely BMP
    try:
        raw = text.encode("utf-16-le")
        if len(raw) == 2 * len(text):
            return text
    except UnicodeEncodeError:
        pass
    return "".join(ch for ch in text if ord(ch) < 0xD800 or (0xE000 <= ord(ch) <= 0xFFFF))


def clean_chapter_text(text: str, cfg: FilterConfig) -> str | None:
    """Clean a single chapter's body; return None if noisy, too short, garbled, or Traditional."""
    if not text:
        return None
    text = CTRL_CHARS_RE.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("「", "“").replace("」", "”").replace("『", "“").replace("』", "”")
    text = DOTS_ELLIPSIS_RE.sub("……", text)
    text = strip_non_bmp(text)

    kept_lines: list[str] = []
    for line in text.split("\n"):
        line = MULTI_SPACE_RE.sub(" ", line).strip()
        if not line:
            continue
        if AD_LINE_RE.search(line):
            continue
        kept_lines.append(line)

    if not kept_lines:
        return None

    cleaned = "\n".join(kept_lines)
    cleaned = MULTI_NEWLINE_RE.sub("\n", cleaned)
    n = len(cleaned)
    if n < cfg.min_chapter_chars or n > cfg.max_chapter_chars:
        return None

    # Fast CJK + Chinese punctuation ratio check on up to 2,000 sampled chars
    sample = cleaned if n <= 2000 else cleaned[:: max(1, n // 2000)]
    cjk_ok = sum(1 for ch in sample if is_cjk_or_punct(ch))
    if cjk_ok / len(sample) < cfg.min_cjk_ratio:
        return None

    # Reject pathological repetition (e.g. "啊啊啊啊..." spam)
    if len(set(sample)) < 40:
        return None

    # Reject Traditional Chinese chapters to keep simplified char vocab compact
    trad_hits = sum(1 for ch in sample if ch in TRAD_CHARS)
    if trad_hits / len(sample) > cfg.max_trad_ratio:
        return None

    return cleaned


def clean_chapter_title(title: str) -> str:
    t = CTRL_CHARS_RE.sub("", title or "")
    t = MULTI_SPACE_RE.sub(" ", t).strip()
    return strip_non_bmp(t)[:80]


def sample_book_text(chapters: list[tuple[str, str]], max_chars: int = 150_000) -> str:
    """Sample beginning, middle, and end chapters evenly for fast book-level scoring."""
    total = sum(len(body) for _, body in chapters)
    if total <= max_chars:
        return "\n".join(body for _, body in chapters)

    n = len(chapters)
    # Pick first 6, middle 6, last 4 chapters (deduplicated, preserving order)
    idxs = sorted(
        set(list(range(min(6, n))) + list(range(max(0, n // 2 - 3), min(n, n // 2 + 3))) + list(range(max(0, n - 4), n)))
    )
    parts: list[str] = []
    acc = 0
    for i in idxs:
        body = chapters[i][1]
        parts.append(body)
        acc += len(body)
        if acc >= max_chars:
            break
    return "\n".join(parts)[:max_chars]


def evaluate_book(
    book_id: str,
    title: str,
    source: str,
    category: str,
    raw_chapters: list[tuple[str, str]],
    cfg: FilterConfig,
    shard_path: str,
) -> tuple[BookRecord, list[tuple[str, str]]]:
    """Clean chapters and decide whether a book qualifies as pure 'shuangwen'."""
    clean_title = strip_non_bmp(MULTI_SPACE_RE.sub(" ", (title or "").strip()))[:100]
    norm_t = normalize_title(clean_title)

    def reject(
        reason: str,
        ch_count: int = 0,
        ch_chars: int = 0,
        shuang: float = 0.0,
        rej_d: float = 0.0,
        nsfw_d: float = 0.0,
        she_r: float = 0.0,
        dial_r: float = 0.0,
    ) -> tuple[BookRecord, list[tuple[str, str]]]:
        return (
            BookRecord(
                book_id=book_id,
                norm_title=norm_t,
                title=clean_title,
                source=source,
                category=category,
                clean_chapters=ch_count,
                clean_chars=ch_chars,
                shuang_score=round(shuang, 2),
                reject_density=round(rej_d, 2),
                nsfw_density=round(nsfw_d, 2),
                she_ratio=round(she_r, 3),
                dialogue_ratio=round(dial_r, 3),
                status="reject",
                reason=reason,
                shard_path=shard_path,
            ),
            [],
        )

    if not norm_t:
        return reject("empty_title")
    if category in CIWEIMAO_REJECT_CATS:
        return reject(f"reject_category:{category}")
    if REJECT_TITLE_RE.search(clean_title):
        return reject("reject_title_romance_farming")
    if len(raw_chapters) < cfg.min_book_chapters:
        return reject("too_few_raw_chapters")

    # Early-probe first 10 chapters before cleaning the entire book to save CPU on rejected books
    clean_chaps: list[tuple[str, str]] = []
    clean_chars = 0
    for ctitle, body in raw_chapters:
        ct = clean_chapter_title(ctitle)
        if ct and META_CHAPTER_TITLE_RE.search(ct):
            continue
        cleaned = clean_chapter_text(body, cfg)
        if cleaned is None:
            continue
        clean_chaps.append((ct, cleaned))
        clean_chars += len(cleaned)

    if len(clean_chaps) < cfg.min_book_chapters or clean_chars < cfg.min_book_chars:
        return reject("too_short_after_clean", len(clean_chaps), clean_chars)

    sample = sample_book_text(clean_chaps)
    scale = max(len(sample) / 10_000.0, 0.1)

    nsfw_density = len(NSFW_WORDS_RE.findall(sample)) / scale
    if nsfw_density >= cfg.max_nsfw_density:
        return reject("nsfw_content", len(clean_chaps), clean_chars, 0.0, 0.0, nsfw_density)

    reject_density = len(REJECT_WORDS_RE.findall(sample)) / scale
    he_cnt = sample.count("他")
    she_cnt = sample.count("她")
    she_ratio = she_cnt / max(he_cnt + she_cnt, 1)

    dialogue_quotes = sample.count("“")
    dialogue_ratio = min(1.0, (dialogue_quotes * 25.0) / max(len(sample), 1))

    shuang_score = 0.0
    for weight, regex in SHUANG_TIER_RES:
        shuang_score += weight * (len(regex.findall(sample)) / scale)
    if BOOST_TITLE_RE.search(clean_title):
        shuang_score += 8.0

    if reject_density >= cfg.max_reject_density:
        return reject(
            "romance_farming_content",
            len(clean_chaps),
            clean_chars,
            shuang_score,
            reject_density,
            nsfw_density,
            she_ratio,
            dialogue_ratio,
        )

    if she_ratio > 0.65 and reject_density > 2.0:
        return reject(
            "stealth_female_romance",
            len(clean_chaps),
            clean_chars,
            shuang_score,
            reject_density,
            nsfw_density,
            she_ratio,
            dialogue_ratio,
        )

    if shuang_score < cfg.min_shuang_score:
        return reject(
            "low_shuangwen_score",
            len(clean_chaps),
            clean_chars,
            shuang_score,
            reject_density,
            nsfw_density,
            she_ratio,
            dialogue_ratio,
        )

    if reject_density > 0 and shuang_score < cfg.min_shuang_to_reject_ratio * reject_density:
        return reject(
            "low_shuang_to_reject_ratio",
            len(clean_chaps),
            clean_chars,
            shuang_score,
            reject_density,
            nsfw_density,
            she_ratio,
            dialogue_ratio,
        )

    rec = BookRecord(
        book_id=book_id,
        norm_title=norm_t,
        title=clean_title,
        source=source,
        category=category,
        clean_chapters=len(clean_chaps),
        clean_chars=clean_chars,
        shuang_score=round(shuang_score, 2),
        reject_density=round(reject_density, 2),
        nsfw_density=round(nsfw_density, 2),
        she_ratio=round(she_ratio, 3),
        dialogue_ratio=round(dialogue_ratio, 3),
        status="keep",
        reason="ok",
        shard_path=shard_path,
    )
    return rec, clean_chaps


def iter_wdndev_books(jsonl_path: Path) -> Iterable[tuple[str, str, list[tuple[str, str]]]]:
    """Stream contiguous books from a wdndev JSONL shard."""
    cur_title: str | None = None
    cur_chapters: list[tuple[str, str]] = []
    with jsonl_path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            title = str(obj.get("title", "")).strip()
            chapter = str(obj.get("chapter", "")).strip()
            text = str(obj.get("text", ""))
            if cur_title is not None and title != cur_title:
                yield cur_title, "wdndev", cur_chapters
                cur_chapters = []
            cur_title = title
            cur_chapters.append((chapter, text))
    if cur_title is not None and cur_chapters:
        yield cur_title, "wdndev", cur_chapters


def iter_ciweimao_books(parquet_path: Path) -> Iterable[tuple[str, str, list[tuple[str, str]]]]:
    """Stream books one at a time from a ciweimao Parquet shard (low RAM for 8 GB WSL)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(parquet_path)
    for batch in pf.iter_batches(batch_size=1, columns=["data"]):
        col = batch.column(0)
        for item in col.to_pylist():
            if not item:
                continue
            try:
                obj = json.loads(item)
            except json.JSONDecodeError:
                continue
            title = str(obj.get("title", "")).strip()
            category = str(obj.get("novel_category", "")).strip() or "ciweimao"
            toc = obj.get("toc_list") or []
            chapters: list[tuple[str, str]] = []
            for ch in toc:
                if not isinstance(ch, dict):
                    continue
                if ch.get("chapter_lock"):
                    continue
                ct = str(ch.get("chapter_title", "")).strip()
                body = str(ch.get("toc_content", ""))
                if body:
                    chapters.append((ct, body))
            del obj, toc
            yield title, category, chapters
        del batch, col
        pa.default_memory_pool().release_unused()


def process_one_raw_file(
    task: tuple[str, str, str, dict, bool],
) -> tuple[str, list[dict]]:
    """Worker entrypoint: scan one raw file and write accepted clean books to a shard."""
    source, raw_file_str, clean_shards_dir_str, cfg_dict, force = task
    cfg = FilterConfig(**cfg_dict)
    raw_file = Path(raw_file_str)
    clean_shards_dir = Path(clean_shards_dir_str)
    clean_shards_dir.mkdir(parents=True, exist_ok=True)

    stem = f"{source}__{raw_file.stem}"
    out_jsonl = clean_shards_dir / f"{stem}.jsonl"
    out_meta = clean_shards_dir / f"{stem}.meta.json"
    done_flag = clean_shards_dir / f"{stem}.done"

    if not force and done_flag.exists() and out_meta.exists() and out_jsonl.exists():
        records = json.loads(out_meta.read_text(encoding="utf-8"))
        return stem, records

    tmp_jsonl = clean_shards_dir / f"{stem}.jsonl.tmp"
    records: list[dict] = []
    book_seq = 0

    iterator = (
        iter_wdndev_books(raw_file) if source == "wdndev" else iter_ciweimao_books(raw_file)
    )

    with tmp_jsonl.open("w", encoding="utf-8") as fout:
        for title, category, raw_chaps in iterator:
            book_seq += 1
            book_id = f"{stem}:{book_seq}"
            rec, clean_chaps = evaluate_book(
                book_id=book_id,
                title=title,
                source=source,
                category=category,
                raw_chapters=raw_chaps,
                cfg=cfg,
                shard_path=str(out_jsonl),
            )
            records.append(asdict(rec))
            if rec.status == "keep":
                json.dump(
                    {
                        "book_id": book_id,
                        "title": rec.title,
                        "chapters": clean_chaps,
                    },
                    fout,
                    ensure_ascii=False,
                )
                fout.write("\n")
            del clean_chaps, raw_chaps
            if book_seq % 25 == 0:
                gc.collect()

    os.replace(tmp_jsonl, out_jsonl)
    out_meta.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    done_flag.write_text("ok\n", encoding="utf-8")
    return stem, records


def run_scan(args: argparse.Namespace) -> Path:
    """Pass 1: clean & filter all raw shards in parallel, emit global book manifest."""
    raw_dir: Path = args.raw_dir
    clean_dir: Path = args.clean_dir or (raw_dir / "cleaned")
    shards_dir = clean_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    cfg = FilterConfig(
        min_book_chapters=args.min_book_chapters,
        min_book_chars=args.min_book_chars,
        min_shuang_score=args.min_shuang_score,
        max_reject_density=args.max_reject_density,
    )

    tasks: list[tuple[str, str, str, dict, bool]] = []
    if "wdndev" in args.sources:
        wd_dir = raw_dir / "wdndev"
        if wd_dir.exists():
            for p in sorted(wd_dir.glob("*.jsonl")):
                tasks.append(("wdndev", str(p), str(shards_dir), asdict(cfg), args.force))
    if "ciweimao" in args.sources:
        cw_dir = raw_dir / "ciweimao"
        if cw_dir.exists():
            for p in sorted(cw_dir.glob("*.parquet")):
                tasks.append(("ciweimao", str(p), str(shards_dir), asdict(cfg), args.force))

    if not tasks:
        raise FileNotFoundError(f"No raw .jsonl or .parquet files found under {raw_dir}")

    print(
        f"[scan] Processing {len(tasks)} raw shards with {args.workers} workers -> {clean_dir}",
        flush=True,
    )
    t0 = time.time()
    all_records: list[dict] = []

    if args.workers <= 1:
        for idx, task in enumerate(tasks, 1):
            stem, recs = process_one_raw_file(task)
            all_records.extend(recs)
            kept = sum(1 for r in recs if r["status"] == "keep")
            print(f"[scan] ({idx}/{len(tasks)}) {stem}: {kept}/{len(recs)} books kept", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(process_one_raw_file, t): t for t in tasks}
            done = 0
            for fut in as_completed(futs):
                stem, recs = fut.result()
                done += 1
                all_records.extend(recs)
                kept = sum(1 for r in recs if r["status"] == "keep")
                kept_chars = sum(r["clean_chars"] for r in recs if r["status"] == "keep")
                print(
                    f"[scan] ({done}/{len(tasks)}) {stem}: {kept}/{len(recs)} kept "
                    f"({kept_chars / 1e6:.1f}M chars)",
                    flush=True,
                )

    # Global deduplication across shards/sources by norm_title (keep largest copy)
    best_by_title: dict[str, dict] = {}
    for rec in all_records:
        if rec["status"] != "keep":
            continue
        nt = rec["norm_title"]
        prev = best_by_title.get(nt)
        if prev is None or rec["clean_chars"] > prev["clean_chars"]:
            best_by_title[nt] = rec

    winner_ids = {r["book_id"] for r in best_by_title.values()}
    for rec in all_records:
        if rec["status"] == "keep" and rec["book_id"] not in winner_ids:
            rec["status"] = "reject"
            rec["reason"] = "duplicate_title"

    manifest_path = clean_dir / "book_manifest.tsv"
    fieldnames = [
        "book_id",
        "status",
        "reason",
        "source",
        "category",
        "title",
        "norm_title",
        "clean_chapters",
        "clean_chars",
        "shuang_score",
        "reject_density",
        "nsfw_density",
        "she_ratio",
        "dialogue_ratio",
        "shard_path",
    ]
    all_records.sort(key=lambda r: (0 if r["status"] == "keep" else 1, -r["shuang_score"], -r["clean_chars"]))
    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(all_records)

    kept_books = [r for r in all_records if r["status"] == "keep"]
    total_kept_chars = sum(r["clean_chars"] for r in kept_books)
    elapsed = time.time() - t0
    print(
        f"[scan] Done in {elapsed / 60.0:.1f} min: "
        f"{len(kept_books)}/{len(all_records)} unique books kept, "
        f"{total_kept_chars / 1e9:.2f}B clean chars -> {manifest_path}",
        flush=True,
    )
    return manifest_path


def format_book_text(title: str, chapters: list[list[str] | tuple[str, str]]) -> str:
    """Format a cleaned book with lightweight chapter boundaries."""
    parts = [f"《{title}》\n"]
    for ctitle, body in chapters:
        if ctitle:
            parts.append(f"{ctitle}\n{body}\n")
        else:
            parts.append(f"{body}\n")
    return "\n".join(parts)


def text_to_bmp_u16(text: str) -> np.ndarray:
    """Convert BMP string to uint16 UTF-16LE code units in C speed."""
    raw = text.encode("utf-16-le")
    if len(raw) != 2 * len(text):
        text = strip_non_bmp(text)
        raw = text.encode("utf-16-le")
    return np.frombuffer(raw, dtype=np.uint16)


def run_tokenize(args: argparse.Namespace) -> None:
    """Pass 2: rank top shuangwen books, split strictly by book, build train-only vocab, emit uint16."""
    raw_dir: Path = args.raw_dir
    clean_dir: Path = args.clean_dir or (raw_dir / "cleaned")
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = clean_dir / "book_manifest.tsv"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing manifest: {manifest_path} (run `scan` first)")

    all_rows: list[dict] = []
    with manifest_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            row["clean_chapters"] = int(row["clean_chapters"])
            row["clean_chars"] = int(row["clean_chars"])
            row["shuang_score"] = float(row["shuang_score"])
            row["reject_density"] = float(row["reject_density"])
            all_rows.append(row)

    kept_pool = [r for r in all_rows if r["status"] == "keep"]
    rejected_rows = [r for r in all_rows if r["status"] != "keep"]
    if not kept_pool:
        raise RuntimeError("No books passed the shuangwen filter! Consider lowering --min-shuang-score.")

    # Rank by shuang_score descending so cap always keeps the purest power-fantasy books.
    # When multiple sources are present, optional per-source cap keeps mainstream wdndev dominant.
    kept_pool.sort(key=lambda r: (-r["shuang_score"], -r["clean_chars"]))
    present_sources = {r["source"] for r in kept_pool}

    selected: list[dict] = []
    acc_chars = 0
    ciweimao_acc = 0
    for r in kept_pool:
        if args.max_chars > 0 and acc_chars >= args.max_chars and len(selected) >= 20:
            break
        if (
            len(present_sources) > 1
            and r["source"] == "ciweimao"
            and args.ciweimao_max_chars >= 0
            and ciweimao_acc >= args.ciweimao_max_chars
        ):
            continue
        selected.append(r)
        acc_chars += r["clean_chars"]
        if r["source"] == "ciweimao":
            ciweimao_acc += r["clean_chars"]

    # Deterministic book-level split (val/test sampled uniformly from the selected top pool)
    rng = random.Random(args.seed)
    shuffled = list(selected)
    rng.shuffle(shuffled)

    val_target = min(args.val_chars, int(acc_chars * 0.05))
    test_target = min(args.test_chars, int(acc_chars * 0.05))

    split_map: dict[str, str] = {}
    val_books: list[dict] = []
    test_books: list[dict] = []
    train_books: list[dict] = []
    val_acc = 0
    test_acc = 0

    for r in shuffled:
        if val_acc < val_target and len(shuffled) - len(val_books) - len(test_books) > 2:
            split_map[r["book_id"]] = "val"
            val_books.append(r)
            val_acc += r["clean_chars"]
        elif test_acc < test_target and len(shuffled) - len(val_books) - len(test_books) > 1:
            split_map[r["book_id"]] = "test"
            test_books.append(r)
            test_acc += r["clean_chars"]
        else:
            split_map[r["book_id"]] = "train"
            train_books.append(r)

    # Top highest-shuangwen subset of TRAIN books for optional Stage 5b cooldown fine-tuning
    train_by_shuang = sorted(train_books, key=lambda r: (-r["shuang_score"], -r["clean_chars"]))
    cooldown_ids: set[str] = set()
    cd_acc = 0
    cd_cap = min(args.cooldown_chars, int(sum(r["clean_chars"] for r in train_books) * 0.25))
    for r in train_by_shuang:
        if cd_acc >= cd_cap and cooldown_ids:
            break
        cooldown_ids.add(r["book_id"])
        cd_acc += r["clean_chars"]

    # Group selected books by shard file so we read each shard strictly sequentially
    shard_to_ids: dict[str, set[str]] = {}
    for r in selected:
        shard_to_ids.setdefault(r["shard_path"], set()).add(r["book_id"])

    print(
        f"[tokenize] Selected {len(selected)}/{len(kept_pool)} books ({acc_chars / 1e9:.2f}B chars): "
        f"train={len(train_books)} ({sum(r['clean_chars'] for r in train_books)/1e9:.2f}B), "
        f"val={len(val_books)} ({val_acc/1e6:.1f}M), "
        f"test={len(test_books)} ({test_acc/1e6:.1f}M), "
        f"cooldown={len(cooldown_ids)} ({cd_acc/1e6:.1f}M)",
        flush=True,
    )

    # Pass 2a: count character frequencies STRICTLY on train split (G6-A requirement)
    t0 = time.time()
    char_counts = np.zeros(65536, dtype=np.int64)
    for shard_path, wanted_ids in sorted(shard_to_ids.items()):
        with Path(shard_path).open("r", encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                bid = obj["book_id"]
                if bid not in wanted_ids or split_map[bid] != "train":
                    continue
                text = format_book_text(obj["title"], obj["chapters"])
                codes = text_to_bmp_u16(text)
                char_counts += np.bincount(codes, minlength=65536)

    total_train_chars = int(char_counts.sum())
    nonzero = np.nonzero(char_counts)[0]
    order = nonzero[np.argsort(-char_counts[nonzero])]
    max_real_chars = max(1, args.vocab_size - len(SPECIAL_TOKENS))
    kept_codepoints = [int(cp) for cp in order[:max_real_chars] if char_counts[cp] >= args.min_char_freq]

    id2char = list(SPECIAL_TOKENS) + [chr(cp) for cp in kept_codepoints]
    char2id = {ch: idx for idx, ch in enumerate(id2char)}

    lut = np.full(65536, UNK_ID, dtype=np.uint16)
    for idx, cp in enumerate(kept_codepoints, start=len(SPECIAL_TOKENS)):
        lut[cp] = idx

    covered_train = int(char_counts[kept_codepoints].sum())
    train_oov_rate = 1.0 - (covered_train / max(total_train_chars, 1))
    print(
        f"[tokenize] Train-only vocab built in {time.time() - t0:.1f}s: "
        f"vocab_size={len(id2char)}, unique_train_chars={len(nonzero)}, "
        f"train_coverage={100.0 * (1.0 - train_oov_rate):.3f}% (OOV={100.0 * train_oov_rate:.4f}%)",
        flush=True,
    )

    # Pass 2b: stream encode into uint16 binaries in out_dir
    t1 = time.time()
    bos_arr = np.array([BOS_ID], dtype=np.uint16)
    eos_arr = np.array([EOS_ID], dtype=np.uint16)

    tmp_paths = {
        name: out_dir / f"{name}.bin.tmp" for name in ("train", "val", "test", "cooldown")
    }
    token_counts = {"train": 0, "val": 0, "test": 0, "cooldown": 0}
    unk_counts = {"train": 0, "val": 0, "test": 0, "cooldown": 0}

    # Shuffle shard iteration order deterministically so train.bin mixes sources & styles
    shard_items = sorted(shard_to_ids.items())
    rng.shuffle(shard_items)

    files_out = {name: p.open("wb") for name, p in tmp_paths.items()}
    try:
        for shard_path, wanted_ids in shard_items:
            with Path(shard_path).open("r", encoding="utf-8") as f:
                for line in f:
                    obj = json.loads(line)
                    bid = obj["book_id"]
                    if bid not in wanted_ids:
                        continue
                    split = split_map[bid]
                    text = format_book_text(obj["title"], obj["chapters"])
                    encoded = lut[text_to_bmp_u16(text)]
                    unk_n = int(np.count_nonzero(encoded == UNK_ID))
                    tok_n = int(encoded.size) + 2

                    fp = files_out[split]
                    bos_arr.tofile(fp)
                    encoded.tofile(fp)
                    eos_arr.tofile(fp)
                    token_counts[split] += tok_n
                    unk_counts[split] += unk_n

                    if bid in cooldown_ids:
                        cfp = files_out["cooldown"]
                        bos_arr.tofile(cfp)
                        encoded.tofile(cfp)
                        eos_arr.tofile(cfp)
                        token_counts["cooldown"] += tok_n
                        unk_counts["cooldown"] += unk_n
    finally:
        for fp in files_out.values():
            fp.close()

    for name, tmp_p in tmp_paths.items():
        os.replace(tmp_p, out_dir / f"{name}.bin")

    # Write vocab.json, meta.json, stats.json, and inspectable TSV manifests
    (out_dir / "vocab.json").write_text(
        json.dumps(
            {
                "vocab_size": len(id2char),
                "unk_id": UNK_ID,
                "bos_id": BOS_ID,
                "eos_id": EOS_ID,
                "id2char": id2char,
                "char2id": char2id,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    meta = {
        "dtype": "uint16",
        "vocab_size": len(id2char),
        "unk_id": UNK_ID,
        "bos_id": BOS_ID,
        "eos_id": EOS_ID,
        "seed": args.seed,
        "split_unit": "book",
        "tokens": token_counts,
        "books": {
            "train": len(train_books),
            "val": len(val_books),
            "test": len(test_books),
            "cooldown": len(cooldown_ids),
        },
        "oov_rate": {
            k: round(unk_counts[k] / max(token_counts[k], 1), 6) for k in token_counts
        },
    }
    (out_dir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    reason_counts: dict[str, int] = {}
    for r in rejected_rows:
        reason_counts[r["reason"]] = reason_counts.get(r["reason"], 0) + 1

    stats = {
        "meta": meta,
        "funnel": {
            "total_scanned_books": len(all_rows),
            "passed_shuangwen_filter_books": len(kept_pool),
            "selected_final_books": len(selected),
            "rejected_books": len(rejected_rows),
            "reject_reasons": dict(sorted(reason_counts.items(), key=lambda kv: -kv[1])),
        },
        "top_25_kept_books": [
            {
                "title": r["title"],
                "source": r["source"],
                "category": r["category"],
                "chars": r["clean_chars"],
                "shuang_score": r["shuang_score"],
                "reject_density": r["reject_density"],
                "split": split_map[r["book_id"]],
            }
            for r in selected[:25]
        ],
        "sample_25_rejected_books": [
            {
                "title": r["title"],
                "source": r["source"],
                "reason": r["reason"],
                "shuang_score": r["shuang_score"],
                "reject_density": r["reject_density"],
            }
            for r in rejected_rows[:25]
        ],
    }
    (out_dir / "stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    with (out_dir / "selected_books.tsv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["split", "cooldown", "source", "category", "title", "chapters", "chars", "shuang_score", "reject_density"])
        for r in selected:
            w.writerow([
                split_map[r["book_id"]],
                "1" if r["book_id"] in cooldown_ids else "0",
                r["source"],
                r["category"],
                r["title"],
                r["clean_chapters"],
                r["clean_chars"],
                r["shuang_score"],
                r["reject_density"],
            ])

    with (out_dir / "rejected_sample.tsv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["reason", "source", "category", "title", "chars", "shuang_score", "reject_density"])
        for r in rejected_rows[:500]:
            w.writerow([
                r["reason"],
                r["source"],
                r["category"],
                r["title"],
                r["clean_chars"],
                r["shuang_score"],
                r["reject_density"],
            ])

    total_disk_gb = sum((out_dir / f"{k}.bin").stat().st_size for k in token_counts) / 1e9
    print(
        f"[tokenize] Done in {time.time() - t1:.1f}s -> {out_dir} ({total_disk_gb:.2f} GB total uint16)",
        flush=True,
    )
    for k in ("train", "val", "test", "cooldown"):
        print(
            f"  {k:8s}: {token_counts[k] / 1e6:9.2f}M tokens "
            f"({(out_dir / f'{k}.bin').stat().st_size / 1e6:7.1f} MB) | "
            f"OOV={100.0 * meta['oov_rate'][k]:.4f}%",
            flush=True,
        )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Clean & tokenize Chinese shuangwen web-novel corpus.")
    p.add_argument(
        "mode",
        choices=["scan", "tokenize", "all"],
        help="Pipeline stage to execute.",
    )
    p.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("/mnt/d/web-novels-materials"),
        help="Directory holding raw wdndev/ and ciweimao/ subdirectories.",
    )
    p.add_argument(
        "--clean-dir",
        type=Path,
        default=None,
        help="Intermediate cleaned shard dir (default: <raw-dir>/cleaned, disposable with raw-dir).",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path.home() / "lxr" / "ai06" / "data" / "processed",
        help="Standalone output directory for uint16 binaries and vocab (fast WSL SSD).",
    )
    p.add_argument(
        "--sources",
        nargs="+",
        choices=["wdndev", "ciweimao"],
        default=["wdndev", "ciweimao"],
    )
    p.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 4) // 2)))
    p.add_argument("--force", action="store_true", help="Re-scan shards even if .done marker exists.")
    p.add_argument("--min-book-chapters", type=int, default=15)
    p.add_argument("--min-book-chars", type=int, default=50_000)
    p.add_argument("--min-shuang-score", type=float, default=15.0)
    p.add_argument("--max-reject-density", type=float, default=4.5)
    p.add_argument(
        "--max-chars",
        type=int,
        default=4_000_000_000,
        help="Cap selected corpus size (default 4.0B chars ≈ 8.0 GB uint16; keeps top shuangwen).",
    )
    p.add_argument(
        "--ciweimao-max-chars",
        type=int,
        default=800_000_000,
        help="Cap ciweimao share when mixed with wdndev (default 0.8B chars ≈ 20%%; -1 disables cap).",
    )
    p.add_argument("--val-chars", type=int, default=20_000_000)
    p.add_argument("--test-chars", type=int, default=20_000_000)
    p.add_argument("--cooldown-chars", type=int, default=500_000_000)
    p.add_argument("--vocab-size", type=int, default=6000)
    p.add_argument("--min-char-freq", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    return p


def main() -> None:
    args = build_parser().parse_args()
    if args.mode in ("scan", "all"):
        run_scan(args)
    if args.mode in ("tokenize", "all"):
        run_tokenize(args)


if __name__ == "__main__":
    main()
