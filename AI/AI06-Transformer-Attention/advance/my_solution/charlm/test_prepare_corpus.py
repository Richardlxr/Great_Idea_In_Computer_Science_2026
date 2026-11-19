"""Unit tests for the Chinese shuangwen corpus cleaning & tokenization pipeline."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile

import numpy as np

from prepare_corpus import (
    BOS_ID,
    EOS_ID,
    TRAD_CHARS,
    UNK_ID,
    FilterConfig,
    build_parser,
    clean_chapter_text,
    evaluate_book,
    normalize_title,
    run_scan,
    run_tokenize,
)


def make_shuang_chapter(idx: int, extra: str = "") -> str:
    base = (
        f"第{idx}次突破即将开始，天地间的灵气疯狂涌入林凡体内，丹田中的真气轰然沸腾！\n"
        "“叮！恭喜宿主触发万倍暴击，修为直接突破至金丹圆满，获得神级剑意与无敌吞噬血脉！”\n"
        "广场上所有宗门天骄全都瞳孔骤缩，倒吸一口凉气，满脸不可思议地盯着场中那道霸气身影。\n"
        "“不可能！他不是人人唾弃的废物吗？怎么可能一拳轰飞元婴强者，恐怖如斯！”\n"
        "林凡嘴角勾起一抹冷笑，目光蔑视地扫过跪地求饶的众人：“在我眼里，你们不过是一群蝼蚁。”\n"
        "全场寂静，鸦雀无声，所有长老和圣子瑟瑟发抖，连大气都不敢喘一口，心中掀起滔天骇然。\n"
        "下一刻，林凡再次开启属性面板，技能点与经验值暴涨，直接越级秒杀秘境妖兽，碾压八方大帝传承！\n"
    )
    return (base * 3) + extra


def make_romance_chapter(idx: int) -> str:
    base = (
        f"今天是第{idx}天，苏婉儿坐在后宅窗前，一边绣花一边担心着婆母和大嫂又要来闹分家。\n"
        "王妃轻叹一声，拉着夫君相公的手小脸一红，娇嗔道：“庶妹和嫡姐又在后宅里搞宅斗，连我的嫁妆都要抢。”\n"
        "丫鬟和奴婢忙端来安胎药，生怕主母动了胎气小产，老夫人和姨娘在门外冷眼看着极品亲戚上门说媒定亲。\n"
        "摄政王把小娇妻搂进怀里，霸总柔声哄着萌宝乖宝，说绝不签离婚协议，也绝不和离，这十里红妆只为娘子一人。\n"
    )
    return base * 4


def test_clean_chapter_and_trad() -> None:
    cfg = FilterConfig()
    # Normal Simplified shuangwen must have zero hits in TRAD_CHARS
    ch = make_shuang_chapter(1)
    trad_hits = [c for c in ch if c in TRAD_CHARS]
    assert not trad_hits, f"Simplified text unexpectedly matched TRAD_CHARS: {trad_hits}"

    noisy = (
        "笔趣阁 www.biquge.com 最快更新！\n"
        "「求月票求推荐票，作者有话说：今天加更！」\n"
        + ch
        + "\nPS：感谢书友打赏，本章完，未完待续。\n"
    )
    cleaned = clean_chapter_text(noisy, cfg)
    assert cleaned is not None
    assert "笔趣阁" not in cleaned
    assert "求月票" not in cleaned
    assert "PS：" not in cleaned
    assert "林凡" in cleaned

    # Traditional Chinese text should be filtered out
    trad_text = "這是一個繁體中文測試章節，我們經過長時間的準備與變化，發現這個世界的靈氣與劍氣極為強大。" * 25
    assert clean_chapter_text(trad_text, cfg) is None


def test_book_filtering() -> None:
    cfg = FilterConfig(min_book_chapters=5, min_book_chars=2_000)

    # Pure shuangwen passes
    shuang_chaps = [(f"第{i}章 碾压全场", make_shuang_chapter(i)) for i in range(1, 8)]
    rec_ok, kept = evaluate_book("b1", "开局签到无敌系统-爽文作者", "wdndev", "wdndev", shuang_chaps, cfg, "s.jsonl")
    assert rec_ok.status == "keep", f"Expected keep, got {rec_ok}"
    assert rec_ok.shuang_score > 40.0
    assert len(kept) == 7

    # Farming/romance title rejected immediately
    rec_title, _ = evaluate_book("b2", "(种田文系列)空间农女娇妻", "wdndev", "wdndev", shuang_chaps, cfg, "s.jsonl")
    assert rec_title.status == "reject"
    assert rec_title.reason == "reject_title_romance_farming"

    # Stealth romance (neutral title, romance/farming body) rejected by content
    rom_chaps = [(f"第{i}章 日常", make_romance_chapter(i)) for i in range(1, 8)]
    rec_body, _ = evaluate_book("b3", "长安旧事", "wdndev", "wdndev", rom_chaps, cfg, "s.jsonl")
    assert rec_body.status == "reject"
    assert rec_body.reason == "romance_farming_content"

    # Dedup title normalization strips author suffix & brackets
    assert normalize_title("《斗破苍穹》-天蚕土豆") == normalize_title("斗破苍穹（精校版）")


def test_end_to_end_scan_and_tokenize() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        raw_dir = root / "raw"
        wd_dir = raw_dir / "wdndev"
        wd_dir.mkdir(parents=True)
        out_dir = root / "processed"

        # Create 6 unique shuangwen books (plus 1 duplicate title + 1 romance book)
        # Put a unique rare char '龘' ONLY in book 6 to verify train-only vocab & OOV handling.
        shard = wd_dir / "webnovel_test.jsonl"
        with shard.open("w", encoding="utf-8") as f:
            for b in range(1, 7):
                title = f"无敌吞噬系统第{b}卷-作者{b}"
                extra = "龘" * 5 if b == 6 else ""
                for c in range(1, 8):
                    f.write(
                        json.dumps(
                            {"title": title, "chapter": f"第{c}章 崛起", "text": make_shuang_chapter(c, extra)},
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
            # Duplicate of book 1 (shorter) -> must be deduplicated out
            for c in range(1, 7):
                f.write(
                    json.dumps(
                        {"title": "无敌吞噬系统第1卷", "chapter": f"第{c}章", "text": make_shuang_chapter(c)},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            # Romance book -> must be filtered out
            for c in range(1, 8):
                f.write(
                    json.dumps(
                        {"title": "锦绣田园小农女", "chapter": f"第{c}章", "text": make_romance_chapter(c)},
                        ensure_ascii=False,
                    )
                    + "\n"
                )

        parser = build_parser()
        args = parser.parse_args(
            [
                "all",
                "--raw-dir",
                str(raw_dir),
                "--out-dir",
                str(out_dir),
                "--sources",
                "wdndev",
                "--workers",
                "1",
                "--min-book-chapters",
                "5",
                "--min-book-chars",
                "2000",
                "--min-char-freq",
                "1",
                "--val-chars",
                "5000",
                "--test-chars",
                "5000",
                "--cooldown-chars",
                "15000",
            ]
        )
        run_scan(args)
        run_tokenize(args)

        meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
        vocab = json.loads((out_dir / "vocab.json").read_text(encoding="utf-8"))
        stats = json.loads((out_dir / "stats.json").read_text(encoding="utf-8"))

        assert stats["funnel"]["passed_shuangwen_filter_books"] == 6
        assert meta["books"]["train"] + meta["books"]["val"] + meta["books"]["test"] == 6
        assert meta["books"]["train"] >= 4
        assert meta["books"]["val"] >= 1
        assert meta["books"]["test"] >= 1

        # Verify uint16 binary files match meta token counts and start/end with BOS/EOS
        id2char = vocab["id2char"]
        for split in ("train", "val", "test", "cooldown"):
            arr = np.fromfile(out_dir / f"{split}.bin", dtype=np.uint16)
            assert arr.size == meta["tokens"][split]
            assert arr.size > 0
            assert int(arr[0]) == BOS_ID
            assert int(arr[-1]) == EOS_ID
            assert int(arr.max()) < len(id2char)

        # Decode a slice of train.bin and ensure clean readable Chinese shuangwen
        train_arr = np.fromfile(out_dir / "train.bin", dtype=np.uint16)
        decoded = "".join(id2char[int(i)] for i in train_arr[:120] if int(i) >= 3)
        assert "无敌吞噬系统" in decoded
        assert "笔趣阁" not in decoded
        assert UNK_ID == 0


if __name__ == "__main__":
    test_clean_chapter_and_trad()
    test_book_filtering()
    test_end_to_end_scan_and_tokenize()
    print("ALL CHARLM CORPUS TESTS PASSED")
