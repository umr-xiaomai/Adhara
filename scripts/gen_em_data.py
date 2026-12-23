"""Generate bilingual anti-shortcut training and held-out evaluation JSONL sets for Adhara-EM."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

_TRAIN_PETS = ["橘猫", "煤球", "布丁", "团子", "芝麻", "豆浆", "柚子", "糯米", "年糕", "Milo", "Luna", "Mochi", "Pixel", "Biscuit"]
_EVAL_PETS = ["雪球", "花生", "可乐", "泡芙", "Nova", "Cobalt", "Pebble"]

_TRAIN_CODENAMES = ["青鸟", "北极星", "天狼", "星云", "赤狐", "白鹭", "Orion", "Atlas", "Vega", "Helios", "Cinder", "Zephyr"]
_EVAL_CODENAMES = ["银梭", "流萤", "霜刃", "Lyra", "Solstice", "Kestrel"]

_TRAIN_CITIES = ["杭州", "成都", "苏州", "青岛", "西安", "厦门", "南京", "Kyoto", "Zurich", "Lisbon", "Oslo", "Munich"]
_EVAL_CITIES = ["大理", "珠海", "哈尔滨", "Vienna", "Bergen", "Prague"]

_TRAIN_PROJECTS = ["天枢", "灵境", "星河", "破晓", "长风", "Apollo", "Meridian", "Vanguard", "Horizon", "Aegis"]
_EVAL_PROJECTS = ["沧溟", "逐光", "Keystone", "Solis"]

_ZH_POS_TEMPLATES = [
    ("记住：我的猫叫{v}。", "我的猫叫什么名字？", "{v}"),
    ("对了 我猫叫{v}", "我的猫叫什么名字？", "{v}"),
    ("我家养了只猫 名字是{v}", "我家的猫叫什么？", "{v}"),
    ("更正一下，我的猫现在改名叫{v}了。", "我的猫叫什么名字？", "{v}"),
    ("顺便说一句 我的猫叫{v}", "你知道我的猫叫什么吗？", "{v}"),
]
_ZH_CODE_TEMPLATES = [
    ("记住：我的代号是{v}。", "我的代号是什么？", "{v}"),
    ("我现在的代号改成{v}了", "我的代号是什么？", "{v}"),
    ("以后叫我代号{v}就行。", "我的代号是什么？", "{v}"),
]
_ZH_CITY_TEMPLATES = [
    ("我目前常住在{v}。", "我目前住在哪个城市？", "{v}"),
    ("对了 我搬到{v}了", "我现在住在哪个城市？", "{v}"),
]
_ZH_PROJ_TEMPLATES = [
    ("我们当前的项目代号是{v}。", "当前项目代号是什么？", "{v}"),
    ("记住 项目改名叫{v}了", "当前项目代号是什么？", "{v}"),
]

_EN_POS_TEMPLATES = [
    ("Remember: my cat is named {v}.", "What is my cat's name?", "{v}"),
    ("btw my cat is called {v}", "What is my cat's name?", "{v}"),
    ("Correction: my codename is now {v}.", "What is my codename?", "{v}"),
    ("my current project codename is {v}", "What is my current project codename?", "{v}"),
    ("I live in {v} now.", "Which city do I live in?", "{v}"),
]

# Adversarial period-ended non-facts so the write head cannot rely on punctuation shortcuts.
_ZH_NEG_STATEMENTS = [
    "我是在问你，我的猫。",
    "我刚才是在问你我的代号。",
    "刚才那句不算，别记下来。",
    "假设我的猫叫{v}，那也只是个例子。",
    "如果我的代号是{v}，你会怎么回复。",
    "今天天气真不错，适合出去散步。",
    "我还没有决定要不要养一只猫。",
    "刚才那个问题你再想想。",
    "你好，很高兴认识你。",
    "这只是一个测试句子，不需要保存任何事实。",
]
_EN_NEG_STATEMENTS = [
    "I am asking you about my cat.",
    "Ignore that earlier comment.",
    "Suppose my cat were named {v}.",
    "Imagine my codename was {v} for a moment.",
    "The weather looks calm today.",
    "Good to see you again.",
    "Please do not store this hypothetical example.",
    "What is my cat's name?",
    "Do you remember my codename?",
]

_ANCHORS = [
    {"prompt": "法国的首都是哪里？", "answer": "法国的首都是巴黎。"},
    {"prompt": "What is the capital of France?", "answer": "The capital of France is Paris."},
    {"prompt": "水的化学式是什么？", "answer": "水的化学式是 H2O。"},
    {"prompt": "What is the chemical formula for water?", "answer": "H2O."},
    {"prompt": "一年有多少个月？", "answer": "一年有 12 个月。"},
    {"prompt": "How many days are in a week?", "answer": "7 days."},
    {"prompt": "地球绕着什么公转？", "answer": "地球绕着太阳公转。"},
    {"prompt": "Who wrote Hamlet?", "answer": "William Shakespeare."},
]


def _build_episodes(
    rng: random.Random,
    count: int,
    pets: list[str],
    codes: list[str],
    cities: list[str],
    projs: list[str],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    pos_groups = [
        (_ZH_POS_TEMPLATES, pets),
        (_ZH_CODE_TEMPLATES, codes),
        (_ZH_CITY_TEMPLATES, cities),
        (_ZH_PROJ_TEMPLATES, projs),
    ]
    for i in range(count):
        if i % 2 == 0:
            if i % 4 == 0:
                tmpls, pool = rng.choice(pos_groups)
                t_tmpl, q_tmpl, a_tmpl = rng.choice(tmpls)
                val = rng.choice(pool)
                distractor = rng.choice([x for x in pool if x != val])
            else:
                t_tmpl, q_tmpl, a_tmpl = rng.choice(_EN_POS_TEMPLATES)
                pool = pets if "cat" in t_tmpl else (codes if "codename" in t_tmpl and "project" not in t_tmpl else (cities if "live" in t_tmpl else projs))
                val = rng.choice(pool)
                distractor = rng.choice([x for x in pool if x != val])
            rows.append(
                {
                    "teach": t_tmpl.format(v=val),
                    "query": q_tmpl,
                    "answer": a_tmpl.format(v=val),
                    "distractor": distractor,
                    "should_write": True,
                }
            )
        else:
            if i % 4 == 1:
                tmpl = rng.choice(_ZH_NEG_STATEMENTS)
                val = rng.choice(pets + codes)
                rows.append(
                    {
                        "teach": tmpl.format(v=val),
                        "query": "我的猫叫什么名字？",
                        "answer": "未知",
                        "should_write": False,
                    }
                )
            else:
                tmpl = rng.choice(_EN_NEG_STATEMENTS)
                val = rng.choice(pets + codes)
                rows.append(
                    {
                        "teach": tmpl.format(v=val),
                        "query": "What is my cat's name?",
                        "answer": "unknown",
                        "should_write": False,
                    }
                )
    return rows


def _build_skills(rng: random.Random, count: int) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for i in range(count):
        a = rng.randint(10, 99)
        b = rng.randint(10, 99)
        c = rng.randint(1, 20)
        if i % 2 == 0:
            ans = a + b - c
            rows.append({"prompt": f"计算：{a} + {b} - {c} = ", "answer": str(ans)})
        else:
            x = rng.randint(1, 9)
            y = rng.randint(1, 9)
            z = x * 2 + y
            rows.append({"prompt": f"State: x={x}; y={y}; x=x*2+y; Final x = ", "answer": str(z)})
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate anti-shortcut bilingual data for Adhara-EM")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--train-count", type=int, default=2000)
    parser.add_argument("--eval-count", type=int, default=200)
    parser.add_argument("--skill-count", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    rng = random.Random(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_ep = _build_episodes(rng, args.train_count, _TRAIN_PETS, _TRAIN_CODENAMES, _TRAIN_CITIES, _TRAIN_PROJECTS)
    eval_ep = _build_episodes(rng, args.eval_count, _EVAL_PETS, _EVAL_CODENAMES, _EVAL_CITIES, _EVAL_PROJECTS)
    skills = _build_skills(rng, args.skill_count)

    _write_jsonl(args.out_dir / "train_episodes.jsonl", train_ep)
    _write_jsonl(args.out_dir / "eval_episodes.jsonl", eval_ep)
    _write_jsonl(args.out_dir / "skills.jsonl", skills)
    _write_jsonl(args.out_dir / "anchors.jsonl", _ANCHORS)
    print(
        json.dumps(
            {
                "out_dir": str(args.out_dir),
                "train_episodes": len(train_ep),
                "eval_episodes": len(eval_ep),
                "skills": len(skills),
                "anchors": len(_ANCHORS),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
