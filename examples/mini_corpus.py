"""Generate a tiny CPU workflow example with a target-only character and no font files."""

import argparse
import json
import random
from dataclasses import asdict, replace
from pathlib import Path
from typing import Literal, NotRequired, TypedDict

from PIL import Image, ImageDraw

from kesar.artifacts.serialization import write_json
from kesar.inference.config import decode_record, read_profile
from kesar.models.initialization import Initialization
from kesar.runtime.distributed import Precision
from kesar.training.config import PageLimits, read_reference_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
SIDE = 96


class Line(TypedDict):
    points: list[int]
    text: str


class Character(TypedDict):
    box: list[int]
    token: str


class Page(TypedDict):
    image: str
    split: str
    lines: list[Line]
    characters: NotRequired[list[Character]]


def draw_page(
    path: Path, rng: random.Random, domain: Literal["source", "target"], split: str
) -> Page:
    image = Image.new("RGB", (SIDE, SIDE), "white" if domain == "source" else "#fffaf1")
    draw = ImageDraw.Draw(image)
    lines: list[Line] = []
    characters: list[Character] = []
    for column in (79, 48, 17):
        x = column + rng.randint(-2, 2)
        top = rng.randint(7, 10)
        text = ""
        for row in range(3):
            y = top + row * 28
            # A target-only 田 always has a potential source anchor on either side.
            token = "田" if domain == "target" and column == 48 and row == 1 else rng.choice("口十")
            text += token
            shade = rng.randint(0, 50)
            color = (shade, shade, shade)
            width = rng.choice((3, 4))
            if token in "口田":
                draw.rectangle((x - 10, y, x + 10, y + 20), outline=color, width=width)
            if token in "十田":
                draw.line((x, y, x, y + 20), fill=color, width=width)
                draw.line((x - 10, y + 9, x + 10, y + 9), fill=color, width=width)
            if domain == "source":
                characters.append({"box": [x - 10, y, x + 11, y + 21], "token": token})
        left, right, bottom = x - 12, x + 12, top + 78
        lines.append(
            {"points": [left, top - 2, right, top - 2, right, bottom, left, bottom], "text": text}
        )
    image.save(path)
    page: Page = {"image": path.name, "split": split, "lines": lines}
    if domain == "source":
        page["characters"] = characters
    return page


def generate(output: Path) -> None:
    template = read_reference_config(CONFIGS / "default.json")
    profile = read_profile(CONFIGS / "inference/default.json", template.task)
    config = replace(
        template,
        initialization=Initialization.RANDOM,
        patch_size=SIDE,
        workers=0,
        pseudo_workers=2,
        precision=Precision.FP32,
        segmentation=replace(template.segmentation, epochs=7, global_batch=4, source_batch=4),
        structure=replace(template.structure, global_batch=4, source_batch=2, learning_rate=0.0003),
        recognition=replace(template.recognition, epochs=4, global_batch=24, learning_rate=0.0006),
        abductive_recognition=replace(
            template.abductive_recognition, epochs=2, global_batch=24, learning_rate=0.0002
        ),
        joint_rounds=2,
        joint_segmentation=replace(
            template.joint_segmentation, epochs=2, global_batch=4, source_batch=2
        ),
        refreshed_recognition=replace(
            template.refreshed_recognition, epochs=2, global_batch=24, learning_rate=0.0001
        ),
    )
    smoke = replace(
        config,
        page_limits=PageLimits(32, 4, 2),
        segmentation=replace(config.segmentation, epochs=6),
        structure=replace(config.structure, epochs=2),
        joint_segmentation=replace(config.joint_segmentation, epochs=1),
        refreshed_recognition=replace(config.refreshed_recognition, epochs=1),
    )
    decode = replace(
        profile.decode, short_side=SIDE, segmentation_teacher_short_side=SIDE, recognition_batch=16
    )
    output.mkdir(parents=True)
    write_json(output / "formal.json", asdict(config))
    write_json(output / "smoke.json", asdict(smoke))
    write_json(
        output / "profile.json",
        {
            "schema": "segmentation-inference-v1",
            "task": profile.task,
            "decode": decode_record(decode),
        },
    )
    rng = random.Random(config.seed)
    domains: tuple[tuple[Literal["source", "target"], int], ...] = (("source", 48), ("target", 6))
    for domain, training in domains:
        with (output / f"{domain}.jsonl").open("x", encoding="utf-8") as stream:
            for index in range(training + 3):
                split = "train" if index < training else "val"
                page = draw_page(output / f"{domain}-{index:03d}.png", rng, domain, split)
                stream.write(json.dumps(page, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory for the example")
    generate(parser.parse_args().output)
