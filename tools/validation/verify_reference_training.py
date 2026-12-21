"""Exercise segmentation and recognition training on a small source split."""

import argparse
import json
import random
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import torch

from kesar.artifacts.checkpoints import checkpoint_identity
from kesar.artifacts.provenance import source_digest
from kesar.artifacts.serialization import file_hash
from kesar.data.augmentation import CharacterAugmentation, SegmentationAugmentation
from kesar.data.characters import character_set
from kesar.data.datasets import (
    CharacterCache,
    CharacterDataset,
    SegmentationDataset,
    source_records,
)
from kesar.data.manifests import read_pages
from kesar.data.vocabulary import read_vocabulary
from kesar.models.initialization import Initialization
from kesar.models.recognition import Recognizer
from kesar.models.segmentation import Segmenter
from kesar.runtime.distributed import Precision, distributed_session, mean_across_ranks, synchronize
from kesar.training.config import Schedule, StageConfig
from kesar.training.engine import EpochInput, train_distributed_stage
from kesar.training.sampling import supervised_batches


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    with distributed_session(torch.device("cuda")) as context:
        random.seed(73)
        torch.manual_seed(73)
        if context.primary:
            args.output.mkdir(parents=True, exist_ok=False)
        synchronize(context)
        vocabulary = read_vocabulary(args.task / "vocabulary.json")
        pages = read_pages(args.task / "source_train.jsonl")[:4]
        records = source_records(pages, SegmentationAugmentation.SOURCE_PRETRAINING)
        dataset = SegmentationDataset(records, 128)
        digest = sha256(
            json.dumps([asdict(page) for page in pages], sort_keys=True).encode()
        ).hexdigest()
        identity = checkpoint_identity(
            "reference-training-test-segmenter", vocabulary, digest, source_digest()
        )
        model = Segmenter(Initialization.RANDOM).to(context.device)
        config = StageConfig(2, 4, 4, 1e-3, 5e-4, Schedule.SEGMENTATION)

        def segment_epoch(epoch: int) -> EpochInput:
            return EpochInput(dataset, supervised_batches(len(records), 4, 99 + epoch), digest)

        def selection() -> float:
            # A fixed selection score isolates execution from model quality.
            return mean_across_ranks(1.0, context)

        segmentation = train_distributed_stage(
            model,
            config,
            context,
            Precision.BF16,
            identity,
            args.output / "segmentation",
            1,
            91,
            segment_epoch,
            selection,
            "execution_fixture",
            0.0,
        )
        expected = {
            name: value.detach().cpu().clone() for name, value in model.state_dict().items()
        }
        replay = train_distributed_stage(
            model,
            config,
            context,
            Precision.BF16,
            identity,
            args.output / "segmentation",
            1,
            91,
            segment_epoch,
            selection,
            "execution_fixture",
            0.0,
        )
        assert replay == segmentation
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value.detach().cpu(), expected[name], rtol=0, atol=0)
        del model, expected
        torch.cuda.empty_cache()
        cache = args.output / "characters"
        if context.primary:
            character_set(pages, (), vocabulary, cache, 96)
        synchronize(context)
        pool = CharacterDataset(
            (CharacterCache(cache, 32, CharacterAugmentation.SOURCE, digest + ":first32"),)
        )
        recognition = Recognizer(len(vocabulary.tokens), Initialization.RANDOM).to(context.device)
        recognition_identity = checkpoint_identity(
            "reference-training-test-recognizer", vocabulary, digest, source_digest()
        )
        recognition_config = StageConfig(4, 16, 0, 2e-3, 1e-2, Schedule.RECOGNITION)

        def character_epoch(epoch: int) -> EpochInput:
            return EpochInput(pool, supervised_batches(len(pool), 16, 93 + epoch), pool.digest)

        history = train_distributed_stage(
            recognition,
            recognition_config,
            context,
            Precision.BF16,
            recognition_identity,
            args.output / "recognition",
            1,
            92,
            character_epoch,
            selection,
            "execution_fixture",
            0.67,
        )
        if context.primary:
            report = {
                "passed": True,
                "source_sha256": source_digest(),
                "verification_script_sha256": file_hash(Path(__file__)),
                "world_size": context.world_size,
                "precision": "bf16",
                "completed_stage_resume_exact": True,
                "segmentation_epochs": [asdict(item) for item in segmentation],
                "recognition_epochs": [asdict(item) for item in history],
                "scope": "Real TKH pages/characters, spawned CPU workers, global OHEM, SyncBN, Mixup/CutMix, epoch checkpoint/progress replay. No quality or complete T1-T6 claim.",
            }
            (args.output / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
            print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
