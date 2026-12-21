"""Generate distributed pseudo-label snapshots from frozen teacher models."""

import json
from collections import Counter, deque
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from kesar import METHOD_VERSION
from kesar.artifacts.provenance import source_digest
from kesar.artifacts.pseudo import pseudo_record, read_pseudo
from kesar.artifacts.serialization import file_hash
from kesar.data.images import read_rgb
from kesar.data.vocabulary import Vocabulary
from kesar.inference.config import INITIAL_DECODE, CharacterDecoder, DecodeConfig, decode_record
from kesar.inference.segmentation import segment_image
from kesar.inference.structure_regions import StructureProcedure
from kesar.models.recognition import Recognizer
from kesar.models.segmentation import Segmenter
from kesar.reasoning.structure import INITIAL_STRUCTURE
from kesar.runtime.distributed import (
    DistributedContext,
    model_digest,
    shard_indices,
    synchronize,
)
from kesar.training.config import OSRScope
from kesar.training.joint_pseudo import (
    JointPage,
    finish_joint_page,
    prepare_rectified,
    rectified_joint_pseudo,
)
from kesar.training.line_assignment import ABMLineAssignment
from kesar.training.pseudo import (
    generate_pseudo,
    generate_structure_pseudo,
    prepare_rectangular,
    rectangular_joint_pseudo,
    validate_teacher_models,
)
from kesar.training.recipes import (
    JointTeacher,
    MatchingTeacher,
    StructureTeacher,
    Teacher,
    teacher_record,
)
from kesar.training.refresh import RefreshInputs
from kesar.types import PageRecord, PseudoPage


def structure_predictions(
    pages: tuple[PageRecord, ...],
    indices: tuple[int, ...],
    teacher: StructureTeacher | JointTeacher,
    segmenter: Segmenter,
    vocabulary: Vocabulary,
    context: DistributedContext,
    workers: int,
    decode: DecodeConfig,
) -> Iterator[PseudoPage]:
    """Overlap single-owner GPU inference with bounded, ordered CPU work.

    All futures are drained before the caller can update its frozen teacher.
    Workers receive CPU maps and original pixels for rectified procedures.
    They never access model parameters or RNG.
    """
    pending: deque[Future[PseudoPage]] = deque()
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="kesar-structure") as pool:
        for index in indices:
            if len(pending) >= 2 * workers:
                yield pending.popleft().result()
            page = pages[index]
            image = read_rgb(page.image_path)
            scores = segment_image(
                image,
                segmenter,
                context.device,
                decode.segmentation_teacher_short_side,
            )
            if isinstance(teacher, JointTeacher):
                refresh = (
                    rectified_joint_pseudo
                    if teacher.procedure == StructureProcedure.RECTIFIED_QUADS
                    else rectangular_joint_pseudo
                )
                job = pool.submit(
                    refresh, page, image, scores, teacher, None, vocabulary, context.device, decode
                )
            else:
                job = pool.submit(
                    generate_structure_pseudo,
                    page,
                    scores,
                    teacher.stage,
                    vocabulary,
                    decode,
                    INITIAL_STRUCTURE,
                    procedure=teacher.procedure,
                    image=image
                    if teacher.procedure != StructureProcedure.RESPONSE_SUPPORTED
                    else None,
                )
            pending.append(job)
        while pending:
            yield pending.popleft().result()


def osr_predictions(
    pages: tuple[PageRecord, ...],
    indices: tuple[int, ...],
    teacher: JointTeacher,
    segmenter: Segmenter,
    recognizer: Recognizer,
    vocabulary: Vocabulary,
    context: DistributedContext,
    workers: int,
    decode: DecodeConfig,
    *,
    max_pending: int,
) -> Iterator[PseudoPage]:
    """Prepare proposals concurrently and score each page in shard order on the main thread."""
    prepare = (
        prepare_rectified
        if teacher.procedure == StructureProcedure.RECTIFIED_QUADS
        else prepare_rectangular
    )
    pending: deque[Future[JointPage]] = deque()
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="kesar-osr") as pool:
        for index in indices:
            if len(pending) >= max_pending:
                yield finish_joint_page(
                    pending.popleft().result(), teacher, recognizer, context.device, decode
                )
            page = pages[index]
            image = read_rgb(page.image_path)
            scores = segment_image(
                image, segmenter, context.device, decode.segmentation_teacher_short_side
            )
            pending.append(pool.submit(prepare, page, image, scores, teacher, vocabulary, decode))
        while pending:
            yield finish_joint_page(
                pending.popleft().result(), teacher, recognizer, context.device, decode
            )


def teacher_decode(teacher: Teacher, decode: DecodeConfig) -> dict[str, float | int | str]:
    """Key a snapshot by the decoder operations this teacher actually performs."""
    fields: set[str]
    if isinstance(teacher, MatchingTeacher):
        fields = {
            "short_side",
            "character_size",
            "recognition_batch",
            "character_decoder",
            "character_threshold",
            "minimum_component_area",
        }
        if decode.character_decoder == CharacterDecoder.SEEDED:
            fields.add("structure_foreground")
        if teacher.line_assignment == ABMLineAssignment.PREDICTED:
            fields.update(("region_low", "region_high", "affinity"))
    else:
        fields = {"segmentation_teacher_short_side"}
        if teacher.stage == "osr":
            fields.update(("character_size", "recognition_batch"))
        if teacher.procedure == StructureProcedure.RESPONSE_SUPPORTED:
            fields.update(
                ("structure_foreground", "structure_background", "minimum_component_area")
            )
    return {name: value for name, value in decode_record(decode).items() if name in fields}


def distributed_pseudo_snapshot(
    pages: tuple[PageRecord, ...],
    teacher: Teacher,
    segmenter: Segmenter,
    recognizer: Recognizer | None,
    vocabulary: Vocabulary,
    context: DistributedContext,
    epoch: int,
    output: Path,
    workers: int,
    decode: DecodeConfig = INITIAL_DECODE,
    *,
    refresh: RefreshInputs | None = None,
) -> tuple[PseudoPage, ...]:
    if workers < 1:
        raise ValueError("Pseudo-label CPU worker count must be positive")
    stage = teacher.stage
    validate_teacher_models(teacher, recognizer)
    segmenter.eval()
    if recognizer is not None:
        recognizer.eval()
    identity = {
        "schema": 3,
        **teacher_record(teacher),
        "epoch": epoch,
        "method": METHOD_VERSION,
        "source_sha256": source_digest(),
        "vocabulary": vocabulary.digest,
        "teacher_segmenter": model_digest(segmenter, context),
        "teacher_recognizer": model_digest(recognizer, context) if recognizer is not None else None,
        "pages_sha256": sha256(
            json.dumps([asdict(page) for page in pages], sort_keys=True).encode()
        ).hexdigest(),
        "decode": teacher_decode(teacher, decode),
    }
    if (
        not isinstance(teacher, MatchingTeacher)
        and teacher.stage != "raw"
        and teacher.procedure == StructureProcedure.RESPONSE_SUPPORTED
    ):
        identity["structure"] = asdict(INITIAL_STRUCTURE)
    if refresh is not None and (
        refresh.pages != pages
        or refresh.teacher != teacher
        or refresh.decode != decode
        or refresh.segmenter_digest != identity["teacher_segmenter"]
    ):
        raise ValueError("T6 candidate inputs do not match the frozen teacher or training pages")
    if output.exists():
        metadata = json.loads((output / "artifact.json").read_text())
        if metadata["identity"] != identity or metadata["records_sha256"] != file_hash(
            output / "records.jsonl"
        ):
            raise ValueError(f"Epoch pseudo-label identity/content mismatch: {output}")
        restored = read_pseudo(output / "records.jsonl")
        if refresh is not None:
            refresh.check_restored(restored)
        return restored
    temporary = output.with_name(output.name + ".generating")
    if context.primary:
        temporary.mkdir(parents=True, exist_ok=True)
        identity_path = temporary / "identity.json"
        if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
            raise ValueError(
                f"Interrupted pseudo snapshot belongs to a different teacher: {temporary}"
            )
        identity_path.write_text(json.dumps(identity, indent=2) + "\n")
    synchronize(context)
    started = perf_counter()
    indices = shard_indices(len(pages), context)
    shard = temporary / f"rank-{context.rank:04d}.jsonl"
    pending = shard.with_suffix(".writing")
    generated: Iterator[PseudoPage]
    cpu_workers = 0
    if refresh is not None:
        assert recognizer is not None
        generated = (
            refresh.predict(pages[index], recognizer, vocabulary, context.device)
            for index in indices
        )
    elif isinstance(teacher, JointTeacher) and teacher.stage == "osr":
        assert recognizer is not None
        # Only full-line OSR prefetches all possible recombinations on every line.
        max_pending = 2 if teacher.osr_scope == OSRScope.ALL_LINES else 2 * workers
        cpu_workers = min(workers, max_pending)
        generated = osr_predictions(
            pages,
            indices,
            teacher,
            segmenter,
            recognizer,
            vocabulary,
            context,
            cpu_workers,
            decode,
            max_pending=max_pending,
        )
    elif isinstance(teacher, (StructureTeacher, JointTeacher)):
        cpu_workers = workers
        generated = structure_predictions(
            pages, indices, teacher, segmenter, vocabulary, context, workers, decode
        )
    else:
        generated = (
            generate_pseudo(
                pages[index],
                read_rgb(pages[index].image_path),
                teacher,
                segmenter,
                recognizer,
                vocabulary,
                context.device,
                decode,
            )
            for index in indices
        )
    with pending.open("w") as stream:
        for offset, record in enumerate(generated):
            stream.write(json.dumps(pseudo_record(record), ensure_ascii=False) + "\n")
            if context.primary and (offset % 20 == 0 or offset + 1 == len(indices)):
                print(
                    json.dumps(
                        {
                            "event": "pseudo",
                            "stage": stage,
                            "epoch": epoch,
                            "rank0_completed": offset + 1,
                            "rank0_total": len(indices),
                            "world_size": context.world_size,
                        }
                    ),
                    flush=True,
                )
    pending.replace(shard)
    synchronize(context)
    if context.primary:
        records = tuple(
            page
            for rank in range(context.world_size)
            for page in read_pseudo(temporary / f"rank-{rank:04d}.jsonl")
        )
        by_id = {page.page_id: page for page in records}
        if (
            len(records) != len(pages)
            or len(by_id) != len(pages)
            or set(by_id) != {page.page_id for page in pages}
        ):
            raise ValueError(
                f"Pseudo sharding did not cover all training pages exactly once: {output}"
            )
        ordered = tuple(by_id[page.page_id] for page in pages)
        statuses = dict(Counter(line.status for page in ordered for line in page.lines))
        characters = sum(len(page.characters) for page in ordered)
        with (temporary / "records.jsonl").open("w") as stream:
            for pseudo_page in ordered:
                stream.write(json.dumps(pseudo_record(pseudo_page), ensure_ascii=False) + "\n")
        metadata = {
            "identity": identity,
            "statuses": statuses,
            "characters": characters,
            "elapsed_seconds": perf_counter() - started,
            "cpu_workers_per_rank": cpu_workers,
            "records_sha256": file_hash(temporary / "records.jsonl"),
        }
        (temporary / "artifact.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n"
        )
        if not statuses.get("accepted", 0) or (stage in ("direct", "abm") and not characters):
            raise RuntimeError(
                f"No usable {stage} supervision at epoch {epoch}; inspect {temporary / 'records.jsonl'}"
            )
        temporary.rename(output)
    synchronize(context)
    return read_pseudo(output / "records.jsonl")
