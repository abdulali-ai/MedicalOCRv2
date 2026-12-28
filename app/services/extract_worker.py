"""Dispatch NuExtract calls with bounded concurrency and merge a PDF when every page is terminal."""
from __future__ import annotations

import asyncio
from collections import Counter, defaultdict, deque
import logging
import os
import socket

from pathlib import Path

import httpx
import redis
import redis.asyncio as aioredis

from app.config import settings
from app.core.extract.budget import CLASSIFY_IMAGE_DPI, ID_CARD_IMAGE_DPI, VLLM_IMAGE_DPI
from app.core.extract.client import ExtractError, extract_image, extract_text
from app.core.extract.examples import classifier_examples, id_card_examples, invoice_examples
from app.core.extract.parse import invoice_is_empty
from app.core.extract.templates import TemplateError, exact_label, load_registry
from app.core.merge.pages import FILE_INVOICE_TEMPLATES, normalize_massara_invoice
from app.core.jobs.state import JobStore
from app.core.notifications import publish_update


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MAX_TOKENS = {
    "classify": settings.MAX_TOKENS_CLASSIFY,
    "id_card": settings.MAX_TOKENS_ID_CARD,
    "invoice": settings.MAX_TOKENS_INVOICE,
}


async def _reclaim(client, stream: str, group: str, consumer: str, count: int):
    try:
        return await client.xautoclaim(
            stream,
            group,
            consumer,
            min_idle_time=settings.EXTRACT_CLAIM_IDLE_MS,
            start_id="0-0",
            count=max(1, count),
        )
    except redis.exceptions.ResponseError:
        return None


_STAGE_PRIORITY = {
    "classify": 0,
    "id_card": 1,
}


def _template_key(fields: dict | None) -> str:
    raw = (fields or {}).get("template_name") or ""
    return str(raw).strip().lower() or "_default"


def _stage_rank(fields: dict | None) -> int:
    stage = str((fields or {}).get("stage") or "")
    return _STAGE_PRIORITY.get(stage, 2)


class TemplateBatchQueue:
    """Group queued extract messages by template so vLLM keeps prefix/MM cache hot.

    Only one template is dispatched at a time until all queued and in-flight
    messages for that template drain (including follow-up classify -> invoice
    messages that arrive while it is active), then switches FIFO to the next
    waiting template so no template starves.
    """

    def __init__(self) -> None:
        self._by_template: dict[str, dict[int, deque[tuple[str, dict]]]] = defaultdict(
            lambda: defaultdict(deque)
        )
        self._template_order: deque[str] = deque()
        self._queued_ids: set[str] = set()
        self.active_template: str | None = None

    def __len__(self) -> int:
        return len(self._queued_ids)

    def has_message(self, message_id: str) -> bool:
        return message_id in self._queued_ids

    def enqueue(self, message_id: str, fields: dict, inflight_ids: set[str]) -> bool:
        if message_id in self._queued_ids or message_id in inflight_ids:
            return False
        tpl = _template_key(fields)
        if not self._template_has_pending(tpl) and tpl not in self._template_order:
            self._template_order.append(tpl)
        self._by_template[tpl][_stage_rank(fields)].append((message_id, fields))
        self._queued_ids.add(message_id)
        return True

    def _template_has_pending(self, tpl: str) -> bool:
        stages = self._by_template.get(tpl)
        return bool(stages and any(stages.values()))

    def _pop_from(self, tpl: str) -> tuple[str, dict]:
        stages = self._by_template[tpl]
        for rank in sorted(stages):
            bucket = stages[rank]
            if bucket:
                message_id, fields = bucket.popleft()
                self._queued_ids.discard(message_id)
                if not bucket:
                    del stages[rank]
                if not stages:
                    del self._by_template[tpl]
                return message_id, fields
        raise RuntimeError(f"Template queue {tpl} unexpectedly empty")

    def pop_next(self, inflight_by_template: Counter[str] | None = None) -> tuple[str, dict] | None:
        if self.active_template is not None:
            if self._template_has_pending(self.active_template):
                return self._pop_from(self.active_template)
            # Active template has no more queued items; hand over immediately
            # instead of stalling free concurrency slots on its tail decode.
            self.active_template = None

        while self._template_order:
            candidate = self._template_order.popleft()
            if self._template_has_pending(candidate):
                self.active_template = candidate
                return self._pop_from(candidate)
        return None


async def run() -> None:
    registry = load_registry()
    store = JobStore()
    store.ensure_group(settings.STREAM_EXTRACT, settings.GROUP_EXTRACT)
    max_concurrency = max(1, int(settings.MAX_CONCURRENT_EXTRACTS))
    max_buffered = max_concurrency * 8
    semaphore = asyncio.Semaphore(max_concurrency)
    logger.info(
        "Extract dispatcher model=%s max_model_len=%s max_concurrency=%s template_affinity=on",
        settings.VLLM_MODEL_NAME,
        settings.VLLM_MAX_MODEL_LEN,
        max_concurrency,
    )
    async_redis = aioredis.from_url(settings.REDIS_URL, decode_responses=True)
    consumer = f"{socket.gethostname()}-{os.getpid()}"
    inflight: set[asyncio.Task] = set()
    inflight_ids: set[str] = set()
    inflight_by_template: Counter[str] = Counter()
    queue = TemplateBatchQueue()
    timeout = httpx.Timeout(settings.VLLM_TIMEOUT_SECONDS)
    limits = httpx.Limits(
        max_connections=max_concurrency * 2,
        max_keepalive_connections=max_concurrency,
    )
    async with httpx.AsyncClient(timeout=timeout, limits=limits) as http:
        while True:
            # 1. Reclaim any stalled messages if buffer has room.
            buffer_space = max_buffered - len(queue)
            if buffer_space > 0:
                claimed = await _reclaim(
                    async_redis,
                    settings.STREAM_EXTRACT,
                    settings.GROUP_EXTRACT,
                    consumer,
                    count=min(buffer_space, max_concurrency * 2),
                )
                if claimed:
                    _next, messages, *_rest = claimed
                    for message_id, fields in messages or []:
                        queue.enqueue(message_id, fields, inflight_ids)

            # 2. Read new messages into the template-affinity buffer.
            buffer_space = max_buffered - len(queue)
            if buffer_space > 0:
                # Block briefly when active work or buffered items exist so we
                # pick up newly routed classify -> invoice pages without delay.
                block_ms = 2000 if (not inflight and len(queue) == 0) else 50
                try:
                    response = await async_redis.xreadgroup(
                        groupname=settings.GROUP_EXTRACT,
                        consumername=consumer,
                        streams={settings.STREAM_EXTRACT: ">"},
                        count=min(buffer_space, max_concurrency * 4),
                        block=block_ms,
                    )
                except redis.TimeoutError:
                    response = None
                if response:
                    for _stream, messages in response:
                        for message_id, fields in messages:
                            queue.enqueue(message_id, fields, inflight_ids)

            # 3. Dispatch as many same-template messages as concurrency allows.
            dispatched = 0
            while len(inflight) < max_concurrency:
                nxt = queue.pop_next(inflight_by_template)
                if nxt is None:
                    break
                message_id, fields = nxt
                if _spawn(
                    inflight,
                    inflight_ids,
                    semaphore,
                    store,
                    registry,
                    http,
                    async_redis,
                    message_id,
                    fields,
                    inflight_by_template=inflight_by_template,
                ):
                    dispatched += 1

            # 4. Wait briefly for in-flight completions when saturated or draining.
            if inflight and (len(inflight) >= max_concurrency or dispatched == 0):
                done, _pending = await asyncio.wait(
                    inflight,
                    timeout=0.05,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                inflight.difference_update(done)


def _spawn(
    inflight,
    inflight_ids,
    semaphore,
    store,
    registry,
    http,
    async_redis,
    message_id,
    fields,
    inflight_by_template: Counter[str] | None = None,
) -> bool:
    if message_id in inflight_ids:
        logger.debug("Skipping reclaim of already in-flight extract message %s", message_id)
        return False
    inflight_ids.add(message_id)
    tpl = _template_key(fields)
    if inflight_by_template is not None:
        inflight_by_template[tpl] += 1
    task = asyncio.create_task(
        _process_and_ack(semaphore, store, registry, http, async_redis, message_id, fields)
    )
    inflight.add(task)

    def _done(finished_task: asyncio.Task) -> None:
        inflight.discard(finished_task)
        inflight_ids.discard(message_id)
        if inflight_by_template is not None:
            inflight_by_template[tpl] -= 1
            if inflight_by_template[tpl] <= 0:
                del inflight_by_template[tpl]

    task.add_done_callback(_done)
    return True


async def _process_and_ack(semaphore, store, registry, http, async_redis, message_id, fields) -> None:
    async with semaphore:
        try:
            await process_message(store, registry, http, fields)
            await async_redis.xack(settings.STREAM_EXTRACT, settings.GROUP_EXTRACT, message_id)
        except Exception as exc:
            logger.exception("Extract message %s failed before ack", message_id)
            deliveries = await _deliveries(async_redis, message_id)
            if deliveries >= settings.MAX_DELIVERIES:
                task_id = (fields or {}).get("task_id")
                if task_id:
                    await asyncio.to_thread(store.fail_job, task_id, f"extract failed: {exc}")
                await async_redis.xack(settings.STREAM_EXTRACT, settings.GROUP_EXTRACT, message_id)


async def _deliveries(client, message_id: str) -> int:
    try:
        found = await client.xpending_range(
            settings.STREAM_EXTRACT,
            settings.GROUP_EXTRACT,
            min=message_id,
            max=message_id,
            count=1,
        )
    except redis.exceptions.ResponseError:
        return 1
    if not found:
        return 1
    return int(found[0].get("times_delivered") or 1)


async def process_message(store: JobStore, registry, http: httpx.AsyncClient, fields: dict) -> None:
    task_id = fields["task_id"]
    page = int(fields["page"])
    stage = fields["stage"]
    job = await asyncio.to_thread(store.read_job, task_id)
    if not job or job.get("status") in {"error", "completed"}:
        return

    template_name = fields.get("template_name") or job.get("template")
    try:
        schema = registry.get(template_name)
    except TemplateError as exc:
        await asyncio.to_thread(
            store.complete_page,
            task_id,
            page,
            {"kind": "error", "page": page, "message": str(exc)},
        )
        return
    template = _template_for(stage, schema)
    last_error = None
    parsed = None
    max_attempts = max(1, int(settings.EXTRACT_ATTEMPTS))
    base_backoff = max(0.0, float(settings.EXTRACT_RETRY_BACKOFF_SECONDS))
    for attempt in range(max_attempts):
        try:
            parsed = await _call_extract(http, fields, job, stage, template)
            last_error = None
            break
        except (ExtractError, httpx.HTTPError, OSError) as exc:
            last_error = exc
            logger.warning(
                "page %s stage %s attempt %s/%s failed: %s",
                page,
                stage,
                attempt + 1,
                max_attempts,
                exc,
            )
            if attempt + 1 < max_attempts and base_backoff > 0:
                await asyncio.sleep(base_backoff * (2 ** attempt))
    if last_error is not None:
        await asyncio.to_thread(_finish_error, store, task_id, page, fields, str(last_error))
        return

    if stage == "classify":
        await asyncio.to_thread(
            _route_classification,
            store,
            task_id,
            page,
            fields,
            job,
            schema,
            parsed or {},
        )
        return
    if _is_invoice_stage(stage):
        data = parsed or {}
        template_name = fields.get("template_name") or job.get("template") or "janzour"
        if invoice_is_empty(data):
            logger.warning("page %s stage %s returned an empty invoice; retrying", page, stage)
            if base_backoff > 0:
                await asyncio.sleep(base_backoff)
            try:
                data = await _call_extract(http, fields, job, stage, template) or {}
            except (ExtractError, httpx.HTTPError, OSError) as exc:
                await asyncio.to_thread(_finish_error, store, task_id, page, fields, f"empty invoice: {exc}")
                return
            if invoice_is_empty(data):
                finished = await asyncio.to_thread(
                    store.complete_page,
                    task_id,
                    page,
                    {"kind": "error", "page": page, "message": "empty invoice", "document_type": stage},
                )
                if finished:
                    _page_done(task_id, job, page, "error")
                return
        if template_name in FILE_INVOICE_TEMPLATES:
            data = normalize_massara_invoice(data)
        finished = await asyncio.to_thread(
            store.complete_page,
            task_id,
            page,
            {"kind": "invoice", "page": page, "data": data, "document_type": stage},
        )
        if finished:
            _page_done(task_id, job, page, stage)
        return

    finished = await asyncio.to_thread(
        store.store_crop_and_maybe_finish,
        task_id,
        page,
        int(fields.get("crop_index") or 0),
        {"source": fields.get("source") or "detector", "data": parsed or {}},
        int(fields.get("crop_count") or 1),
        [],
    )
    if finished:
        _page_done(task_id, job, page, "id_card")


def _is_invoice_stage(stage: str) -> bool:
    return stage == "invoice" or stage.endswith("_invoice")


async def _call_extract(http, fields: dict, job: dict, stage: str, template: dict):
    template_name = fields.get("template_name") or job.get("template") or "janzour"
    page = int(fields.get("page") or 0)
    instructions = None
    if stage == "classify":
        raw = template.get("instructions")
        instructions = raw.strip() if isinstance(raw, str) and raw.strip() else None
        template = {"document_type": list(template["document_type"])}
    elif _is_invoice_stage(stage):
        template = dict(template)
        raw = template.pop("instructions", None)
        instructions = raw.strip() if isinstance(raw, str) and raw.strip() else None

    if fields.get("input_mode") == "text":
        text_path = fields.get("text_path") or ""
        if not text_path:
            raise ExtractError(f"page {page} missing text_path for text extraction")
        text = await asyncio.to_thread(Path(text_path).read_text, "utf-8")
        return await extract_text(
            http,
            text,
            template,
            _max_tokens_for(stage),
            instructions=instructions,
            page_id=page,
        )

    if stage == "classify":
        examples = classifier_examples(template_name) or None
    elif _is_invoice_stage(stage):
        examples = invoice_examples(template_name, stage) or None
    elif stage == "id_card":
        examples = id_card_examples(template_name) or None
    else:
        examples = None

    return await extract_image(
        http,
        fields["image_path"],
        template,
        _max_tokens_for(stage),
        examples=examples,
        instructions=instructions,
        page_id=page,
        guard_query=_is_invoice_stage(stage),
        max_dpi=_max_dpi_for(stage),
    )


def _max_dpi_for(stage: str) -> float:
    if stage == "classify":
        return CLASSIFY_IMAGE_DPI
    if stage == "id_card":
        return ID_CARD_IMAGE_DPI
    return VLLM_IMAGE_DPI


def _max_tokens_for(stage: str) -> int:
    if stage in MAX_TOKENS:
        return MAX_TOKENS[stage]
    if _is_invoice_stage(stage):
        return settings.MAX_TOKENS_INVOICE
    return settings.MAX_TOKENS_ID_CARD


def _template_for(stage: str, schema: dict) -> dict:
    if stage == "classify":
        return schema["classify"]
    if stage in schema and isinstance(schema[stage], dict) and stage != "classify":
        return schema[stage]
    if _is_invoice_stage(stage):
        return schema["invoice"]
    return schema["id_card"]


def _route_classification(
    store: JobStore,
    task_id: str,
    page: int,
    fields: dict,
    job: dict,
    schema: dict,
    parsed: dict,
) -> None:
    labels = schema["classify"]["document_type"]
    label = exact_label(parsed.get("document_type"), labels)
    # Plain "invoice" plus variants like doctor_invoice / inpatient_invoice.
    # Prefer a label-specific schema when the template defines one.
    if label == "invoice" or label.endswith("_invoice"):
        stage = label if label in schema else "invoice"
        store.enqueue(settings.STREAM_EXTRACT, {
            "task_id": task_id,
            "page": page,
            "stage": stage,
            "image_path": fields["full_page_path"],
            "full_page_path": fields["full_page_path"],
            "template_name": fields.get("template_name") or job.get("template"),
            "source": "",
            "crop_index": 0,
            "crop_count": 1,
        })
        return
    if label == "id_card":
        store.enqueue(settings.STREAM_EXTRACT, {
            "task_id": task_id,
            "page": page,
            "stage": "id_card",
            "image_path": fields["full_page_path"],
            "full_page_path": fields["full_page_path"],
            "template_name": fields.get("template_name") or job.get("template"),
            "source": "classifier",
            "crop_index": 0,
            "crop_count": 1,
        })
        return
    finished = store.complete_page(task_id, page, {
        "kind": "other",
        "page": page,
        "document_type": label,
    })
    if finished:
        _page_done(task_id, job, page, label)


def _finish_error(store: JobStore, task_id: str, page: int, fields: dict, message: str) -> None:
    stage = fields["stage"]
    if stage == "id_card" and int(fields.get("crop_count") or 1) > 1:
        store.store_crop_and_maybe_finish(
            task_id,
            page,
            int(fields.get("crop_index") or 0),
            {"source": fields.get("source") or "detector", "error": message},
            int(fields.get("crop_count") or 1),
            [],
        )
        return
    store.complete_page(task_id, page, {"kind": "error", "page": page, "message": message})


def _page_done(task_id: str, job: dict, page: int, label: str) -> None:
    publish_update(task_id, {
        "task_id": task_id,
        "filename": job.get("filename"),
        "batch_id": job.get("batch_id") or None,
        "template": job.get("template"),
        "event": "step_completed",
        "data": {"step": "extraction", "page": page, "label": label},
    })


def main() -> None:
    asyncio.run(run())


if __name__ == "__main__":
    main()
