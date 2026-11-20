from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from prism.cache import JsonlStore, request_key
from prism.client import CallResult, OpenRouterClient
from prism.dataset import Meme, image_data_url
from prism.prompts import build_messages
from prism.schema import LABEL_SCHEMA, parse_prediction
from prism.settings import Config, ModelSpec

logger = logging.getLogger(__name__)

RETRY_STATUSES = frozenset({"error"})


@dataclass
class Job:
    meme: Meme
    model: ModelSpec
    modality: str
    condition: str


@dataclass
class RunSummary:
    planned: int
    skipped: int
    counts: dict[str, int] = field(default_factory=dict)
    total_cost_usd: float = 0.0


def plan_jobs(memes: list[Meme], cfg: Config, conditions: list[str] | None = None) -> list[Job]:
    allowed = cfg.conditions if conditions is None else [c for c in conditions if c in cfg.conditions]
    return [
        Job(meme=meme, model=model, modality=modality, condition=condition)
        for meme in memes for model in cfg.models for modality in cfg.modalities for condition in allowed
    ]


def _gold_fields(meme: Meme) -> dict:
    return {
        "meme_id": meme.meme_id,
        "stratum": meme.offensive_label_raw,
        "gold_offensive": meme.offensive,
        "gold_direction": meme.direction,
        "gold_target": meme.target,
    }


def _prediction_fields(parsed: dict) -> dict:
    return {
        "pred_offensive": parsed.get("offensive"),
        "pred_direction": parsed.get("direction"),
        "pred_target": parsed.get("target"),
        "pred_sentiment": parsed.get("sentiment"),
        "confidence": parsed.get("confidence"),
        "rationale": parsed.get("rationale"),
    }


def _call_fields(result: CallResult) -> dict:
    return {
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "cost_usd": result.cost_usd,
        "latency_s": result.latency_s,
        "provider": result.provider,
        "gen_id": result.gen_id,
        "error": result.error,
        "raw_content": result.content,
    }


class Runner:
    def __init__(self, cfg: Config, client: OpenRouterClient | None, store_factory: Callable[[str], JsonlStore]) -> None:
        self.cfg = cfg
        self.client = client
        self.store_factory = store_factory

    def _build_messages(self, job: Job) -> list[dict]:
        image_url = image_data_url(job.meme, self.cfg.image, self.cfg.paths.image_cache_dir)
        return build_messages(job.condition, image_url, self.cfg.system_prompt)

    def _request_params(self, job: Job) -> dict:
        params = {
            "temperature": self.cfg.generation.temperature,
            "seed": self.cfg.generation.seed,
            "max_tokens": self.cfg.generation.max_tokens,
            "structured": self.cfg.generation.structured_output,
        }
        if job.condition in self.cfg.repeats:
            params["repeat"] = self.cfg.repeats[job.condition]
        return params

    def _call_one(self, job: Job, key: str, messages: list[dict]) -> dict:
        result = self.client.chat(
            model=job.model.id,
            messages=messages,
            structured=self.cfg.generation.structured_output,
            provider=job.model.provider,
            temperature=self.cfg.generation.temperature,
            seed=self.cfg.generation.seed,
            max_tokens=self.cfg.generation.max_tokens,
            schema=LABEL_SCHEMA,
            extra_body=self.cfg.generation.extra_body,
        )
        prediction = parse_prediction(result.content)
        status = "parse_error" if result.status == "ok" and prediction is None else result.status
        parsed = prediction.model_dump() if prediction is not None else {}
        return {
            "key": key,
            "run_name": self.cfg.run_name,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            **_gold_fields(job.meme),
            "model": job.model.id,
            "modality": job.modality,
            "condition": job.condition,
            "status": status,
            **_prediction_fields(parsed),
            **_call_fields(result),
        }

    def run(self, jobs: list[Job], dry_run: bool = False) -> RunSummary:
        counts: dict[str, int] = {}
        total_cost = 0.0
        skipped = 0

        by_model: dict[str, list[Job]] = {}
        for job in jobs:
            by_model.setdefault(job.model.slug, []).append(job)

        cache_dir = Path(self.cfg.paths.api_cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)

        for slug, model_jobs in by_model.items():
            store = self.store_factory(str(cache_dir / f"{slug}.jsonl"))
            existing_keys = store.keys(skip_statuses=RETRY_STATUSES)

            todo: list[tuple[Job, str, list[dict]]] = []
            for job in model_jobs:
                messages = self._build_messages(job)
                key = request_key(job.model.id, job.model.provider, messages, self._request_params(job))
                if key in existing_keys:
                    skipped += 1
                    continue
                todo.append((job, key, messages))

            if dry_run:
                counts[f"to_call:{slug}"] = len(todo)
                total_cost += len(todo) * self.cfg.cost_per_call.get(model_jobs[0].model.id, 0.0)
                continue
            if not todo:
                continue

            done = 0
            with ThreadPoolExecutor(max_workers=self.cfg.api.concurrency) as pool:
                futures = [pool.submit(self._call_one, job, key, messages) for job, key, messages in todo]
                for future in as_completed(futures):
                    row = future.result()
                    store.append(row)
                    counts[row["status"]] = counts.get(row["status"], 0) + 1
                    if row["cost_usd"]:
                        total_cost += row["cost_usd"]
                    done += 1
                    if done % 25 == 0:
                        logger.info("model=%s progress=%d/%d", slug, done, len(todo))

        return RunSummary(planned=len(jobs), skipped=skipped, counts=counts, total_cost_usd=total_cost)
