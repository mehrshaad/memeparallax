from __future__ import annotations

import copy

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, model_validator

from config import (
    API_CACHE_DIR, API_MAP, CONCURRENCY, CONDITIONS_MAP, COST_PER_CALL, DATA_MAP, GENERATION_MAP, MODELS_MAP, PATHS_MAP, REPEATS_MAP,
    RUN_PRESETS, SEEDS_MAP,
)


class ModelSpec(BaseModel):
    id: str
    provider: dict | None = None

    @property
    def slug(self) -> str:
        return self.id.replace("/", "_").replace(":", "_")


class PathsConfig(BaseModel):
    index_csv: str
    image_cache_dir: str
    api_cache_dir: str
    meme_ids: str | None = None


class ApiConfig(BaseModel):
    base_url: str
    api_key_env: str
    title: str
    timeout_s: int
    max_retries: int
    backoff_base_s: float
    concurrency: int


class GenerationConfig(BaseModel):
    temperature: float
    seed: int | None
    max_tokens: int
    structured_output: bool
    extra_body: dict


class ImageConfig(BaseModel):
    max_long_edge: int
    format: str
    quality: int


class Config(BaseModel):
    run_name: str
    paths: PathsConfig
    include_conflict: bool
    api: ApiConfig
    generation: GenerationConfig
    image: ImageConfig
    models: list[ModelSpec]
    modalities: list[str]
    conditions: list[str]
    repeats: dict[str, str]
    cost_per_call: dict[str, float]
    system_prompt: str = "classifier_system"

    @model_validator(mode="after")
    def _validate(self) -> "Config":
        bad = set(self.conditions) - set(CONDITIONS_MAP)
        if bad:
            raise ValueError(f"unknown conditions: {sorted(bad)}")
        return self


def _apply_override(data: dict, dotted_key: str, raw_value: str) -> None:
    keys = dotted_key.split(".")
    node = data
    for key in keys[:-1]:
        node = node.setdefault(key, {})
    node[keys[-1]] = yaml.safe_load(raw_value)


def _preset_data(run: str) -> dict:
    if run not in RUN_PRESETS:
        raise ValueError(f"unknown run preset {run!r}; choose from {sorted(RUN_PRESETS)}")
    preset = RUN_PRESETS[run]
    data = {
        "run_name": run,
        "paths": {
            "index_csv": PATHS_MAP["index_csv"],
            "image_cache_dir": PATHS_MAP["image_cache_dir"],
            "api_cache_dir": API_CACHE_DIR.format(run_name=run),
            "meme_ids": preset.get("meme_ids"),
        },
        "include_conflict": preset.get("include_conflict", DATA_MAP["include_conflict"]),
        "api": {**API_MAP, "concurrency": CONCURRENCY},
        "generation": {**GENERATION_MAP, "seed": SEEDS_MAP["generation"], **preset.get("generation", {})},
        "image": DATA_MAP["image"],
        "models": [MODELS_MAP[key] for key in preset["models"]],
        "modalities": preset["modalities"],
        "conditions": preset["conditions"],
        "repeats": REPEATS_MAP,
        "cost_per_call": COST_PER_CALL,
    }
    return copy.deepcopy(data)


def load_config(run: str, overrides: list[str] | None = None) -> Config:
    load_dotenv()
    data = _preset_data(run)
    for override in overrides or []:
        key, _, value = override.partition("=")
        _apply_override(data, key, value)
    return Config(**data)
