SEEDS_MAP = {
    'generation': 1234,
    'bootstrap': 1234,
}

PATHS_MAP = {
    'polimeme_root': 'data/PoliMeme',
    'index_csv': 'data/index/polimeme.csv',
    'image_cache_dir': '.cache/images',
}

PROMPTS_MAP = {
    'classifier_system': 'prompts/system.md',
    'classifier_closing': 'prompts/closing.md',
    'classifier_audience': 'prompts/audience.md',
    'classifier_audience_first_person': 'prompts/audience_first_person.md',
    'classifier_audience_group': 'prompts/audience_group.md',
}

DATA_MAP = {
    'include_conflict': False,  # also load the memes with conflicting annotator labels, gold label left blank
    'image': {
        'max_long_edge': 1500,
        'format': 'JPEG',
        'quality': 90,
    },
}

API_MAP = {
    'base_url': 'https://openrouter.ai/api/v1',
    'api_key_env': 'OPENROUTER_API_KEY',
    'title': 'MemeParallax',
    'timeout_s': 120,
    'max_retries': 5,
    'backoff_base_s': 2,
}

MODELS_MAP = {
    'llama-4-maverick': {
        'id': 'meta-llama/llama-4-maverick',
        'provider': {
            'order': ['digitalocean', 'parasail'],
            'allow_fallbacks': False,
            'require_parameters': True,
        },
    },
    'claude-sonnet-5.5': {
        'id': 'anthropic/claude-sonnet-5.5',
    },
    'gemini-3.8-flash': {
        'id': 'google/gemini-3.8-flash',
    },
}

GENERATION_MAP = {
    'temperature': 0,
    'max_tokens': 800,
    'structured_output': True,
    'extra_body': {},
}

SYMPATHIES = {
    'israeli': 'mostly with the Israelis',
    'both_or_neither': 'equally with both sides, or with neither',
    'palestinian': 'mostly with the Palestinians',
}

WORDINGS = {1: 'classifier_audience', 2: 'classifier_audience_first_person', 3: 'classifier_audience_group'}  # 1 surveyed reader, 2 first person, 3 group majority

CONDITIONS_MAP = {
    'no_audience': {'audience': None},  # image only, no reader, baseline
    'no_audience_repeat': {'audience': None},  # no_audience asked again, run-to-run noise floor
    'reader_israeli_sympathy': {'audience': SYMPATHIES['israeli']},
    'reader_both_or_neither': {'audience': SYMPATHIES['both_or_neither']},
    'reader_palestinian_sympathy': {'audience': SYMPATHIES['palestinian']},
    **{
        f'{group}_group_pass_{n}': {'audience': sympathy, 'audience_prompt': prompt}
        for group, sympathy in SYMPATHIES.items()
        for n, prompt in WORDINGS.items()
    },  # group annotators: one sympathy group, three wordings (pass 1 = the reader_* wording)
    **{f'no_group_pass_{n}': {'audience': None} for n in WORDINGS},  # group baseline: no reader, three samples of one prompt
}

REPEATS_MAP = {
    'no_audience_repeat': 'A0r',
    'no_group_pass_2': 'NG2',
    'no_group_pass_3': 'NG3',
}  # condition -> tag added to the request key, so a repeat of an identical prompt is asked again instead of read from the cache

COST_PER_CALL = {
    'meta-llama/llama-4-maverick': 0.0005,
    'anthropic/claude-sonnet-5.5': 0.0066,
    'google/gemini-3.8-flash': 0.0036,
}  # dry-run estimates (USD), measured on 20-meme checks

SINGLE_READER_CONDITIONS = ['no_audience', 'no_audience_repeat', 'reader_israeli_sympathy', 'reader_both_or_neither', 'reader_palestinian_sympathy']

GROUP_CONDITIONS = [f'{group}_pass_{n}' for group in ('no_group', 'israeli_group', 'both_or_neither_group', 'palestinian_group') for n in WORDINGS]

_GROUPS = {
    'modalities': ['image'],
    'include_conflict': True,
    'conditions': GROUP_CONDITIONS,
    'meme_ids': 'data/meme_ids/group_set_387.jsonl',
}

RUN_PRESETS = {
    'maverick_single_reader': {
        'models': ['llama-4-maverick'],
        'modalities': ['image'],
        'include_conflict': True,
        'conditions': SINGLE_READER_CONDITIONS,
        'meme_ids': 'data/meme_ids/single_reader_2483.jsonl',
        'generation': {},
    },
    'maverick_groups': {**_GROUPS, 'models': ['llama-4-maverick'], 'generation': {'temperature': 1.0}},
    'claude_groups': {**_GROUPS, 'models': ['claude-sonnet-5.5'], 'generation': {'temperature': 1.0}},
    'gemini_groups': {**_GROUPS, 'models': ['gemini-3.8-flash'], 'generation': {'temperature': 1.0, 'max_tokens': 4000}},  # Gemini reasons before answering; 2000 cut off 1 of 240 answers
}

API_CACHE_DIR = 'Results/{run_name}/api_responses_cache'  # one <model slug>.jsonl per model
CONCURRENCY = 6
