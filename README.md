# MemeParallax: simulated partisan readers of political memes

Code and prompts for the paper *Is Offense in the Eye of the Beholder or of the Model? Simulated Partisan Readers of Political Memes across Models and Prompts* (Ali Dadashzadeh and Renata Dividino, Brock University), Social Simulation with LLMs workshop at AAAI-27. MemeParallax asks vision-language models, through OpenRouter, whether political memes about the Israeli-Palestinian conflict are offensive: once with no reader, and once as each of three stated readers whose sympathies lie mostly with the Israelis, with both sides or neither, or mostly with the Palestinians. Llama 4 Maverick judges all 2,483 memes as one reader per condition at temperature 0, with a no-reader repeat as the noise floor. Llama 4 Maverick, Claude Sonnet 5.5 and Gemini 3.8 Flash also judge a set of 387 memes as group annotators: three wordings per group at temperature 1.0, majority vote, and a no-group baseline of three passes. The analysis measures how often the reader changes the verdict, whether the gap between the two partisan readers depends on the side a meme is about (side-aware) or has the same sign on every side (side-blind), and whether the partisan groups disagree more often on memes that a fine-tuned CLIP classifier gets confidently wrong.

## Repository layout

```
config.py                  all settings: models, prompts, conditions, run presets, seeds
main.py                    command line: build the index, run a preset
prism/
  dataset.py               PoliMeme index builder, index loader, image preprocessing
  prompts.py               prompt loading and message building
  client.py                OpenRouter client (retries, structured output, refusal and parse classification)
  schema.py                JSON answer schema and parser
  cache.py                 request keys and the append-only JSONL answer cache
  runner.py                plans (meme x condition) calls, skips cached ones, writes answers
  settings.py              typed config built from a preset
  stats.py                 McNemar, Holm, Cohen's kappa
prompts/                   system prompt, the three reader wordings, closing line
scripts/analysis.py        every number in the paper, from the answer caches
data/
  meme_ids/single_reader_2483.jsonl   memes of the one-reader run (2,438 labelled + 45 conflicting)
  meme_ids/group_set_387.jsonl        memes of the group runs
  study_sample.csv                    the 387 memes: set (confident_mistake, matched_correct, conflicting_labels) and matched_to (the paired mistake)
  meme_referents.csv                  referent of each labelled meme (a Wikipedia title named by Gemini 3.8 Flash)
  target_side.csv                     referent -> side (israeli_jewish, palestinian_muslim, other_both)
  predictions/labels.csv              every predicted label of the four runs (26,347 rows), no rationales
tests/                     unit tests; no network, no dataset needed
```

## Setup

Python 3.10 or later (developed with 3.10.11).

```
pip install -r requirements.txt
cp .env.example .env        # then put your key in .env, or export it
export OPENROUTER_API_KEY=...
python -m pytest -q
```

The key is read from the environment variable `OPENROUTER_API_KEY` (a `.env` file in the repository root is loaded automatically). Dry runs and tests need no key.

## Data

PoliMeme is available from its authors on request ("PoliMeme: Exploring Offensive Meme Propagation in the Israel-Palestine Conflict"). It has no redistribution license, so this repository contains no images, OCR text or gold labels; it contains only meme ids (the first 12 hex digits of each image's md5), the study-set membership, the model-named referents with their side mapping, and the models' predicted labels.

Place the dataset so that this path exists:

```
data/PoliMeme/Israel Palestine memes/offensive_content/offensive_images/
    Non_Offensive/
    Offensive/Directed/Community/
    Offensive/Directed/Individual/
    Offensive/Directed/Organization/
    Offensive/Undirected/
```

Then build the index (meme id, image path, label; duplicate images joined by content hash):

```
python main.py index
```

This writes `data/index/polimeme.csv` and should report 2,483 unique images, 2,438 labelled and 45 with conflicting labels. Only the offensiveness folders are used; the model sees the image only, never the OCR text.

Not reproduced here: the referent naming and side mapping (shipped as `data/meme_referents.csv` and `data/target_side.csv`), and the CLIP classifier that selected the 387 memes (shipped as `data/study_sample.csv`).

## Experiments

Rerunning the API calls is optional: the paper's tables can be reproduced from the released labels (see Analysis). Each preset in `config.RUN_PRESETS` is one run. Answers are appended to `Results/<preset>/api_responses_cache/<model>.jsonl`; a call whose request key is already in the cache is skipped, so an interrupted run resumes where it stopped. Check the call count and cost first with `--dry-run` (no network, no key):

```
python main.py run --run maverick_single_reader --dry-run
python main.py run --run maverick_single_reader
python main.py run --run maverick_groups
python main.py run --run claude_groups
python main.py run --run gemini_groups
```

| preset | paper | model | memes | conditions | calls |
|---|---|---|---|---|---|
| `maverick_single_reader` | Setup, "One reader per condition"; "Maverick, one reader" rows | Llama 4 Maverick, temperature 0 | 2,483 | no reader, no reader asked again, three readers (surveyed-reader wording) | 12,415 |
| `maverick_groups` | Setup, "Reader groups"; "Maverick, groups" rows | Llama 4 Maverick, temperature 1.0 | 387 | 4 groups (no group + 3 sympathies) x 3 passes | 4,644 |
| `claude_groups` | "Claude, groups" rows | Claude Sonnet 5.5, temperature 1.0 | 387 | as above | 4,644 |
| `gemini_groups` | "Gemini, groups" rows | Gemini 3.8 Flash, temperature 1.0, 4,000-token cap | 387 | as above | 4,644 |

Group passes: pass 1 uses the surveyed-reader wording (`prompts/audience.md`), pass 2 the first-person wording (`prompts/audience_first_person.md`), pass 3 the group-majority wording (`prompts/audience_group.md`). The no-group baseline asks the plain prompt three times. All runs use seed 1234 and the same system prompt (`prompts/system.md`) and JSON schema; Maverick is pinned to a fixed provider order with no fallbacks. Useful options: `--limit N` (first N calls; calls are ordered meme by meme, so `--limit 240` on a group preset is the first 20 memes), `--conditions a,b`, `--set key=value` (override any config value, e.g. `--set paths.index_csv=...`).

The test `tests/test_prompts.py::test_request_keys_match_the_paper_runs` checks that the prompts, parameters and providers give the same request keys as the runs reported in the paper.

## Analysis

The paper's numbers can be reproduced for free from the released labels, once you have the dataset and have built the index (it supplies the gold labels):

```
python main.py index
python scripts/analysis.py --from-labels
```

`data/predictions/labels.csv` has one row per answer of the four runs: `meme_id`, `preset`, `condition`, `pass` (1 to 3 for group passes, empty otherwise), `wording` (`surveyed_reader`, `first_person`, `group_majority`; empty when no reader is stated) and `predicted_offensive` (1 = Offensive, 0 = Non_Offensive). All 26,347 answers of the paper's runs parsed, so every (meme, condition) of each preset is present. It has no rationales, so with `--from-labels` the rationale count (the "rationale is a weak guide" paragraph) is skipped; every other section is identical to a run from the caches.

After rerunning the four presets yourself, run from your own API caches instead (this also computes the rationale count):

```
python scripts/analysis.py
```

Either way the script reads the index (gold labels), `data/study_sample.csv`, `data/meme_referents.csv` and `data/target_side.csv`, and writes `Results/analysis/extra_analysis.md` and `extra_analysis.json`. Bootstrap: 2,000 resamples over memes (or matched pairs), seed 1234.

| output section | paper |
|---|---|
| Run health | Setup: calls, every answer parsed, none refused |
| 1. Numbers in the paper: stated vs recomputed | checks the paper's main numbers against the recomputed values (all should read "yes") |
| 2. All models on the same 387 memes, first table (offensive rate / accuracy) | Table of offensive rates per reader; accuracy against the PoliMeme label |
| 2. second table (Israeli sympathy minus Palestinian sympathy, per side) and the "Maverick, 2,438" row | Table of the partisan gap by side, interaction p, pattern; the 2,438-meme Maverick numbers |
| 3 and 6. Group-split on CLIP's confident mistakes vs matched correct, and its noise reference | "Simulated groups disagree where the classifier fails" |
| 3. Each wording as its own single reader | Table of the partisan gap per wording, Holm-adjusted interaction p, partisan disagreement |
| 4. What changes against the no-audience baseline, and rationale mentions | "The reader changes many verdicts", "Most readers make the model more lenient", "The rationale is a weak guide to the change" |
| 5. Do the models split the same memes? | "The models do not split the same memes" (Cohen's kappa) |

Rationales and raw answers are not included (rationales can quote text from the memes); rerun the presets above to regenerate them.

## Cost

Measured cost of the paper's runs, about $58 in total: Maverick one reader $7.28, Maverick groups $2.40, Claude groups $31.59, Gemini groups $16.91 (each group figure includes its 20-meme check). Dry-run estimates from `config.COST_PER_CALL`: $6.21, $2.32, $30.65 and $16.72. Prices and model availability on OpenRouter can change.

## License

Code: MIT (see `LICENSE`). Dataset: not included; obtain PoliMeme from its authors.

## Citation

```bibtex
@inproceedings{dadashzadeh2027memeparallax,
  title     = {Is Offense in the Eye of the Beholder or of the Model? Simulated Partisan Readers of Political Memes across Models and Prompts},
  author    = {Dadashzadeh, Ali and Dividino, Renata},
  booktitle = {Social Simulation with LLMs Workshop at AAAI-27},
  year      = {2027},
  note      = {Non-archival}
}
```
