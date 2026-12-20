# Social Media Sentiment and Emotion Analysis Using LLMs

## Project Overview

This Python application analyzes short social-media posts about U.S. airlines using an actual LLM.
For each post it produces structured sentiment, emotion, topic, evidence, and confidence fields;
then aggregates results into a JSON report and three charts. A separate challenge post receives
overall and aspect-level analysis.

```text
Tweets.csv --> select and balance --> clean and normalize --> LLM analysis --+
                                                                              +--> report JSON + charts
Challenge post ---------------------> LLM aspect analysis -------------------+
```

Source-dataset sentiment labels are used only to create a balanced sample. They are never sent to
the LLM; the model receives the post ID and cleaned post text.

## Project Structure

| Path | Purpose |
|---|---|
| `main.py` | CLI entry point; runs the complete analysis |
| `scripts/download_dataset.py` | Downloads the public dataset CSV |
| `src/data_loader.py` | Validates, filters, deduplicates, and stratifies posts |
| `src/preprocessing.py` | Normalizes text and generates stable `P001`-style IDs |
| `src/llm_client.py` | OpenAI-compatible API, Ollama Cloud, and local Ollama clients |
| `src/analyzer.py` | Analysis prompts, response validation, and challenge analysis |
| `src/reporting.py` | Theme normalization, aggregation, and visualizations |
| `prompts/` | Reference prompt descriptions |
| `tests/test_assignment.py` | Automated unit tests using a mocked LLM |
| `outputs/` | Generated report, response traces, cleaned posts, and charts |

## Dataset

This project uses the Twitter US Airline Sentiment dataset (`Tweets.csv`), originally distributed for
the CrowdFlower/Twitter airline-sentiment task. Dataset files are not tracked in this code repository.
Download the public mirror to `data/Tweets.csv` with:

```bash
python scripts/download_dataset.py
```

The mirror source and original Kaggle page are:

- https://github.com/meenarapaka/Sentiment-Analysis-on-U.S.-Airline-Dataset
- Kaggle task: https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment

The source file contains 14,640 posts from six airlines. By default, the application samples across
all airlines. Use `--airline "Virgin America"` to focus on one brand. Sampling is random and
stratified across the source's positive, neutral, and negative labels, with a fixed seed (`42` by
default). These source labels are used for sampling only, not as the LLM's answer. The program
generates stable post IDs (`P001`, `P002`, ...) instead of relying on source IDs represented in
scientific notation.

For the assignment's single-brand analysis, Virgin America has enough data for a balanced sample of
150 posts. Set the same `--seed` to reproduce the sample.

## Preprocessing

The loader handles missing text, filters to the requested airline when provided, removes duplicate
post text, and samples each available source-sentiment class. The preprocessing step then:

- Unicode-normalizes text and unescapes HTML entities
- Removes HTML tags, URLs, and `@mentions`
- Reduces runs of three or more repeated characters to two
- Normalizes whitespace and drops posts that are empty after cleaning
- Removes duplicate cleaned text
- Preserves hashtags and emojis as sentiment, emotion, and context cues

Generated post IDs are assigned after cleaning and deduplication, so they are unique within each run.

## Setup

```bash
cd airline-sentiment-llm
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Configure an LLM

### Option A: OpenAI-compatible API

```bash
export LLM_PROVIDER="openai"
export LLM_MODEL="gpt-4o-mini"
read -rsp "OpenAI API key: " OPENAI_API_KEY
printf '\n'
export OPENAI_API_KEY
python main.py --provider openai --model gpt-4o-mini
```

For another OpenAI-compatible endpoint, set `OPENAI_BASE_URL`.

### Option B: Ollama Cloud API

This uses Ollama's hosted API and does not require installing a local Ollama server. Get a model
identifier from the Ollama cloud model catalog, then set the API key as an environment variable:

```bash
read -rsp "Ollama API key: " OLLAMA_API_KEY
printf '\n'
export OLLAMA_API_KEY
export LLM_PROVIDER="ollama-cloud"
export LLM_MODEL="deepseek-v4.1-flash"
```

`read -rsp` hides the key as you type. Replace the example model identifier if needed. The key is
sent as a bearer token to Ollama's OpenAI-compatible
`https://ollama.com/v1/chat/completions` endpoint; do not paste it into source files or commit it.

Ollama Cloud requests use JSON response mode. If the model still returns empty or malformed JSON,
the client retries up to three times and then reports a diagnostic error.

### Option C: Local Ollama

Install Ollama and a model, start Ollama, then run:

```bash
ollama pull llama3.1
export LLM_PROVIDER="ollama"
export LLM_MODEL="llama3.1"
python main.py --provider ollama --model llama3.1
```

The local Ollama server does not use this API key. API keys are read only from environment variables
and must not be written to source code or output files.

Ollama requests disable separate thinking output and ask for JSON. If the model still returns empty
or malformed JSON, the client retries up to three times and then reports a diagnostic error.

## Run

```bash
python scripts/download_dataset.py
python main.py --dataset data/Tweets.csv --limit 3 --airline "Virgin America" --seed 42 \
  --provider ollama-cloud --model "$LLM_MODEL"
```

If the small test succeeds, run the assignment analysis:

```bash
python main.py --dataset data/Tweets.csv --limit 150 --airline "Virgin America" --seed 42 \
  --provider ollama-cloud --model "$LLM_MODEL"
```

The default dataset path is `data/Tweets.csv`. Omit `--airline "Virgin America"` only when you
intend to analyze a balanced sample across all airlines. The selected airline, seed, sampling
details, provider, and model identifier are recorded in `outputs/results.json`.

The application writes:

- `outputs/results.json`
- `outputs/model_responses.jsonl`
- `outputs/cleaned_posts.csv`
- `data/sample_posts.csv` (five analyzed example posts with their model results)
- `outputs/visualizations/sentiment_distribution.png`
- `outputs/visualizations/emotion_distribution.png`
- `outputs/visualizations/theme_distribution.png`

When at least five posts are analyzed, `data/sample_posts.csv` contains five sample posts with their
LLM results. The full challenge response is stored under `challenge_task` in `outputs/results.json`
and as the final entry in `outputs/model_responses.jsonl`.

## LLM Integration and Prompts

The application supports OpenAI-compatible APIs, Ollama Cloud, and a local Ollama server. API
credentials are read from environment variables only; do not put keys in source files or output.
LLM calls request JSON and validate required fields and confidence ranges. Ollama responses that
are empty or malformed are retried up to three times before a diagnostic error is raised. Network
requests have a 120-second timeout.

The system and analysis prompts are defined in `src/analyzer.py`; the `prompts/` directory contains
reference copies. `outputs/model_responses.jsonl` records each submitted prompt and parsed response.

## Result Schema

Each analyzed post contains:

```json
{
  "post_id": "P001",
  "sentiment": "Positive",
  "emotion": "joy",
  "topic": "in-flight experience",
  "evidence": "Short text-grounded evidence",
  "confidence": 0.9
}
```

The aggregate JSON includes sentiment counts and percentages, emotion frequencies, normalized
themes, representative posts, the complete challenge analysis, preprocessing/sampling details,
model configuration, visualization paths, and all per-post results.

## Challenge Task

The supplied challenge post is analyzed independently: the prompt does not prescribe an overall
sentiment, emotion list, or aspects. The model chooses an overall `Positive`, `Negative`, `Neutral`,
or `Mixed` label; identifies emotions and distinct aspects; assigns sentiment, evidence, and
confidence to each aspect; and briefly justifies its overall decision. The separate aspect list
preserves mixed feedback even when the overall sentiment is one label.

For this post, check whether the response recognizes the positive interface comment alongside the
payment crashes and unresponsive support. The actual model-generated result, not an assumed answer,
is in `outputs/results.json`.

## Aggregation and Visualizations

`src/reporting.py` groups free-text topic labels into broad themes such as delays/cancellations,
customer service, baggage, in-flight experience, booking/ticketing, pricing/fees, and other/unclear.
This reduces one-off topic phrasings before counting. Theme normalization is keyword-based, so
review the `Other / unclear` category for topics that need a new mapping.

The sentiment chart uses explicit label-to-color mapping: Positive is green, Neutral is gray, and
Negative is red. The other charts show emotion frequencies and the ten most frequent normalized
themes.

## Prayogshala Run Verification

The updated code ran successfully in Prayogshala's Linux terminal with Ollama Cloud model
`deepseek-v4.1-flash`; the displayed run completed with 150 analyzed posts. That demonstrated run
used the default all-airline sample (no `--airline` filter) and seed `42`. For the assignment's
single-brand scope, use the Virgin America command in the Run section and regenerate the JSON and
charts before presenting those results as a brand-specific analysis.

The terminal screenshot below records the successful 150-post run. The latest chart screenshots
below show the generated visualizations from Prayogshala. The `docs/screenshots/` copies are
submission/documentation evidence; use the actual `outputs/` PNGs in any report.

The following command adds generated analysis evidence and charts to version control after a run.
Dataset CSVs are excluded by default; `data/sample_posts.csv` is explicitly allowed:

```bash
git add data/sample_posts.csv outputs/results.json outputs/model_responses.jsonl outputs/cleaned_posts.csv outputs/visualizations
git commit -m "Add reproducible airline sentiment analysis evidence"
git push
```

For assignment evidence, include the Prayogshala portal screenshot that shows the student's
credentials as required by the assignment instructions, along with successful terminal output.

### Screenshots

![Updated Prayogshala run showing 150 analyzed posts with the reviewed code](docs/screenshots/prayogshala-updated-run.png)

![Latest sentiment distribution screenshot from Prayogshala](docs/screenshots/latest-sentiment-distribution.png)

![Latest emotion distribution screenshot from Prayogshala](docs/screenshots/latest-emotion-distribution.png)

![Latest normalized theme distribution screenshot from Prayogshala](docs/screenshots/latest-theme-distribution.png)

## Output Shape

Every post result contains `post_id`, `sentiment`, `emotion`, `topic`, `evidence`, and `confidence`.
The aggregate report contains counts and percentages, emotion distribution, recurring themes,
representative posts, preprocessing statistics, and the complete challenge-post result.

## Edge Cases

- **Sarcasm:** surface polarity can contradict intent; the LLM receives the complete post and the
  prompt calls out sarcasm. Hashtags such as `#sarcasm` are preserved as cues.
- **Slang and abbreviations:** these are not expanded or removed; the model interprets them from
  context, but ambiguity can remain.
- **Emojis and hashtags:** preserved because they can express or modify sentiment, emotion, topic,
  or sarcasm.
- **Mixed sentiment:** the challenge output includes overall sentiment and aspect-level labels.
- **URLs and mentions:** removed as identifiers/noisy text, while the rest of the post remains.

LLM classifications can still be inconsistent or miss subtle sarcasm. Evidence and confidence are
provided for review; confidence should not be treated as a calibrated probability.

## Limitations

- The dataset is historical and covers a limited time window; it cannot establish current airline
  opinion or prove a temporal trend in emerging topics.
- Keyword-based theme normalization can miss synonyms or assign ambiguous posts to `Other / unclear`.
- The dataset's human sentiment labels are used only for stratified sampling in this version; no
  accuracy, confusion matrix, or F1 evaluation is reported.
- Analysis calls are sequential and do not checkpoint partial progress. A failed full run must be
  restarted.

## Tests

```bash
python -m pytest -q tests
```

The 14 tests cover preprocessing and unique IDs, deterministic airline-filtered sampling, challenge
prompt and response validation, theme normalization, sentiment chart colors, aggregation, and
mocked Ollama Cloud behavior. Tests do not make real LLM requests and require no API key.

## Deliverables

- Python source code, tests, and dataset download helper
- Input dataset downloaded locally (not committed to the public repository)
- Preprocessing and prompts
- Machine-readable per-post and aggregate results, model response traces, and visualizations
- This setup, run, and assignment guide
