# Twitter US Airline Sentiment — NLP Assignment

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

The application selects up to 150 posts by default, stratified across positive, neutral, and negative
source labels using random sampling. Use `--airline` to focus on one brand and `--seed` to make the
selection reproducible. It assigns generated IDs (`P001`, `P002`, ...) after preprocessing rather
than using the source CSV's scientific-notation tweet IDs.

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
python main.py --dataset data/Tweets.csv --limit 3 --airline "Virgin America" --seed 42 --provider ollama-cloud --model "$LLM_MODEL"
```

If the small test succeeds, run the assignment analysis:

```bash
python main.py --dataset data/Tweets.csv --limit 150 --airline "Virgin America" --seed 42 --provider ollama-cloud --model "$LLM_MODEL"
```

The default dataset path is `data/Tweets.csv`. The selected airline and seed are recorded in
`outputs/results.json`. The model provider and model identifier are also recorded there.

The application writes:

- `outputs/results.json`
- `outputs/model_responses.jsonl`
- `outputs/cleaned_posts.csv`
- `data/sample_posts.csv` (five analyzed example posts with their model results)
- `outputs/visualizations/sentiment_distribution.png`
- `outputs/visualizations/emotion_distribution.png`
- `outputs/visualizations/theme_distribution.png`

## Prayogshala Run Verification

The updated code was run from Prayogshala's Linux terminal using the Ollama Cloud model
`deepseek-v4.1-flash`. The run completed with 150 analyzed posts. The command used the default
all-airline dataset (no `--airline` filter), with stratified random sampling and the default seed
`42`. Results use generated post IDs, normalized themes, and a neutral challenge prompt. The
provider, model, selected airline/filter, seed, and sampling details are recorded in
`outputs/results.json`.

The terminal screenshot below records the successful run. The generated `outputs/` files and
`data/sample_posts.csv` are produced in the Prayogshala workspace. To include the run's actual
evidence in the repository, commit those generated files there:

```bash
git add data/sample_posts.csv outputs/results.json outputs/model_responses.jsonl outputs/cleaned_posts.csv outputs/visualizations
git commit -m "Add reproducible airline sentiment analysis evidence"
git push
```

For assignment evidence, capture the Prayogshala portal/student credentials and the successful
terminal output. The screenshots below are from the completed session; its portal session URL is
temporary and non-reproducible.

### Screenshots

The updated-run screenshot confirms completion. The charts below are from the earlier run and should
be replaced with the latest files from `outputs/visualizations/` if using them as current result
figures.

![Updated Prayogshala run showing 150 analyzed posts with the reviewed code](docs/screenshots/prayogshala-updated-run.png)

![Prayogshala terminal run showing 147 analyzed posts](docs/screenshots/prayogshala-run.png)

*Earlier Prayogshala terminal output: 147 analyzed posts.*

![Sentiment distribution chart](docs/screenshots/sentiment-distribution.png)

![Emotion distribution chart](docs/screenshots/emotion-distribution.png)

![Theme distribution chart](docs/screenshots/theme-distribution.png)

*The earlier theme chart shows free-text topic labels. The updated pipeline groups labels into
broader themes before charting.*

## Output Shape

Every post result contains `post_id`, `sentiment`, `emotion`, `topic`, `evidence`, and `confidence`.
The aggregate report contains counts and percentages, emotion distribution, recurring themes,
representative posts, preprocessing statistics, and the complete challenge-post result.

## Edge Cases

- Sarcasm is classified using the complete sentence and contrast in meaning.
- Slang and abbreviations are interpreted from airline/customer-service context.
- Emojis are retained and may strengthen or contradict textual sentiment.
- Hashtags are retained and used as topic or evidence when meaningful.
- URLs and mentions are removed because they do not normally express sentiment.
- Mixed posts use an overall label plus challenge aspect sentiment and evidence.

## Tests

```bash
python -m pytest -q tests
```

## Deliverables

- Python source code and dataset download helper
- Input dataset downloaded locally (not committed to the public repository)
- preprocessing and prompt implementation
- aggregate JSON and visualizations
- prompt/model response traces
- this setup and execution guide
