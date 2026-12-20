# Twitter US Airline Sentiment — NLP Assignment

## Dataset

This project uses the Twitter US Airline Sentiment dataset (`Tweets.csv`), originally distributed for
the CrowdFlower/Twitter airline-sentiment task. Dataset files are not tracked in this code repository.
Download the public mirror to `data/Tweets.csv` with:

```powershell
python scripts/download_dataset.py
```

The mirror source and original Kaggle page are:

- https://github.com/meenarapaka/Sentiment-Analysis-on-U.S.-Airline-Dataset
- Kaggle task: https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment

The application selects 150 posts by default, with 50 posts from each positive, neutral, and negative
class when available. After preprocessing and duplicate removal, it must retain at least 100 posts.

## Setup

```powershell
cd "<workspace>"
py -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

## Configure an LLM

### Option A: OpenAI-compatible API

```powershell
$env:LLM_PROVIDER="openai"
$env:LLM_MODEL="gpt-4o-mini"
$env:OPENAI_API_KEY="your-key"
python main.py --provider openai --model gpt-4o-mini
```

For another OpenAI-compatible endpoint, set `OPENAI_BASE_URL`.

### Option B: Ollama Cloud API

This uses Ollama's hosted API and does not require installing a local Ollama server. Get a model
identifier from the Ollama cloud model catalog, then set the API key as an environment variable:

```bash
export OLLAMA_API_KEY="your-key"
export LLM_PROVIDER="ollama-cloud"
export LLM_MODEL="your-ollama-model"
python main.py --provider ollama-cloud --model "$LLM_MODEL"
```

In PowerShell, use `$env:OLLAMA_API_KEY="your-key"` and `$env:LLM_MODEL="your-ollama-model"`.
The key is sent as a bearer token to Ollama's OpenAI-compatible
`https://ollama.com/v1/chat/completions` endpoint; do not paste it into source files or commit it.

Ollama Cloud requests use JSON response mode. If the model still returns empty or malformed JSON,
the client retries up to three times and then reports a diagnostic error.

### Option C: Local Ollama

Install Ollama and a model, start Ollama, then run:

```powershell
ollama pull llama3.1
$env:LLM_PROVIDER="ollama"
$env:LLM_MODEL="llama3.1"
python main.py --provider ollama --model llama3.1
```

The local Ollama server does not use this API key. API keys are read only from environment variables
and must not be written to source code or output files.

Ollama requests disable separate thinking output and ask for JSON. If the model still returns empty
or malformed JSON, the client retries up to three times and then reports a diagnostic error.

## Run

```powershell
python main.py --dataset data/Tweets.csv --limit 150 --provider ollama-cloud --model "$LLM_MODEL"
```

The default dataset path is `data/Tweets.csv`; no need to specify `--dataset` after downloading it.

The application writes:

- `outputs/results.json`
- `outputs/model_responses.jsonl`
- `outputs/cleaned_posts.csv`
- `outputs/visualizations/sentiment_distribution.png`
- `outputs/visualizations/emotion_distribution.png`
- `outputs/visualizations/theme_distribution.png`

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

```powershell
python -m pytest -q tests
```

## Deliverables

- Python source code and dataset download helper
- Input dataset downloaded locally (not committed to the public repository)
- preprocessing and prompt implementation
- aggregate JSON and visualizations
- prompt/model response traces
- this setup and execution guide
