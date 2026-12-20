import argparse
import json
from pathlib import Path

import pandas as pd

from src.analyzer import CHALLENGE_PROMPT, CHALLENGE_TEXT, analyze_challenge, analyze_posts
from src.data_loader import load_dataset
from src.llm_client import LLMClient
from src.preprocessing import preprocess
from src.reporting import aggregate, create_visualizations


ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze airline social-media sentiment with an LLM")
    parser.add_argument("--dataset", default="data/Tweets.csv")
    parser.add_argument("--limit", type=int, default=150)
    parser.add_argument("--airline", default=None, help="Filter to one airline, e.g. 'Virgin America'")
    parser.add_argument("--seed", type=int, default=42, help="Fixed seed for stratified random sampling")
    parser.add_argument("--provider", choices=["ollama", "ollama-cloud", "openai"], default=None)
    parser.add_argument("--model", default=None)
    args = parser.parse_args()

    dataset_path = (ROOT / args.dataset).resolve()
    frame, preprocessing_summary = load_dataset(
        dataset_path,
        args.limit,
        airline=args.airline,
        seed=args.seed,
    )
    frame = preprocess(frame)
    preprocessing_summary["cleaned_selected_count"] = len(frame)

    client = LLMClient(provider=args.provider, model=args.model)
    post_results, traces = analyze_posts(frame, client)
    challenge = analyze_challenge(client)

    report = aggregate(
        post_results,
        challenge,
        preprocessing_summary,
        model_info={"provider": client.provider, "model": client.model},
    )
    report["visualizations"] = create_visualizations(
        report,
        ROOT / "outputs" / "visualizations",
    )
    report["post_results"] = post_results

    output_dir = ROOT / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    cleaned_posts = frame.loc[
        :, ["post_id", "airline", "airline_sentiment", "text", "clean_text"]
    ]
    cleaned_posts.to_csv(output_dir / "cleaned_posts.csv", index=False)
    if len(post_results) >= 5:
        demo_posts = cleaned_posts.head(5).merge(
            pd.DataFrame(post_results),
            on="post_id",
            how="inner",
        )
        demo_posts.to_csv(ROOT / "data" / "sample_posts.csv", index=False)
    with (output_dir / "results.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
    with (output_dir / "model_responses.jsonl").open("w", encoding="utf-8") as handle:
        for trace in traces:
            handle.write(json.dumps(trace, ensure_ascii=False) + "\n")
        handle.write(json.dumps({
            "post_id": "challenge-post",
            "prompt": CHALLENGE_PROMPT.format(challenge_text=CHALLENGE_TEXT),
            "response": challenge,
        }, ensure_ascii=False) + "\n")

    print(json.dumps({
        "total_analyzed": len(post_results),
        "results": str(output_dir / "results.json"),
        "model_responses": str(output_dir / "model_responses.jsonl"),
        "visualizations": report["visualizations"],
    }, indent=2))


if __name__ == "__main__":
    main()
