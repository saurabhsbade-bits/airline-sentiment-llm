import argparse
import json
from pathlib import Path

from src.analyzer import analyze_challenge, analyze_posts
from src.data_loader import load_dataset
from src.llm_client import LLMClient
from src.preprocessing import preprocess
from src.reporting import aggregate, create_visualizations


ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze airline social-media sentiment with an LLM")
    parser.add_argument("--dataset", default="data/Tweets.csv")
    parser.add_argument("--limit", type=int, default=150)
    parser.add_argument("--provider", choices=["ollama", "ollama-cloud", "openai"], default=None)
    parser.add_argument("--model", default=None)
    args = parser.parse_args()

    dataset_path = (ROOT / args.dataset).resolve()
    frame, preprocessing_summary = load_dataset(dataset_path, args.limit)
    frame = preprocess(frame)
    preprocessing_summary["cleaned_selected_count"] = len(frame)

    client = LLMClient(provider=args.provider, model=args.model)
    post_results, traces = analyze_posts(frame, client)
    challenge = analyze_challenge(client)

    report = aggregate(post_results, challenge, preprocessing_summary)
    report["visualizations"] = create_visualizations(
        report,
        ROOT / "outputs" / "visualizations",
    )
    report["post_results"] = post_results

    output_dir = ROOT / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_dir / "cleaned_posts.csv", index=False)
    with (output_dir / "results.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
    with (output_dir / "model_responses.jsonl").open("w", encoding="utf-8") as handle:
        for trace in traces:
            handle.write(json.dumps(trace, ensure_ascii=False) + "\n")
        handle.write(json.dumps({
            "post_id": "challenge-post",
            "prompt": "Complete challenge post aspect analysis",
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
