SYSTEM_PROMPT = (
    "You are a social-media sentiment analyst. Return only valid JSON. "
    "Use evidence from the post and do not invent facts."
)

POST_PROMPT = """Analyze this airline social-media post.

Post ID: {post_id}
Post: {text}

Return a JSON object with exactly these fields:
{{
  "post_id": "{post_id}",
  "sentiment": "Positive|Negative|Neutral",
  "emotion": "joy|anger|frustration|sadness|excitement|uncertainty|Other|Not identifiable",
  "topic": "brief topic/theme",
  "evidence": "short quote or explanation from the post",
  "confidence": 0.0
}}

Use aspect context and recognize sarcasm, slang, abbreviations, hashtags, and emojis.
"""

CHALLENGE_PROMPT = """Analyze this complete post:

"I was excited about the new update because the interface looks much cleaner. But the app keeps crashing whenever I try to make a payment. The support team has not responded, and I am honestly furious."

Return a JSON object with exactly:
{{
  "post_id": "challenge-post",
  "sentiment": "Negative",
  "emotions": ["excitement", "frustration", "anger"],
  "aspects": [
    {{
      "topic": "interface/update",
      "sentiment": "Positive",
      "evidence": "brief evidence",
      "confidence": 0.0
    }},
    {{
      "topic": "app stability/payment",
      "sentiment": "Negative",
      "evidence": "brief evidence",
      "confidence": 0.0
    }},
    {{
      "topic": "customer support",
      "sentiment": "Negative",
      "evidence": "brief evidence",
      "confidence": 0.0
    }}
  ],
  "evidence": "short overall evidence",
  "confidence": 0.0,
  "justification": "Explain why the overall sentiment is Negative despite positive interface feedback."
}}

Keep the answer in JSON and use values from 0.0 to 1.0.
"""


def validate_post_result(result: dict, post_id: str) -> dict:
    required = {"post_id", "sentiment", "emotion", "topic", "evidence", "confidence"}
    missing = required - set(result)
    if missing:
        raise ValueError(f"Missing result fields: {sorted(missing)}")
    if result["sentiment"] not in {"Positive", "Negative", "Neutral"}:
        raise ValueError("Invalid sentiment")
    confidence = float(result["confidence"])
    if not 0 <= confidence <= 1:
        raise ValueError("Confidence must be between 0 and 1")
    result["post_id"] = str(post_id)
    result["confidence"] = confidence
    return result


def analyze_posts(frame, client) -> tuple[list, list]:
    results = []
    traces = []
    for row in frame.itertuples(index=False):
        post_id = str(row.tweet_id)
        text = row.clean_text
        prompt = POST_PROMPT.format(post_id=post_id, text=text.replace("{", "(").replace("}", ")"))
        raw = client.complete_json(SYSTEM_PROMPT, prompt)
        result = validate_post_result(raw, post_id)
        results.append(result)
        traces.append({
            "post_id": post_id,
            "prompt": prompt,
            "response": result,
        })
    return results, traces


def analyze_challenge(client) -> dict:
    result = client.complete_json(SYSTEM_PROMPT, CHALLENGE_PROMPT)
    if result.get("sentiment") not in {"Positive", "Negative", "Neutral"}:
        raise ValueError("Challenge result has invalid overall sentiment")
    confidence = float(result.get("confidence", -1))
    if not 0 <= confidence <= 1:
        raise ValueError("Challenge confidence must be between 0 and 1")
    if not isinstance(result.get("aspects"), list) or len(result["aspects"]) < 1:
        raise ValueError("Challenge result must contain aspect analysis")
    result["confidence"] = confidence
    return result

