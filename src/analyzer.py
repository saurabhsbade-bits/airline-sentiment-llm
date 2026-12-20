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

CHALLENGE_TEXT = (
    "I was excited about the new update because the interface looks much cleaner. "
    "But the app keeps crashing whenever I try to make a payment. The support team "
    "has not responded, and I am honestly furious."
)

CHALLENGE_PROMPT = """Analyze the following social-media post independently. Do not assume its
overall sentiment or preselect emotions or topics. Decide based only on the text and explain
mixed or conflicting signals.

Post: "{challenge_text}"

Return a JSON object with exactly these fields:
{{
  "post_id": "challenge-post",
  "sentiment": "Positive|Negative|Neutral|Mixed",
  "emotions": ["one or more emotions expressed, or Other/Not identifiable"],
  "aspects": [
    {{
      "topic": "aspect identified from the text",
      "sentiment": "Positive|Negative|Neutral|Mixed",
      "evidence": "brief evidence from the post",
      "confidence": 0.0
    }}
  ],
  "evidence": "brief evidence supporting the overall classification",
  "confidence": 0.0,
  "justification": "Briefly explain the overall classification, including how mixed aspects were weighed."
}}

Identify the distinct aspects yourself; include only aspects supported by the post. Confidence
values must be from 0.0 to 1.0. Return valid JSON only.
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
        post_id = str(row.post_id)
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
    prompt = CHALLENGE_PROMPT.format(challenge_text=CHALLENGE_TEXT)
    result = client.complete_json(SYSTEM_PROMPT, prompt)
    allowed_sentiments = {"Positive", "Negative", "Neutral", "Mixed"}
    if result.get("sentiment") not in allowed_sentiments:
        raise ValueError("Challenge result has invalid overall sentiment")
    confidence = float(result.get("confidence", -1))
    if not 0 <= confidence <= 1:
        raise ValueError("Challenge confidence must be between 0 and 1")
    if not isinstance(result.get("aspects"), list) or len(result["aspects"]) < 1:
        raise ValueError("Challenge result must contain aspect analysis")
    for aspect in result["aspects"]:
        if aspect.get("sentiment") not in allowed_sentiments:
            raise ValueError("Challenge aspect has invalid sentiment")
        aspect_confidence = float(aspect.get("confidence", -1))
        if not 0 <= aspect_confidence <= 1:
            raise ValueError("Challenge aspect confidence must be between 0 and 1")
        aspect["confidence"] = aspect_confidence
    result["confidence"] = confidence
    return result

