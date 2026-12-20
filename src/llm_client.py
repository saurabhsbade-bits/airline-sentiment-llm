import json
import os
import time
import urllib.request


class LLMClient:
    def __init__(self, provider: str | None = None, model: str | None = None):
        self.provider = (provider or os.getenv("LLM_PROVIDER", "ollama")).lower()
        self.model = model or os.getenv("LLM_MODEL", "llama3.1")

    def complete_json(self, system_prompt: str, user_prompt: str) -> dict:
        if self.provider == "ollama":
            return self._ollama(system_prompt, user_prompt)
        if self.provider == "ollama-cloud":
            return self._ollama_cloud(system_prompt, user_prompt)
        if self.provider == "openai":
            return self._openai(system_prompt, user_prompt)
        raise ValueError("LLM_PROVIDER must be 'ollama', 'ollama-cloud', or 'openai'")

    def _ollama(self, system_prompt: str, user_prompt: str) -> dict:
        endpoint = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        return self._ollama_chat_json(
            endpoint.rstrip("/") + "/api/chat",
            self._ollama_payload(system_prompt, user_prompt),
        )

    def _ollama_cloud(self, system_prompt: str, user_prompt: str) -> dict:
        api_key = os.getenv("OLLAMA_API_KEY")
        if not api_key:
            raise RuntimeError("OLLAMA_API_KEY is not configured")
        endpoint = os.getenv("OLLAMA_BASE_URL", "https://ollama.com").rstrip("/")
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0,
            "response_format": {"type": "json_object"},
        }
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        last_error = None
        for attempt in range(3):
            response = self._post(endpoint + "/v1/chat/completions", payload, headers)
            choices = response.get("choices") or []
            message = choices[0].get("message", {}) if choices else {}
            content = message.get("content", "") if isinstance(message, dict) else ""
            if isinstance(content, str) and content.strip():
                try:
                    result = json.loads(content)
                except json.JSONDecodeError as error:
                    preview = content.strip().replace("\n", " ")[:160]
                    last_error = ValueError(
                        f"invalid JSON response beginning {preview!r}"
                    )
                else:
                    if not isinstance(result, dict):
                        raise ValueError("Ollama Cloud returned JSON that is not an object")
                    return result
            else:
                reason = response.get("done_reason", "not provided")
                last_error = ValueError(
                    f"Ollama Cloud returned empty response content "
                    f"(finish_reason={reason!r})"
                )

            if attempt < 2:
                time.sleep(attempt + 1)

        raise RuntimeError(
            f"Ollama Cloud model {self.model!r} did not return valid JSON after 3 attempts: "
            f"{last_error}. Try again or select another model."
        ) from last_error

    def _ollama_chat_json(
        self,
        url: str,
        payload: dict,
        headers: dict | None = None,
    ) -> dict:
        last_error = None
        for attempt in range(3):
            response = self._post(url, payload, headers)
            message = response.get("message", {})
            content = message.get("content", "") if isinstance(message, dict) else ""
            if isinstance(content, str) and content.strip():
                try:
                    result = json.loads(content)
                except json.JSONDecodeError as error:
                    last_error = error
                else:
                    if not isinstance(result, dict):
                        raise ValueError("Ollama returned JSON that is not an object")
                    return result
            else:
                reason = response.get("done_reason", "not provided")
                last_error = ValueError(
                    f"Ollama returned empty message content (done_reason={reason!r})"
                )

            if attempt < 2:
                time.sleep(attempt + 1)

        raise RuntimeError(
            f"Ollama model {self.model!r} did not return valid JSON after 3 attempts: "
            f"{last_error}. Try again or select another model."
        ) from last_error

    def _ollama_payload(self, system_prompt: str, user_prompt: str) -> dict:
        return {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "format": "json",
            "think": False,
        }

    def _openai(self, system_prompt: str, user_prompt: str) -> dict:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is not configured")
        endpoint = os.getenv(
            "OPENAI_BASE_URL",
            "https://api.openai.com/v1",
        ).rstrip("/")
        payload = {
            "model": self.model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        response = self._post(
            endpoint + "/chat/completions",
            payload,
            {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        )
        content = response["choices"][0]["message"]["content"]
        return json.loads(content)

    @staticmethod
    def _post(url: str, payload: dict, headers: dict | None = None) -> dict:
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers or {"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=120) as response:
            return json.loads(response.read().decode("utf-8"))
