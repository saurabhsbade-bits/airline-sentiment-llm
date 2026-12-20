import json
import os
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
        response = self._post(endpoint.rstrip("/") + "/api/chat", self._ollama_payload(system_prompt, user_prompt))
        content = response["message"]["content"]
        return json.loads(content)

    def _ollama_cloud(self, system_prompt: str, user_prompt: str) -> dict:
        api_key = os.getenv("OLLAMA_API_KEY")
        if not api_key:
            raise RuntimeError("OLLAMA_API_KEY is not configured")
        endpoint = os.getenv("OLLAMA_BASE_URL", "https://ollama.com").rstrip("/")
        response = self._post(
            endpoint + "/api/chat",
            self._ollama_payload(system_prompt, user_prompt),
            {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        )
        content = response["message"]["content"]
        return json.loads(content)

    def _ollama_payload(self, system_prompt: str, user_prompt: str) -> dict:
        return {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "format": "json",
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
