from typing import Any, Dict, List

from config.settings import get_settings


class LLMFactory:
    """Thin wrapper around the Gemini API so the rest of the app can call
    `create_completion(messages=...)` without depending on Gemini's SDK
    shape directly.
    """

    def __init__(self):
        self.settings = get_settings()
        self.client = self._initialize_client()

    def _initialize_client(self) -> Any:
        import google.generativeai as genai

        if not self.settings.gemini.api_key:
            raise ValueError(
                "GEMINI_API_KEY is not set. Add it to app/.env "
                "(get a free key at https://aistudio.google.com/app/apikey)."
            )
        genai.configure(api_key=self.settings.gemini.api_key)
        return genai

    def create_completion(self, messages: List[Dict[str, str]], **kwargs) -> str:
        """Send chat messages to Gemini and return the raw text reply.

        Args:
            messages: A list of {"role": ..., "content": ...} dicts, using
                roles "system", "user", and "assistant" (OpenAI-style format).

        Returns:
            The text content of the model's reply.
        """
        settings = self.settings.gemini
        model = self.client.GenerativeModel(kwargs.get("model", settings.default_model))

        # Gemini has no "system" role, so we prepend it to the first user turn.
        system_prompt = ""
        history = []
        for m in messages:
            if m["role"] == "system":
                system_prompt += m["content"] + "\n\n"
            elif m["role"] == "user":
                history.append(system_prompt + m["content"] if system_prompt else m["content"])
                system_prompt = ""
            elif m["role"] == "assistant":
                history.append(m["content"])

        prompt = "\n\n".join(history)
        response = model.generate_content(
            prompt,
            generation_config={
                "temperature": kwargs.get("temperature", settings.temperature),
                "max_output_tokens": kwargs.get("max_tokens", settings.max_tokens),
            },
        )
        return response.text
