import json
from collections.abc import AsyncIterator

import httpx

from app.inference.base import Backend, BackendError, BackendInputError, Chunk
from app.schemas import Generate


class LlamaCppBackend(Backend):
    def __init__(self, url: str, model: str, timeout: float):
        self.model = model
        self.client = httpx.AsyncClient(base_url=url, timeout=timeout, trust_env=False)

    async def health(self) -> dict:
        try:
            response = await self.client.get("/v1/models", timeout=3)
            response.raise_for_status()
            ids = [row["id"] for row in response.json()["data"]]
            return {"available": self.model in ids, "model": self.model, "loaded": ids, "backend": "llama"}
        except (httpx.HTTPError, ValueError, TypeError, KeyError):
            return {"available": False, "model": self.model, "backend": "llama"}

    async def environment(self) -> dict:
        info = {"backend": "llama", "model": self.model}
        try:
            props = (await self.client.get("/props", timeout=3)).raise_for_status().json()
            models = (await self.client.get("/v1/models", timeout=3)).raise_for_status().json()["data"]
            meta = next((row.get("meta", {}) for row in models if row["id"] == self.model), {})
            info.update(build=props.get("build_info"), backend_slots=props.get("total_slots"),
                        context_size=props.get("default_generation_settings", {}).get("n_ctx"),
                        quantization=meta.get("ftype"), parameters=meta.get("n_params"))
        except (httpx.HTTPError, TypeError, KeyError, ValueError):
            info["metadata_available"] = False
        return info

    async def stream(self, spec: Generate) -> AsyncIterator[Chunk]:
        payload = spec.model_dump(exclude={"prompt", "model"})
        payload.update(model=self.model, messages=[{"role": "user", "content": spec.prompt}],
                       stream=True, stream_options={"include_usage": True})
        try:
            async with self.client.stream("POST", "/v1/chat/completions", json=payload) as response:
                if response.status_code in (400, 413, 422):
                    raise BackendInputError("Backend rejected generation input")
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        return
                    event = json.loads(data)
                    if "error" in event:
                        raise BackendError("Backend reported an inference error")
                    choices = event.get("choices") or []
                    text = choices[0].get("delta", {}).get("content") if choices else ""
                    usage = event.get("usage") or {}
                    timings = event.get("timings") or {}
                    yield Chunk(text or "", usage.get("completion_tokens"), usage.get("prompt_tokens"),
                                timings.get("predicted_per_second"))
            raise BackendError("Backend stream ended before the completion marker")
        except httpx.TimeoutException as exc:
            raise TimeoutError("Backend timeout") from exc
        except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError) as exc:
            raise BackendError("Invalid or unavailable llama-server response") from exc

    async def close(self) -> None:
        await self.client.aclose()
