"""One place for every Claude call.

Callers always have an offline fallback: `parse` returns None when no model is
configured or a call fails, and the reason is kept in `last_error` so the UI can
say so instead of quietly showing weaker results."""
import logging

import anthropic
from pydantic import BaseModel, ValidationError

from app.config import get_settings

log = logging.getLogger(__name__)


class LLM:
    def __init__(self) -> None:
        self._client: anthropic.Anthropic | None = None
        self.last_error: str | None = None

    @property
    def enabled(self) -> bool:
        s = get_settings()
        return s.llm_mode == "claude" or (s.llm_mode == "auto" and bool(s.anthropic_api_key))

    @property
    def client(self) -> anthropic.Anthropic:
        if self._client is None:
            # With no key the SDK looks for other credentials, such as `ant auth login`.
            self._client = anthropic.Anthropic(api_key=get_settings().anthropic_api_key or None, timeout=90)
        return self._client

    def parse[T: BaseModel](self, system: str, user: str, schema: type[T], effort: str = "low") -> T | None:
        """Asks for an answer in the shape of `schema`. None if it is unavailable."""
        if not self.enabled:
            return None
        try:
            response = self.client.beta.messages.parse(
                model=get_settings().llm_model,
                max_tokens=16000,
                system=system,
                messages=[{"role": "user", "content": user}],
                output_config={"effort": effort},
                output_format=schema,
                # If a safety classifier declines, retry on a fallback model.
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
        except anthropic.AuthenticationError:
            return self._fail("Claude rejected the API key")
        except anthropic.RateLimitError:
            return self._fail("Claude rate limit reached")
        except anthropic.APIStatusError as e:
            return self._fail(f"Claude API error {e.status_code}")
        except anthropic.APIConnectionError:
            return self._fail("Could not reach the Claude API")
        except (anthropic.AnthropicError, ValidationError, ValueError, TypeError) as e:
            # TypeError: the SDK found no credentials at all
            return self._fail(f"Unusable Claude response ({type(e).__name__})")
        if response.stop_reason != "end_turn" or response.parsed_output is None:
            return self._fail(f"No usable answer from Claude ({response.stop_reason})")
        self.last_error = None
        return response.parsed_output

    def _fail(self, message: str) -> None:
        log.warning("%s; using the offline fallback", message)
        self.last_error = message
        return None


llm = LLM()
