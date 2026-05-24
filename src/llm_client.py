"""
LLM client wrapper: includes retry mechanism, rate limiting, and token statistics
"""
import time
import logging
import threading
import inspect
from typing import List, Dict, Optional
from openai import OpenAI
from openai.resources.chat.completions import Completions
from collections import defaultdict, deque
import config

try:
    import tiktoken
except Exception:  # pragma: no cover - optional dependency
    tiktoken = None

logger = logging.getLogger(__name__)

_CHAT_COMPLETIONS_CREATE_SIGNATURE = inspect.signature(Completions.create)
_SUPPORTS_REASONING_EFFORT = "reasoning_effort" in _CHAT_COMPLETIONS_CREATE_SIGNATURE.parameters


def estimate_tokens(text: str, model: Optional[str] = None) -> int:
    if not text:
        return 0
    if tiktoken is not None:
        try:
            encoding = tiktoken.encoding_for_model(model) if model else tiktoken.get_encoding("cl100k_base")
        except Exception:
            encoding = tiktoken.get_encoding("cl100k_base")
        return len(encoding.encode(text))
    # Fallback: rough heuristic (about 4 chars per token)
    return max(1, int(len(text) / 4))


def estimate_sections(sections: Dict[str, str], model: Optional[str] = None) -> Dict[str, int]:
    return {name: estimate_tokens(text, model=model) for name, text in sections.items()}


class LLMClient:
    """
    LLM client that wraps API calls, retry logic, rate limiting, and token statistics.
    Thread-safe for concurrent usage.
    """
    
    def __init__(self):
        self.client = OpenAI(
            api_key=config.LLM_API_KEY,
            base_url=config.LLM_BASE_URL
        )
        
        # Thread lock
        self._lock = threading.Lock()

        # Token statistics (grouped by agent)
        self.token_stats = defaultdict(lambda: {
            'prompt_tokens': 0,
            'completion_tokens': 0,
            'total_tokens': 0,
            'call_count': 0
        })

        # Rate limiting: sliding window records requests from the past minute
        self.request_times = deque()  # Timestamp of each request
        self.token_usage_per_minute = deque()  # (timestamp, token_count) for each request
        
    def _rate_limit_check(self, estimated_tokens=500):
        """
        Check rate limits and wait if necessary.
        Uses lock to ensure accurate counting under multi-threading.
        """
        while True:
            with self._lock:
                current_time = time.time()

                # Clean records older than one minute
                while self.request_times and current_time - self.request_times[0] > 60:
                    self.request_times.popleft()

                while self.token_usage_per_minute and current_time - self.token_usage_per_minute[0][0] > 60:
                    self.token_usage_per_minute.popleft()

                # Check RPM (Requests Per Minute)
                if len(self.request_times) >= config.RPM_LIMIT:
                    sleep_time = 60 - (current_time - self.request_times[0])
                    if sleep_time > 0:
                        logger.warning(f"RPM limit reached, sleeping {sleep_time:.2f}s")
                        # Release lock and wait
                        goto_sleep = True
                    else:
                        goto_sleep = False
                else:
                    # Check TPM (Tokens Per Minute)
                    recent_tokens = sum(tokens for _, tokens in self.token_usage_per_minute)
                    if recent_tokens + estimated_tokens > config.TPM_LIMIT:
                        if self.token_usage_per_minute:
                            sleep_time = 60 - (current_time - self.token_usage_per_minute[0][0])
                        else:
                            sleep_time = 1.0

                        if sleep_time > 0:
                            logger.warning(f"TPM limit reached, sleeping {sleep_time:.2f}s")
                            goto_sleep = True
                        else:
                            goto_sleep = False
                    else:
                        # Passed check
                        return

            if goto_sleep:
                time.sleep(max(0.1, sleep_time))
    
    def _exponential_backoff_retry(self, func, max_retries=None):
        """
        Exponential backoff retry strategy
        """
        if max_retries is None:
            max_retries = config.MAX_RETRIES
            
        for attempt in range(max_retries):
            try:
                return func()
            except Exception as e:
                if attempt == max_retries - 1:
                    logger.error(f"Max retries ({max_retries}) reached. Error: {e}")
                    raise

                wait_time = 2 ** attempt  # 1s, 2s, 4s, 8s, 16s
                logger.warning(f"API call failed (attempt {attempt + 1}/{max_retries}), retrying in {wait_time}s. Error: {e}")
                time.sleep(wait_time)

    def _build_chat_completion_kwargs(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int,
        temperature: float,
        stream: bool,
        json_mode: bool,
    ) -> Dict:
        kwargs = dict(
            model=config.LLM_MODEL,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            stream=stream,
        )

        effective_json_mode = json_mode and not getattr(config, "LLM_DISABLE_JSON_MODE", False)
        if effective_json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        extra_body = {}

        # qwen3 series requires disabling thinking for non-streaming calls, otherwise returns 400
        if getattr(config, "LLM_DISABLE_THINKING", False) and not stream:
            extra_body["enable_thinking"] = False

        # GPT-5.1 supports explicitly disabling reasoning, behavior closest to qwen-plus non-thinking mode
        if config.LLM_MODEL.startswith("gpt-5.1"):
            if _SUPPORTS_REASONING_EFFORT:
                kwargs["reasoning_effort"] = "none"
            else:
                extra_body["reasoning_effort"] = "none"

        if extra_body:
            kwargs["extra_body"] = extra_body

        return kwargs
    
    def call_llm(
        self,
        messages: List[Dict[str, str]],
        agent_name: str = "unknown",
        max_tokens: int = None,
        temperature: float = None,
        stream: bool = False,
        json_mode: bool = False
    ) -> Dict:
        """
        Unified interface for calling LLM.

        Args:
            messages: List of messages, format [{"role": "user", "content": "..."}]
            agent_name: Name of the agent calling LLM, used for token statistics
            max_tokens: Maximum number of tokens to generate
            temperature: Temperature parameter
            stream: Whether to use streaming output
            json_mode: Whether to request JSON format response

        Returns:
            Dict: {
                "content": Generated content,
                "usage": {
                    "prompt_tokens": int,
                    "completion_tokens": int,
                    "total_tokens": int
                }
            }
        """
        if max_tokens is None:
            max_tokens = config.DEFAULT_MAX_TOKENS
        if temperature is None:
            temperature = config.DEFAULT_TEMPERATURE

        # Rate limiting check
        self._rate_limit_check(estimated_tokens=max_tokens)

        # Define actual calling function
        def _call():
            kwargs = self._build_chat_completion_kwargs(
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                stream=stream,
                json_mode=json_mode,
            )
            effective_json_mode = "response_format" in kwargs
            response = self.client.chat.completions.create(**kwargs)

            usage = {
                'prompt_tokens': 0,
                'completion_tokens': 0,
                'total_tokens': 0
            }

            if stream:
                # Streaming mode: concatenate all chunks
                full_content = ""
                for chunk in response:
                    delta = chunk.choices[0].delta
                    if hasattr(delta, "content") and delta.content:
                        full_content += delta.content
                # Note: token usage statistics may be inaccurate in streaming mode, using estimation here
                usage['total_tokens'] = max_tokens  # Conservative estimate
            else:
                msg = response.choices[0].message
                full_content = msg.content or ""
                # Note: For reasoning models, reasoning_content is the thinking process (not the final answer), cannot be used as content
                if not full_content:
                    finish_reason = getattr(response.choices[0], "finish_reason", None)
                    logger.error(
                        f"[{agent_name}] LLM returned empty content. finish_reason={finish_reason}, "
                        f"model={config.LLM_MODEL}, max_tokens={max_tokens}, json_mode={effective_json_mode}"
                    )
                if hasattr(response, 'usage') and response.usage:
                    usage['prompt_tokens'] = response.usage.prompt_tokens
                    usage['completion_tokens'] = response.usage.completion_tokens
                    usage['total_tokens'] = response.usage.total_tokens
                else:
                    usage['total_tokens'] = max_tokens

            # Record token statistics
            current_time = time.time()
            with self._lock:
                self.request_times.append(current_time)
                self.token_usage_per_minute.append((current_time, usage['total_tokens']))

                # Group statistics by agent
                self.token_stats[agent_name]['prompt_tokens'] += usage['prompt_tokens']
                self.token_stats[agent_name]['completion_tokens'] += usage['completion_tokens']
                self.token_stats[agent_name]['total_tokens'] += usage['total_tokens']
                self.token_stats[agent_name]['call_count'] += 1

            return {"content": full_content, "usage": usage}

        # Call with retry mechanism
        return self._exponential_backoff_retry(_call)
    
    def get_token_stats(self) -> Dict:
        """
        Get token statistics information
        """
        return dict(self.token_stats)

    def reset_token_stats(self):
        """
        Reset token statistics
        """
        self.token_stats.clear()


# Global singleton
_llm_client_instance = None

def get_llm_client() -> LLMClient:
    """
    Get the global LLM client singleton
    """
    global _llm_client_instance
    if _llm_client_instance is None:
        _llm_client_instance = LLMClient()
    return _llm_client_instance
