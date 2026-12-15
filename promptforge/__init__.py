"""promptforge: prompt optimization with a provable eval harness."""

from promptforge.adapters import (
    AnthropicProvider,
    HTTPJSONProvider,
    HTTPRequest,
    HTTPResponse,
    OllamaProvider,
    OpenAICompatibleProvider,
    ProviderRequestError,
    UnknownProviderError,
    provider_from_config,
    urllib_transport,
)
from promptforge.golden import GoldenExample, GoldenSet
from promptforge.harness import EvalHarness, EvalReport, ExampleResult
from promptforge.mutation import (
    MutationError,
    crossover,
    reorder_clauses,
    reword_instruction,
    swap_few_shot_example,
)
from promptforge.optimizer import (
    Candidate,
    LineageLog,
    OptimizationResult,
    optimize,
)
from promptforge.prompt_spec import FewShotExample, PromptSpec
from promptforge.provider import (
    FakeLLMProvider,
    LLMProvider,
    UnscriptedPromptError,
    echo_fallback,
)
from promptforge.report import (
    OptimizationReport,
    best_score_by_generation,
    build_report,
    render_optimization_curve_svg,
    render_prompt_diff,
)
from promptforge.scoring import (
    ScoringFunction,
    contains,
    exact_match,
    normalized_exact_match,
    token_overlap,
)
from promptforge.template import MissingVariableError, PromptTemplate

__all__ = [
    "AnthropicProvider",
    "HTTPJSONProvider",
    "HTTPRequest",
    "HTTPResponse",
    "OllamaProvider",
    "OpenAICompatibleProvider",
    "ProviderRequestError",
    "UnknownProviderError",
    "provider_from_config",
    "urllib_transport",
    "GoldenExample",
    "GoldenSet",
    "EvalHarness",
    "EvalReport",
    "ExampleResult",
    "FewShotExample",
    "PromptSpec",
    "MutationError",
    "crossover",
    "reorder_clauses",
    "reword_instruction",
    "swap_few_shot_example",
    "Candidate",
    "LineageLog",
    "OptimizationResult",
    "optimize",
    "FakeLLMProvider",
    "LLMProvider",
    "UnscriptedPromptError",
    "echo_fallback",
    "OptimizationReport",
    "best_score_by_generation",
    "build_report",
    "render_optimization_curve_svg",
    "render_prompt_diff",
    "ScoringFunction",
    "contains",
    "exact_match",
    "normalized_exact_match",
    "token_overlap",
    "MissingVariableError",
    "PromptTemplate",
]
