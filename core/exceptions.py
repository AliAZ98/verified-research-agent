"""Exceptions used across the project.

Tools raise these for expected problems (a provider is down, a key is missing, a path is not allowed). The tool
wrapper in core/tool_registry.py turns them into a short, readable observation for the agent, so the agent can try
another tool instead of crashing. Unexpected exceptions are reported the same way, with their type name.
"""


class AgentEnvError(Exception):
    """Base class for all errors raised by this project."""


class ConfigError(AgentEnvError):
    """A configuration file is missing or contains an invalid value."""


class ToolError(AgentEnvError):
    """A tool could not do its job. The message is shown to the agent."""

    retryable = False


class MissingCredentialsError(ToolError):
    """A tool needs an API key or OAuth token that is not configured."""


class MissingDependencyError(ToolError):
    """A tool needs an optional Python package or program that is not installed."""


class ProviderUnavailableError(ToolError):
    """A remote service did not answer, answered with a server error, or timed out."""

    retryable = True


class RateLimitError(ProviderUnavailableError):
    """A remote service refused the request because too many were sent (HTTP 429)."""


class InvalidResponseError(ToolError):
    """A remote service answered, but not in the expected format."""


class EmptyResultError(ToolError):
    """The request worked but found nothing."""


class PermissionDeniedError(AgentEnvError):
    """A tool tried to do something the permission policy forbids (a path, a write, a disabled tool)."""


class ConfirmationRequired(AgentEnvError):
    """A tool call needs a person's approval first. Raised only inside the confirmation flow."""
