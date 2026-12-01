class ConfigurationError(RuntimeError):
    """Raised when a required service credential is missing."""


def friendly_error_message(error: Exception) -> str:
    status_code = getattr(error, "status_code", None)
    if status_code is None:
        response = getattr(error, "response", None)
        status_code = getattr(response, "status_code", None)

    if status_code == 429:
        return (
            "The research service is taking a short breather (rate limit reached). "
            "Please wait a minute and try again. If it keeps happening, check your "
            "Groq or Tavily free-tier limits."
        )
    if status_code in (401, 403):
        return (
            "One of the service keys needs attention. Please check that your Groq "
            "and Tavily API keys are valid and have access."
        )
    if "timeout" in type(error).__name__.lower():
        return (
            "That took longer than expected, so I couldn't finish this request. "
            "Please try again in a moment."
        )

    return (
        "I couldn't finish this request just now. Please try again in a moment. "
        "If it keeps happening, check that your Groq and Tavily services are available."
    )
