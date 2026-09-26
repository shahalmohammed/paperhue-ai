"""
Application errors.

Every error carries a safe `public_message` that can be shown to customers
and an HTTP `status_code`. Technical details stay in the exception text (logs only).
"""


class AppError(Exception):
    status_code = 500
    code = "INTERNAL_ERROR"
    public_message = "Something went wrong. Please try again."

    def __init__(self, detail: str = "", public_message: str | None = None) -> None:
        super().__init__(detail or self.public_message)
        if public_message:
            self.public_message = public_message


class ValidationError(AppError):
    status_code = 400
    code = "VALIDATION_ERROR"
    public_message = "Please type a question."


class RateLimitError(AppError):
    status_code = 429
    code = "RATE_LIMITED"
    public_message = "You're sending messages too quickly. Please wait a moment."


class LLMUnavailableError(AppError):
    status_code = 503
    code = "LLM_UNAVAILABLE"
    public_message = "The assistant is offline right now. Please try again later."


class LLMResponseError(AppError):
    status_code = 502
    code = "LLM_BAD_RESPONSE"
    public_message = "The assistant is busy right now. Please try again later."


class KnowledgeUnavailableError(AppError):
    status_code = 503
    code = "KNOWLEDGE_UNAVAILABLE"
    public_message = "The assistant is starting up. Please try again in a minute."


def to_app_error(error: Exception) -> AppError:
    return error if isinstance(error, AppError) else AppError(repr(error))
