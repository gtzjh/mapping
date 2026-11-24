from collections.abc import Awaitable, Callable
from typing import ParamSpec, TypedDict

from tenacity import RetryCallState
from tenacity import RetryError
from tenacity.asyncio.retry import RetryBaseT as AsyncRetryBaseT
from tenacity.retry import RetryBaseT
from tenacity.stop import StopBaseT
from tenacity.wait import WaitBaseT
import typing_extensions

_P = ParamSpec("_P")
GBIFRetryOptions = TypedDict(
    "GBIFRetryOptions",
    {
        "sleep": Callable[[int | float], Awaitable[None] | None],
        "stop": StopBaseT | Callable[[RetryCallState], Awaitable[bool]],
        "wait": WaitBaseT
        | Callable[[RetryCallState], Awaitable[float]]
        | None,
        "retry": RetryBaseT | AsyncRetryBaseT,
        "before": Callable[[RetryCallState], Awaitable[None] | None] | None,
        "after": Callable[[RetryCallState], Awaitable[None] | None] | None,
        "before_sleep": Callable[[RetryCallState], Awaitable[None] | None]
        | None,
        "reraise": bool,
        "retry_error_cls": type[RetryError],
        "retry_error_callback": Callable[[RetryCallState], object] | None,
    },
    total=False,
)

# With mutable options, a retry-error callback can return any object.
# An asynchronous sleep can also change a sync call into an awaitable.
def retry(
    **options: typing_extensions.Unpack[GBIFRetryOptions],
) -> Callable[[Callable[_P, object]], Callable[_P, object]]: ...
