"""Progress and message reporting without UI dependencies.

Computation code receives optional callbacks; the UI (Streamlit pages)
passes its own widgets, the CLI and the batch use the defaults (tqdm bar
and ``print``).
"""

from collections.abc import Callable

from tqdm import tqdm

#: Receives the completed fraction, from 0.0 to 1.0
ProgressCallback = Callable[[float], None]
#: Receives a message for the user (warnings, phases of the computation)
MessageCallback = Callable[[str], None]


def print_message(text: str) -> None:
    """Default ``MessageCallback``: write to standard output."""
    print(text)


def progress_updater(
    total: int, progress_callback: ProgressCallback | None = None
) -> Callable[[int], None]:
    """tqdm bar plus an optional callback; returns an ``update(n=1)`` callable.

    The callback is called about every 1% of ``total`` and at the end (at
    once with 1.0 when ``total`` is 0).
    """
    pbar_obj = tqdm(total=total)
    every = max(1, total // 100)
    if total == 0 and progress_callback is not None:
        #: Nothing to do: report completion right away
        progress_callback(1.0)

    def update(n: int = 1) -> None:
        pbar_obj.update(n)
        if progress_callback is not None and (
            pbar_obj.n % every == 0 or pbar_obj.n >= total
        ):
            progress_callback(min(pbar_obj.n / total, 1.0) if total else 1.0)
        if pbar_obj.n >= total:
            pbar_obj.close()

    return update
