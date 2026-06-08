import sys
from PyQt6.QtCore import QObject, pyqtSignal


class StreamRedirector(QObject):
    """File-like object that forwards writes to a Qt signal."""

    text_written = pyqtSignal(str)

    def write(self, text: str) -> None:
        if text:
            self.text_written.emit(text)

    def flush(self) -> None:
        pass

    def fileno(self) -> int:
        raise OSError("StreamRedirector has no file descriptor")


class StreamContext:
    """Context manager: redirect sys.stdout and sys.stderr to a StreamRedirector."""

    def __init__(self, redirector: StreamRedirector) -> None:
        self._redirector = redirector
        self._old_stdout = None
        self._old_stderr = None

    def __enter__(self) -> "StreamContext":
        self._old_stdout = sys.stdout
        self._old_stderr = sys.stderr
        sys.stdout = self._redirector
        sys.stderr = self._redirector
        return self

    def __exit__(self, *_) -> None:
        sys.stdout = self._old_stdout
        sys.stderr = self._old_stderr
