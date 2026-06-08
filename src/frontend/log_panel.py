from PyQt6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QTextEdit, QPushButton, QLabel
from PyQt6.QtGui import QFont, QTextCursor, QColor
from PyQt6.QtCore import Qt


_STYLE = """
QTextEdit {
    background-color: #1a1a1f;
    color: #d0d0d0;
    border: none;
    selection-background-color: #264f78;
}
QScrollBar:vertical {
    background: #2a2a2f;
    width: 8px;
    border: none;
}
QScrollBar::handle:vertical {
    background: #555;
    border-radius: 4px;
    min-height: 20px;
}
"""


class LogPanel(QWidget):
    """Terminal-style log / output panel."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # Header bar
        header = QWidget()
        header.setFixedHeight(26)
        header.setStyleSheet("background: #252530;")
        hbox = QHBoxLayout(header)
        hbox.setContentsMargins(8, 2, 4, 2)
        hbox.setSpacing(4)

        title = QLabel("Output Log")
        title.setStyleSheet("color: #888; font-size: 11px;")
        hbox.addWidget(title)
        hbox.addStretch()

        clear_btn = QPushButton("Clear")
        clear_btn.setFixedSize(50, 18)
        clear_btn.setStyleSheet(
            "QPushButton { background: #3a3a48; color: #aaa; border: none; "
            "border-radius: 3px; font-size: 10px; }"
            "QPushButton:hover { background: #4a4a58; }"
            "QPushButton:pressed { background: #2a2a38; }"
        )
        clear_btn.clicked.connect(self.clear)
        hbox.addWidget(clear_btn)

        layout.addWidget(header)

        self._edit = QTextEdit()
        self._edit.setReadOnly(True)
        self._edit.setFont(QFont("Consolas", 9))
        self._edit.setStyleSheet(_STYLE)
        self._edit.setLineWrapMode(QTextEdit.LineWrapMode.NoWrap)
        layout.addWidget(self._edit)

    def append(self, text: str) -> None:
        """Append text and auto-scroll to bottom."""
        cursor = self._edit.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        cursor.insertText(text)
        self._edit.setTextCursor(cursor)
        self._edit.ensureCursorVisible()

    def append_html(self, html: str) -> None:
        self._edit.append(html)
        self._edit.ensureCursorVisible()

    def clear(self) -> None:
        self._edit.clear()
