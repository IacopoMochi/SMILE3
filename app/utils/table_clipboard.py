from PyQt6.QtCore import QEvent, QObject
from PyQt6.QtGui import QKeySequence
from PyQt6.QtWidgets import QApplication, QTableWidget


class TableCopyFilter(QObject):
    """Event filter that copies the selected QTableWidget cells to the clipboard on Ctrl+C."""

    def eventFilter(self, table: QTableWidget, event: QEvent) -> bool:
        if event.type() == QEvent.Type.KeyPress and event.matches(QKeySequence.StandardKey.Copy):
            self.copy_selection(table)
            return True
        return False

    @staticmethod
    def copy_selection(table: QTableWidget) -> None:
        selected_ranges = table.selectedRanges()
        if not selected_ranges:
            return

        selected_range = selected_ranges[0]
        lines = []
        for row in range(selected_range.topRow(), selected_range.bottomRow() + 1):
            cells = []
            for column in range(selected_range.leftColumn(), selected_range.rightColumn() + 1):
                item = table.item(row, column)
                cells.append(item.text() if item is not None else "")
            lines.append("\t".join(cells))

        QApplication.clipboard().setText("\n".join(lines))


def enable_copy_to_clipboard(table: QTableWidget) -> TableCopyFilter:
    """Allows selected cells of a QTableWidget to be copied to the clipboard with Ctrl+C."""

    copy_filter = TableCopyFilter(table)
    table.installEventFilter(copy_filter)
    return copy_filter