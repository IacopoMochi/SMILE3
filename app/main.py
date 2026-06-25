import sys
import os

# On macOS, DISPLAY (set by XQuartz) confuses Qt's plugin loader — remove it
if sys.platform == "darwin":
    os.environ.pop("DISPLAY", None)

from PyQt6 import QtWidgets

from app.controllers.main_window_controller import MainWindow


def main():
    app = QtWidgets.QApplication(sys.argv)
    window = MainWindow()
    window.show()
    app.exit(app.exec())


if __name__ == '__main__':
    main()
