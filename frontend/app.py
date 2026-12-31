"""Starts the desktop app. From the repo root: python -m frontend.app"""
import sys

from PySide6.QtWidgets import QApplication

from frontend.main_window import MainWindow
from src.backend import Backend


def main():
    app = QApplication(sys.argv)
    window = MainWindow(Backend())
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
