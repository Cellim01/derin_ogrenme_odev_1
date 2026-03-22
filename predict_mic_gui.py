# -*- coding: utf-8 -*-
"""
predict_mic_gui.py - Mikrofondan tahmin icin gelistirilmis arayuz.

Kullanim:
    python predict_mic_gui.py
"""

import sys
from datetime import datetime

from PyQt6.QtCore import QThread, QTimer, Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

import config
from predict_mic import predict_from_microphone


class PredictWorker(QThread):
    """Mikrofon tahminini UI'yi kilitlemeden arka planda calistirir."""

    status = pyqtSignal(str)
    finished_ok = pyqtSignal(int, float, float)
    finished_error = pyqtSignal(str)

    def run(self):
        try:
            prediction, score, threshold = predict_from_microphone(
                status_callback=self.status.emit,
                raise_errors=True,
                return_details=True,
            )
            self.finished_ok.emit(int(prediction), float(score), float(threshold))
        except Exception as e:
            self.finished_error.emit(str(e))


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Hey Pakize - Mikrofon Tahmini")
        self.resize(760, 560)

        self.worker = None
        self.countdown_seconds = 3
        self.countdown_value = self.countdown_seconds

        self.countdown_timer = QTimer(self)
        self.countdown_timer.timeout.connect(self._on_countdown_tick)

        self._build_ui()
        self._apply_styles()

    def _build_ui(self):
        top_title = QLabel("Hey Pakize - Canli Mikrofon Tahmini")
        top_title.setObjectName("titleLabel")

        self.info_label = QLabel(
            "Kullanim adimlari:\n"
            "1) Butona basin\n"
            f"2) {self.countdown_seconds} saniye hazirlik suresinde konum alin\n"
            "3) Kayit sirasinda net bir sekilde 'Hey Pakize' deyin"
        )
        self.info_label.setObjectName("infoLabel")

        status_frame = QFrame()
        status_frame.setObjectName("statusFrame")
        status_layout = QVBoxLayout()

        self.status_label = QLabel("Durum: Hazir")
        self.status_label.setObjectName("statusLabel")

        self.result_label = QLabel("Sonuc bekleniyor")
        self.result_label.setObjectName("resultNeutral")
        self.result_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.hide()

        status_layout.addWidget(self.status_label)
        status_layout.addWidget(self.result_label)
        status_layout.addWidget(self.progress)
        status_frame.setLayout(status_layout)

        button_row = QHBoxLayout()

        self.record_button = QPushButton("Kayda Hazirlan ve Baslat")
        self.record_button.clicked.connect(self.start_preparation)

        self.clear_log_button = QPushButton("Gunlugu Temizle")
        self.clear_log_button.clicked.connect(self.clear_log)

        button_row.addWidget(self.record_button)
        button_row.addWidget(self.clear_log_button)

        self.log_box = QTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setPlaceholderText("Kayit ve tahmin adimlari burada zaman damgasi ile gorunur...")

        layout = QVBoxLayout()
        layout.addWidget(top_title)
        layout.addWidget(self.info_label)
        layout.addWidget(status_frame)
        layout.addLayout(button_row)
        layout.addWidget(self.log_box)

        container = QWidget()
        container.setLayout(layout)
        self.setCentralWidget(container)

        self.append_log("Uygulama baslatildi. Hazir durumda.")

    def _apply_styles(self):
        self.setStyleSheet(
            """
            QMainWindow {
                background: #f5f7fb;
            }
            QLabel#titleLabel {
                font-size: 24px;
                font-weight: 700;
                color: #1b2a41;
                margin-bottom: 8px;
            }
            QLabel#infoLabel {
                font-size: 14px;
                color: #2b3a55;
                background: #ffffff;
                border: 1px solid #dce3ef;
                border-radius: 10px;
                padding: 12px;
            }
            QFrame#statusFrame {
                background: #ffffff;
                border: 1px solid #dce3ef;
                border-radius: 10px;
                padding: 10px;
            }
            QLabel#statusLabel {
                font-size: 15px;
                color: #374a67;
                margin-bottom: 6px;
            }
            QLabel#resultNeutral {
                font-size: 26px;
                font-weight: 700;
                color: #2b3a55;
                background: #eef3fb;
                border-radius: 8px;
                padding: 12px;
            }
            QLabel#resultSuccess {
                font-size: 26px;
                font-weight: 700;
                color: #0d5e2a;
                background: #e6f6ea;
                border-radius: 8px;
                padding: 12px;
            }
            QLabel#resultError {
                font-size: 26px;
                font-weight: 700;
                color: #7a1e1e;
                background: #fdeced;
                border-radius: 8px;
                padding: 12px;
            }
            QPushButton {
                min-height: 40px;
                font-size: 14px;
                font-weight: 600;
                border-radius: 8px;
                border: 1px solid #9db1d1;
                background: #dbe8ff;
                color: #1b2a41;
                padding: 6px 12px;
            }
            QPushButton:hover {
                background: #c8dcff;
            }
            QPushButton:disabled {
                background: #e8edf5;
                color: #8a99b3;
                border: 1px solid #cfd7e5;
            }
            QTextEdit {
                background: #ffffff;
                border: 1px solid #dce3ef;
                border-radius: 8px;
                font-size: 13px;
            }
            QProgressBar {
                border: 1px solid #c9d4e7;
                border-radius: 6px;
                background: #f3f6fb;
                min-height: 14px;
            }
            QProgressBar::chunk {
                background-color: #4d79c7;
                border-radius: 6px;
            }
            """
        )

    def append_log(self, message: str):
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.log_box.append(f"[{timestamp}] {message}")

    def clear_log(self):
        self.log_box.clear()
        self.append_log("Gunluk temizlendi.")

    def _refresh_result_style(self):
        self.result_label.style().unpolish(self.result_label)
        self.result_label.style().polish(self.result_label)

    def _set_result_neutral(self, text: str):
        self.result_label.setText(text)
        self.result_label.setObjectName("resultNeutral")
        self._refresh_result_style()

    def _set_result_success(self, text: str):
        self.result_label.setText(text)
        self.result_label.setObjectName("resultSuccess")
        self._refresh_result_style()

    def _set_result_error(self, text: str):
        self.result_label.setText(text)
        self.result_label.setObjectName("resultError")
        self._refresh_result_style()

    def start_preparation(self):
        self.record_button.setEnabled(False)
        self.clear_log_button.setEnabled(False)

        self.countdown_value = self.countdown_seconds
        self.status_label.setText(f"Durum: Hazirlik ({self.countdown_value})")
        self._set_result_neutral("Hazirlaniyor...")
        self.append_log("Kayit istegi alindi. Hazirlik geri sayimi basladi.")

        self.countdown_timer.start(1000)

    def _on_countdown_tick(self):
        self.countdown_value -= 1

        if self.countdown_value > 0:
            self.status_label.setText(f"Durum: Hazirlik ({self.countdown_value})")
            return

        self.countdown_timer.stop()
        self.start_prediction()

    def start_prediction(self):
        self.status_label.setText(f"Durum: Kayit aliniyor ({config.DURATION:.1f} sn)")
        self._set_result_neutral("Kayit aliniyor...")
        self.append_log("Hazirlik tamamlandi. Mikrofon kaydi baslatiliyor.")

        self.progress.setRange(0, 0)
        self.progress.show()

        self.worker = PredictWorker()
        self.worker.status.connect(self.append_log)
        self.worker.finished_ok.connect(self.on_prediction_finished)
        self.worker.finished_error.connect(self.on_prediction_error)
        self.worker.start()

    def on_prediction_finished(self, prediction: int, score: float, threshold: float):
        self.progress.hide()

        if prediction == 1:
            self._set_result_success("Hey Pakize algilandi")
        else:
            self._set_result_error("Algilanmadi")

        self.status_label.setText("Durum: Tahmin tamamlandi")
        self.append_log(f"Karar skoru: {score:.4f} (Esik: {threshold})")
        self.append_log("Sistem yeni kayit icin hazir.")

        self.record_button.setEnabled(True)
        self.clear_log_button.setEnabled(True)

    def on_prediction_error(self, error_message: str):
        self.progress.hide()

        self._set_result_error("Hata")
        self.status_label.setText("Durum: Hata olustu")
        self.append_log(f"HATA: {error_message}")

        self.record_button.setEnabled(True)
        self.clear_log_button.setEnabled(True)


def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
