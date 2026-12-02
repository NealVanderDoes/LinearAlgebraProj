"""
Tyler Bass field goal viewer (PySide6).

Loads every Tyler Bass field goal attempt from the nflverse play-by-play CSV
files caches them in bass_kicks.csv, and shows them in a sortable, filterable table.
"""

import os
import sys

import pandas as pd
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QBrush, QColor, QStandardItem, QStandardItemModel
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QHBoxLayout, QHeaderView, QLabel,
    QMainWindow, QMessageBox, QPushButton, QSpinBox, QTableView, QVBoxLayout,
    QWidget,
)

# ---------------------------------------------------------------- settings
SEASONS = [2023]   # add 2026 once its file is published
KICKER_NAME = "T.Bass"
CACHE_FILE = "bass_kicks.csv"
URL = "https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{}.csv.gz"

COLUMNS = [
    "season", "week", "game_date", "posteam", "defteam", "qtr", "time",
    "score_differential", "kick_distance", "field_goal_result",
    "wind", "temp", "roof", "kicker_player_name", "play_type",
]

# column in data -> header shown in the table
DISPLAY = {
    "season": "Season",
    "week": "Week",
    "game_date": "Date",
    "defteam": "Opponent",
    "qtr": "Qtr",
    "time": "Clock",
    "score_differential": "Score diff",
    "kick_distance": "Distance (yd)",
    "field_goal_result": "Result",
    "wind": "Wind (mph)",
    "temp": "Temp (°F)",
    "roof": "Roof",
}


# ------------------------------------------------------------ data loading
def download_bass_kicks(progress=print):
    frames = []
    for year in SEASONS:
        progress(f"Downloading {year} play-by-play…")
        try:
            df = pd.read_csv(URL.format(year), usecols=COLUMNS, low_memory=False)
        except Exception as e:  # e.g. a season not published yet
            progress(f"Skipped {year}: {e}")
            continue
        df = df[(df.play_type == "field_goal") & (df.kicker_player_name == KICKER_NAME)]
        frames.append(df)
    if not frames:
        raise RuntimeError("No seasons could be downloaded.")
    kicks = pd.concat(frames, ignore_index=True)
    kicks.to_csv(CACHE_FILE, index=False)
    return kicks


class Loader(QThread):
    """Downloads in the background so the window doesn't freeze."""
    status = Signal(str)
    done = Signal(object)
    failed = Signal(str)

    def run(self):
        try:
            self.done.emit(download_bass_kicks(self.status.emit))
        except Exception as e:
            self.failed.emit(str(e))


# ------------------------------------------------------------------ window
class BassWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Tyler Bass field goals")
        self.resize(1050, 650)
        self.data = pd.DataFrame()
        self.loader = None

        # filter controls
        self.season_box = QComboBox()
        self.result_box = QComboBox()
        self.result_box.addItems(["All", "made", "missed", "blocked"])
        self.min_dist = QSpinBox(); self.min_dist.setRange(0, 80); self.min_dist.setValue(0)
        self.max_dist = QSpinBox(); self.max_dist.setRange(0, 80); self.max_dist.setValue(80)
        self.outdoor_only = QCheckBox("Outdoor / open roof only")
        self.reload_btn = QPushButton("Re-download data")

        filters = QHBoxLayout()
        for label, widget in [("Season:", self.season_box), ("Result:", self.result_box),
                              ("Min yd:", self.min_dist), ("Max yd:", self.max_dist)]:
            filters.addWidget(QLabel(label))
            filters.addWidget(widget)
        filters.addWidget(self.outdoor_only)
        filters.addStretch()
        filters.addWidget(self.reload_btn)

        # summary + table
        self.summary = QLabel("Loading…")
        self.summary.setStyleSheet("font-size: 14px; padding: 4px 0;")
        self.model = QStandardItemModel()
        self.table = QTableView()
        self.table.setModel(self.model)
        self.table.setSortingEnabled(True)
        self.table.setAlternatingRowColors(True)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.verticalHeader().setVisible(False)

        layout = QVBoxLayout()
        layout.addLayout(filters)
        layout.addWidget(self.summary)
        layout.addWidget(self.table)
        central = QWidget(); central.setLayout(layout)
        self.setCentralWidget(central)

        for w in (self.season_box, self.result_box):
            w.currentTextChanged.connect(self.refresh)
        for w in (self.min_dist, self.max_dist):
            w.valueChanged.connect(self.refresh)
        self.outdoor_only.toggled.connect(self.refresh)
        self.reload_btn.clicked.connect(self.start_download)

        if os.path.exists(CACHE_FILE):
            self.set_data(pd.read_csv(CACHE_FILE))
        else:
            self.start_download()

    # -------------------------------------------------------------- loading
    def start_download(self):
        self.reload_btn.setEnabled(False)
        self.loader = Loader()
        self.loader.status.connect(self.summary.setText)
        self.loader.done.connect(self.set_data)
        self.loader.failed.connect(self.download_failed)
        self.loader.start()

    def download_failed(self, msg):
        self.reload_btn.setEnabled(True)
        self.summary.setText("Download failed.")
        QMessageBox.warning(self, "Download failed", msg)

    def set_data(self, df):
        self.reload_btn.setEnabled(True)
        self.data = df.sort_values(["season", "week"]).reset_index(drop=True)
        self.season_box.blockSignals(True)
        self.season_box.clear()
        self.season_box.addItems(["All"] + [str(s) for s in sorted(self.data.season.unique())])
        self.season_box.blockSignals(False)
        self.refresh()

    # ------------------------------------------------------------ filtering
    def filtered(self):
        df = self.data
        if df.empty:
            return df
        if self.season_box.currentText() not in ("", "All"):
            df = df[df.season == int(self.season_box.currentText())]
        if self.result_box.currentText() != "All":
            df = df[df.field_goal_result == self.result_box.currentText()]
        df = df[(df.kick_distance >= self.min_dist.value()) &
                (df.kick_distance <= self.max_dist.value())]
        if self.outdoor_only.isChecked():
            df = df[df.roof.isin(["outdoors", "open"])]
        return df

    def refresh(self):
        df = self.filtered()
        self.fill_table(df)
        self.update_summary(df)

    def update_summary(self, df):
        if df.empty:
            self.summary.setText("No kicks match these filters.")
            return
        made = (df.field_goal_result == "made").sum()
        total = len(df)
        longest = df.loc[df.field_goal_result == "made", "kick_distance"].max()
        longest_txt = f"{int(longest)} yd" if pd.notna(longest) else "none"
        self.summary.setText(
            f"{made} of {total} made ({made / total:.1%})   ·   "
            f"misses/blocks: {total - made}   ·   longest made: {longest_txt}"
        )

    def fill_table(self, df):
        cols = [c for c in DISPLAY if c in df.columns]
        self.model.clear()
        self.model.setHorizontalHeaderLabels([DISPLAY[c] for c in cols])
        green, red = QBrush(QColor("#2e7d32")), QBrush(QColor("#c62828"))
        for _, row in df.iterrows():
            items = []
            for c in cols:
                value = row[c]
                item = QStandardItem()
                if pd.isna(value):
                    item.setData("—", Qt.ItemDataRole.DisplayRole)
                elif isinstance(value, float) and value.is_integer():
                    item.setData(int(value), Qt.ItemDataRole.DisplayRole)   # numeric -> sorts correctly
                else:
                    item.setData(value.item() if hasattr(value, "item") else value, Qt.ItemDataRole.DisplayRole)
                if c == "field_goal_result":
                    item.setForeground(green if value == "made" else red)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                items.append(item)
            self.model.appendRow(items)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = BassWindow()
    window.show()
    sys.exit(app.exec())