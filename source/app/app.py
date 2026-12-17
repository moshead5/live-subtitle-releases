"""라이브 자막 메이커: 라이브 영상 + 가사 -> 싱크 맞춘 자막 영상."""
import os
import sys

if sys.stdout is None:  # 창 전용 exe에는 콘솔이 없어 출력하는 라이브러리가 죽는다
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")

# Qt보다 먼저 불러와야 한다. 순서가 바뀌면 Windows에서 torch DLL 초기화가 실패할 수 있다.
import torch  # noqa: F401, I001

import base64
import json
import tempfile
import threading
import time
import traceback
from dataclasses import asdict, replace
from pathlib import Path

from PySide6.QtCore import QEvent, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QFont, QFontDatabase, QIcon
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer, QVideoSink
from PySide6.QtWidgets import (QAbstractItemView, QAbstractSpinBox, QApplication, QCheckBox,
                               QColorDialog, QComboBox, QFileDialog, QFrame,
                               QGridLayout, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMainWindow,
                               QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QSpinBox,
                               QScrollBar, QSplitter, QStackedWidget, QTabWidget, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

import numpy as np

import core
import gpu
import ui
import updater
from ui import fmt, parse
from version import VERSION

MODELS = {"빠름 (정확도 낮음)": "small", "보통 (추천)": "large-v3-turbo", "정확 (느림)": "large-v3"}
FORMATS = {"자동": 0, "한 줄씩": 1, "2줄 묶음 (원문+번역)": 2, "3줄 묶음 (원문+발음+번역)": 3}
LANGS = {"한국어": "ko", "영어": "en", "일본어": "ja", "자동": None}
DEVICES = {"GPU 우선 (NVIDIA)": True, "CPU만": False}
VIDEO_EXT = (".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v")
PRESETS = {
    "기본": dict(color="#ffffff", outline_color="#101010", outline=7, box=False, bold=True, soft=False),
    "명조": dict(font="Noto Serif CJK JP", color="#ffffff", outline_color="#1c1010", outline=8, box=False,
               bold=True, soft=True),
    "노랑": dict(color="#ffe14d", outline_color="#101010", outline=8, box=False, bold=True, soft=False),
    "상자": dict(color="#ffffff", outline_color="#101010", outline=0, box=True, bold=False, soft=False),
    "얇게": dict(color="#ffffff", outline_color="#303030", outline=3, box=False, bold=False, soft=False),
}
SETTINGS = gpu.ROOT / "settings.json"
AUTOSAVE = gpu.ROOT / "autosave"
KEEP_PROJECTS = 50


class Cancelled(Exception):
    pass


def label(text, name=""):
    w = QLabel(text)
    w.setObjectName(name)
    return w


def panel(layout):
    f = QFrame()
    f.setObjectName("panel")
    f.setLayout(layout)
    layout.setContentsMargins(12, 12, 12, 12)
    return f


class Window(QMainWindow):
    status = Signal(str, object)
    finished = Signal(object, object, object)
    update_found = Signal(object, object, bool)
    peaks_ready = Signal(object, object)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("라이브 자막 메이커")
        self.resize(1320, 880)
        self.setMinimumSize(1080, 760)
        self.setAcceptDrops(True)
        self.video = None
        self.cues, self.undo_stack = [], []
        self.busy = self.cancel = self.filling = False
        self.project = self.last_saved = self.recent_video = None
        self.style_ = core.Style(font=ui.default_font())
        self.dark = True
        self.load_settings()

        self.pages = QStackedWidget()
        self.pages.addWidget(self.build_setup())
        self.pages.addWidget(self.build_editor())
        root = QWidget()
        lay = QVBoxLayout(root)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.addLayout(self.build_top())
        lay.addWidget(self.build_banner())
        lay.addWidget(self.pages, 1)
        lay.addLayout(self.build_status())
        self.setCentralWidget(root)

        self.player = QMediaPlayer(self)
        self.audio = QAudioOutput(self)
        self.player.setAudioOutput(self.audio)
        self.sink = QVideoSink(self)
        self.player.setVideoSink(self.sink)
        self.sink.videoFrameChanged.connect(self.view.set_frame)
        self.player.durationChanged.connect(self.on_duration)
        self.player.playbackStateChanged.connect(self.on_state)
        self.player.errorOccurred.connect(lambda *_: self.player_error())
        self.target, self.target_until, self.resume = None, 0.0, False
        self.scrub_timer = QTimer(self, interval=80, singleShot=True)
        self.scrub_timer.timeout.connect(self.scrub_step)
        self.timer = QTimer(self, interval=33)
        self.timer.timeout.connect(self.tick)
        self.timer.start()

        self.save_timer = QTimer(self, interval=2000)
        self.save_timer.timeout.connect(self.autosave)
        self.save_timer.start()
        self.show_recent()

        self.status.connect(self.set_status)
        self.finished.connect(self.on_finished)
        self.update_found.connect(self.on_update)
        self.peaks_ready.connect(self.on_peaks)
        QApplication.instance().installEventFilter(self)
        self.apply_theme()
        self.sync_style_widgets()
        self.refresh()
        self.set_status("영상을 고르고 가사를 붙여 넣으세요.", 0)

    # ------------------------------------------------ 화면 구성

    def button(self, text, slot, tip="", name=""):
        b = QPushButton(text)
        b.setObjectName(name)
        b.clicked.connect(lambda _=False: slot())
        b.setToolTip(tip)
        b.setFocusPolicy(Qt.TabFocus)
        return b

    def build_top(self):
        row = QHBoxLayout()
        row.addWidget(label("라이브 자막 메이커", "title"))
        self.l_video = label("", "dim")
        row.addWidget(self.l_video, 1)
        self.b_page = self.button("가사 입력으로", self.toggle_page)
        self.b_version = self.button(f"v{VERSION}", lambda: self.check_update(True), "누르면 업데이트를 확인합니다.")
        row.addWidget(self.b_version)
        self.b_theme = self.button("", self.toggle_theme)
        row.addWidget(self.b_page)
        row.addWidget(self.b_theme)
        return row

    def build_banner(self):
        row = QHBoxLayout()
        self.l_update = label("")
        self.l_update.setWordWrap(True)
        self.b_update = self.button("지금 다시 시작", self.apply_update, name="primary")
        row.addWidget(self.l_update, 1)
        row.addWidget(self.b_update)
        row.addWidget(self.button("나중에", lambda: self.banner.hide()))
        self.banner = panel(row)
        self.banner.hide()
        return self.banner

    # ------------------------------------------------ 업데이트

    def check_update(self, manual=False):
        """뒤에서 확인하고, 작은 업데이트는 바로 받아 둔다."""
        self.b_version.setEnabled(False)

        def target():
            try:
                info = updater.check()
                if info and not info["full"]:
                    updater.install_code(info)
                self.update_found.emit(info, None, manual)
            except Exception as e:  # 인터넷이 없어도 프로그램은 그대로 써야 한다
                self.update_found.emit(None, e, manual)
        threading.Thread(target=target, daemon=True).start()

    def on_update(self, info, error, manual):
        self.b_version.setEnabled(True)
        if error:
            if manual:
                QMessageBox.warning(self, "업데이트 확인", f"업데이트를 확인하지 못했습니다.\n{error}")
        elif not info:
            if manual:
                QMessageBox.information(self, "업데이트 확인", f"최신 버전입니다. (v{VERSION})")
        else:
            self.update_info = info
            head = (f"새 버전 v{info['version']}이 있습니다. 부품이 바뀌어 약 400MB를 받아야 합니다." if info["full"]
                    else f"새 버전 v{info['version']}을 받았습니다. 다시 시작하면 적용됩니다.")
            self.l_update.setText(f"{head}\n{str(info.get('notes', ''))[:300]}".strip())
            self.b_update.setText("받아서 설치" if info["full"] else "지금 다시 시작")
            self.banner.show()

    def apply_update(self):
        if self.busy:
            QMessageBox.information(self, "작업 중", "지금 작업이 끝난 뒤 다시 눌러 주세요.")
            return

        def go(_=None):
            self.autosave()
            updater.restart()
            os._exit(0)
        if not self.update_info["full"]:
            go()

        def work():
            try:
                updater.install_exe(self.update_info, lambda p: self.report(f"새 버전 받는 중 {p:.0%}", p * 100))
            except (updater.UpdateError, OSError) as e:
                raise core.AppError(str(e)) from e
        self.start(work, go)

    def build_status(self):
        col = QVBoxLayout()
        self.bar = QProgressBar(textVisible=False)
        row = QHBoxLayout()
        self.l_status = label("", "dim")
        self.b_cancel = self.button("작업 취소", self.request_cancel)
        self.l_saved = label("", "dim")
        row.addWidget(self.l_status, 1)
        row.addWidget(self.l_saved)
        row.addWidget(self.b_cancel)
        col.addWidget(self.bar)
        col.addLayout(row)
        return col

    def build_setup(self):
        left = QVBoxLayout()
        left.addWidget(label("1. 영상", "head"))
        self.b_open = self.button("영상 선택", self.open_video)
        self.l_drop = label("이 창에 영상 파일을 끌어다 놓아도 됩니다.", "dim")
        self.l_drop.setWordWrap(True)
        left.addWidget(self.b_open)
        left.addWidget(self.l_drop)
        left.addSpacing(18)
        left.addWidget(label("3. 설정", "head"))
        grid = QGridLayout()
        self.c_lang, self.c_model, self.c_device = QComboBox(), QComboBox(), QComboBox()
        self.c_format = QComboBox()
        for i, (name, box, values) in enumerate((("가사 형식", self.c_format, FORMATS), ("언어", self.c_lang, LANGS), ("정확도", self.c_model, MODELS),
                                                 ("장치", self.c_device, DEVICES))):
            box.addItems(list(values))
            grid.addWidget(label(name), i, 0)
            grid.addWidget(box, i, 1)
        self.c_model.setCurrentIndex(1)
        self.k_all = QCheckBox("가사의 모든 줄 넣기")
        self.k_all.setChecked(True)
        self.k_all.setToolTip("인식하지 못한 줄도 위치를 추정해 넣고 노란색으로 표시합니다.\n"
                              "절을 잘라 낸 편집 영상이면 끄세요. 들리는 줄만 넣습니다.")
        grid.addWidget(self.k_all, 4, 0, 1, 2)
        self.c_format.currentIndexChanged.connect(lambda _: self.describe_lyrics())
        grid.setColumnStretch(1, 1)
        left.addLayout(grid)
        left.addStretch(1)
        self.b_srt_in = self.button("SRT 자막 불러오기", self.load_srt, "이미 만든 자막을 이어서 편집합니다.")
        self.b_make = self.button("자막 만들기", self.make, name="primary")
        self.b_recent = self.button("최근 작업 이어하기", self.open_recent)
        left.addWidget(self.b_recent)
        left.addWidget(self.b_srt_in)
        left.addWidget(self.b_make)
        lp = panel(left)
        lp.setFixedWidth(330)

        right = QVBoxLayout()
        right.addWidget(label("2. 가사 붙여넣기", "head"))
        tip = label("한 줄이 자막 하나가 됩니다. 일본어는 원문, 한글 발음, 번역 순서로 넣으면 세 줄이 한 자막으로 묶입니다. "
                    "빈 줄은 있어도 됩니다.", "dim")
        tip.setWordWrap(True)
        right.addWidget(tip)
        self.t_lyrics = QPlainTextEdit()
        self.t_lyrics.textChanged.connect(self.describe_lyrics)
        right.addWidget(self.t_lyrics, 1)
        self.l_groups = label("")
        self.l_groups.setWordWrap(True)
        right.addWidget(self.l_groups)

        page = QWidget()
        row = QHBoxLayout(page)
        row.setContentsMargins(0, 6, 0, 6)
        row.addWidget(lp)
        row.addWidget(panel(right), 1)
        return page

    def build_editor(self):
        # 왼쪽: 미리보기, 재생, 디자인
        left = QVBoxLayout()
        self.view = ui.VideoView()
        self.view.style_ = self.style_
        self.view.clicked.connect(self.toggle_play)
        self.view.margin_changed.connect(lambda v: self.set_style(margin=v))
        left.addWidget(self.view, 1)
        row = QHBoxLayout()
        self.b_play = self.button("재생", self.toggle_play, "Space")
        self.b_play.setFixedWidth(84)
        self.l_time = label("00:00.00 / 00:00.00")
        self.c_rate = QComboBox()
        for r in ("0.5", "0.75", "1.0"):
            self.c_rate.addItem(f"{r}배속", float(r))
        self.c_rate.setCurrentIndex(2)
        self.c_rate.setToolTip("느리게 틀고 싱크를 찍으면 더 정확합니다.")
        self.c_rate.currentIndexChanged.connect(lambda _: self.player.setPlaybackRate(self.c_rate.currentData()))
        row.addWidget(self.b_play)
        row.addWidget(self.button("줄 1초 전부터", self.replay, "R"))
        row.addWidget(self.l_time, 1)
        row.addWidget(self.c_rate)
        left.addLayout(row)

        # 오른쪽: 싱크 찍기, 자막 목록, 저장
        right = QVBoxLayout()
        head = QHBoxLayout()
        self.l_list = label("", "head")
        head.addWidget(self.l_list, 1)
        self.b_review = self.button("다음 확인할 줄", self.next_review, "N")
        self.b_ok = self.button("확인 완료", self.mark_ok, "고칠 것이 없으면 노란 표시만 지웁니다.")
        head.addWidget(self.b_review)
        head.addWidget(self.b_ok)
        right.addLayout(head)

        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["시작", "끝", "자막", "확인"])
        h = self.table.horizontalHeader()
        h.setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        h.setHighlightSections(False)
        self.table.verticalHeader().setHighlightSections(False)
        h.setSectionResizeMode(2, QHeaderView.Stretch)
        for col, w in ((0, 86), (1, 86), (3, 128)):
            self.table.setColumnWidth(col, w)
        self.table.verticalHeader().setDefaultSectionSize(32)
        self.table.verticalHeader().setFixedWidth(34)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setShowGrid(False)
        self.table.setWordWrap(False)
        self.table.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.table.cellDoubleClicked.connect(self.on_double_click)
        self.table.cellClicked.connect(lambda r, _: self.seek(self.cues[r].start + 0.15 if not self.playing() else self.cues[r].start))
        self.table.itemChanged.connect(self.on_edit)
        self.table.itemSelectionChanged.connect(self.on_select)
        right.addWidget(self.table, 1)
        self.t_cue = QPlainTextEdit()
        self.t_cue.setPlaceholderText("선택한 자막의 내용. Enter로 줄을 나눌 수 있습니다.")
        self.t_cue.setFixedHeight(84)
        self.t_cue.textChanged.connect(self.on_cue_text)
        self.editing = None  # 되돌리기 기록을 이미 남긴 자막
        right.addWidget(self.t_cue)

        tap = QHBoxLayout()
        self.b_tap = self.button("지금 시작 (T)", self.tap, "재생 중 줄이 시작될 때 누르세요. 다음 줄로 자동으로 넘어갑니다.", "primary")
        self.b_tap_end = self.button("지금 끝 (Y)", self.tap_end, "선택한 줄을 지금 끝냅니다.")
        self.b_back = self.button("-0.1초", lambda: self.nudge(-0.1), "Ctrl+←")
        self.b_fwd = self.button("+0.1초", lambda: self.nudge(0.1), "Ctrl+→")
        for b in (self.b_tap, self.b_tap_end, self.b_back, self.b_fwd):
            tap.addWidget(b)
        tap.addStretch(1)
        right.addLayout(tap)
        ops = QHBoxLayout()
        self.b_add = self.button("줄 추가", self.add)
        self.b_del = self.button("줄 삭제", self.delete, "Delete")
        self.b_undo = self.button("되돌리기", self.undo, "Ctrl+Z")
        self.b_merge = self.button("합치기", self.merge, "여러 줄을 선택해 한 자막으로 합칩니다. (Ctrl 또는 Shift로 선택)")
        for b in (self.b_add, self.b_del, self.b_merge, self.b_undo):
            ops.addWidget(b)
        ops.addStretch(1)
        self.b_srt = self.button("SRT 저장", self.save_srt)
        self.b_burn = self.button("자막 영상 저장", self.burn, name="primary")
        ops.addWidget(self.b_srt)
        ops.addWidget(self.b_burn)
        right.addLayout(ops)

        tabs = QTabWidget()
        listing = QWidget()
        right.setContentsMargins(0, 6, 0, 0)
        listing.setLayout(right)
        tabs.addTab(listing, "자막 목록")
        tabs.addTab(self.build_style(), "디자인")
        tabs.setFocusPolicy(Qt.NoFocus)
        tabs.tabBar().setFocusPolicy(Qt.NoFocus)
        side = QVBoxLayout()
        side.addWidget(tabs)

        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 6, 0, 6)
        split = QSplitter()
        split.setHandleWidth(10)
        split.setChildrenCollapsible(False)
        split.addWidget(panel(left))
        split.addWidget(panel(side))
        split.setSizes([600, 600])
        lay.addWidget(split, 1)
        lay.addWidget(self.build_timeline())
        return page

    def build_timeline(self):
        col = QVBoxLayout()
        row = QHBoxLayout()
        row.addWidget(label("선택한 자막"))
        self.e_start = ui.TimeEdit("시작 시간. 길이는 그대로 두고 옮깁니다.")
        self.e_end = ui.TimeEdit("끝 시간")
        self.e_len = ui.TimeEdit("길이. 끝 시간이 바뀝니다.")
        self.e_start.committed.connect(lambda v: self.set_time(start=v))
        self.e_end.committed.connect(lambda v: self.set_time(end=v))
        self.e_len.committed.connect(lambda v: self.set_time(end=self.cues[self.row()].start + v))
        for name, w in (("시작", self.e_start), ("끝", self.e_end), ("길이", self.e_len)):
            row.addWidget(label(name, "dim"))
            row.addWidget(w)
        row.addSpacing(16)
        row.addWidget(label("자막 전체", "dim"))
        self.b_all_back = self.button("0.1초 일찍", lambda: self.shift_all(-0.1), "모든 자막을 앞당깁니다.")
        self.b_all_fwd = self.button("0.1초 늦게", lambda: self.shift_all(0.1), "모든 자막을 늦춥니다.")
        row.addWidget(self.b_all_back)
        row.addWidget(self.b_all_fwd)
        row.addStretch(1)
        self.line = ui.Timeline()
        for text, slot, tip in (("축소", lambda: self.line.zoom(1 / 1.6), "Ctrl+휠"),
                                ("확대", lambda: self.line.zoom(1.6), "Ctrl+휠"),
                                ("전체 보기", self.line.zoom_fit, "")):
            row.addWidget(self.button(text, slot, tip))
        col.addLayout(row)
        self.line.seek.connect(self.scrub)
        self.line.scrub_started.connect(self.on_scrub_start)
        self.line.scrub_done.connect(self.on_scrub_done)
        self.line.picked.connect(self.on_pick)
        self.line.opened.connect(self.on_open_cue)
        self.line.drag_started.connect(self.on_drag_start)
        self.line.dragged.connect(self.on_drag)
        self.line.drag_done.connect(self.on_drag_done)
        self.line.view_changed.connect(self.sync_scroll)
        self.before_drag = []
        self.h_bar = QScrollBar(Qt.Horizontal)
        self.h_bar.setObjectName("time")
        self.h_bar.valueChanged.connect(lambda v: self.line.scroll_to(v / 100))
        col.addWidget(self.line)
        col.addWidget(self.h_bar)
        return panel(col)

    def sync_scroll(self):
        wide = self.line.span() / self.line.px()
        self.h_bar.blockSignals(True)
        self.h_bar.setRange(0, max(0, round((self.line.total - wide) * 100)))
        self.h_bar.setPageStep(round(wide * 100))
        self.h_bar.setSingleStep(max(1, round(wide * 5)))
        self.h_bar.setValue(round(self.line.left * 100))
        self.h_bar.blockSignals(False)

    def build_style(self):
        box = QWidget()
        g = QGridLayout(box)
        g.setContentsMargins(0, 6, 0, 0)
        pre = QHBoxLayout()
        for name, values in PRESETS.items():
            pre.addWidget(self.button(name, lambda v=values: self.set_style(**v)))
        pre.addStretch(1)
        g.addWidget(label("디자인"), 0, 0)
        g.addLayout(pre, 0, 1, 1, 5)
        self.c_font = QComboBox()
        self.c_font.addItems([*core.FONTS, *(f for f in QFontDatabase.families(QFontDatabase.Korean)
                                             if f not in core.FONTS and not f.startswith("@"))])
        self.c_font.setMinimumWidth(120)
        self.c_font.setToolTip("위의 Noto 두 글꼴은 프로그램에 들어 있고 한국어와 일본어를 모두 지원합니다.")
        self.c_font.currentTextChanged.connect(lambda f: self.set_style(font=f))
        self.k_bold = QCheckBox("굵게")
        self.k_bold.toggled.connect(lambda v: self.set_style(bold=v))
        self.k_box = QCheckBox("배경 상자")
        self.k_box.toggled.connect(lambda v: self.set_style(box=v))
        g.addWidget(label("글꼴"), 1, 0)
        g.addWidget(self.c_font, 1, 1, 1, 3)
        g.addWidget(self.k_bold, 1, 4)
        g.addWidget(self.k_box, 1, 5)
        self.s_size = self.spin(40, 250, 5, "size")
        self.s_outline = self.spin(0, 20, 1, "outline")
        self.s_margin = self.spin(0, 90, 1, "margin")
        g.addWidget(label("크기"), 2, 0)
        g.addWidget(self.s_size, 2, 1)
        g.addWidget(label("테두리"), 2, 2)
        g.addWidget(self.s_outline, 2, 3)
        self.b_color = self.button("글자색", lambda: self.pick("color"))
        self.b_ocolor = self.button("테두리색", lambda: self.pick("outline_color"))
        g.addWidget(self.b_color, 2, 4)
        g.addWidget(self.b_ocolor, 2, 5)
        g.addWidget(label("높이"), 3, 0)
        g.addWidget(self.s_margin, 3, 1)
        self.k_soft = QCheckBox("테두리 번짐")
        self.k_soft.toggled.connect(lambda v: self.set_style(soft=v))
        g.addWidget(label("영상에서 끌어도 됩니다", "dim"), 3, 2, 1, 2)
        g.addWidget(self.k_soft, 3, 4, 1, 2)
        self.s_orig = self.spin(30, 150, 5, "orig")
        self.s_pron = self.spin(30, 150, 5, "pron")
        g.addWidget(label("원문"), 4, 0)
        g.addWidget(self.s_orig, 4, 1)
        g.addWidget(label("발음"), 4, 2)
        g.addWidget(self.s_pron, 4, 3)
        g.addWidget(label("번역 대비 크기", "dim"), 4, 4, 1, 2)
        g.setColumnStretch(1, 1)
        g.setColumnStretch(3, 1)
        g.setRowStretch(5, 1)
        return box

    def spin(self, lo, hi, step, key):
        s = QSpinBox(minimum=lo, maximum=hi, singleStep=step, suffix="%")
        s.setButtonSymbols(QAbstractSpinBox.NoButtons)
        s.setToolTip("숫자를 입력하거나 마우스 휠로 바꿉니다.")
        s.valueChanged.connect(lambda v: self.set_style(**{key: v}))
        return s

    # ------------------------------------------------ 테마, 디자인, 설정

    def apply_theme(self):
        self.colors = ui.DARK if self.dark else ui.LIGHT
        self.setStyleSheet(ui.qss(self.colors))
        self.b_theme.setText("밝게" if self.dark else "어둡게")
        self.line.colors = self.colors
        self.refresh()

    def toggle_theme(self):
        self.dark = not self.dark
        self.apply_theme()
        self.sync_style_widgets()
        self.save_settings()

    def set_style(self, **kw):
        if self.filling or all(getattr(self.style_, k) == v for k, v in kw.items()):
            return
        for k, v in kw.items():
            setattr(self.style_, k, v)
        self.sync_style_widgets()
        self.save_settings()

    def sync_style_widgets(self):
        s = self.style_
        self.filling = True
        if self.c_font.findText(s.font) < 0:
            self.c_font.addItem(s.font)
        self.c_font.setCurrentText(s.font)
        self.k_soft.setChecked(s.soft)
        self.k_bold.setChecked(s.bold)
        self.k_box.setChecked(s.box)
        for w, v in ((self.s_size, s.size), (self.s_outline, s.outline), (self.s_margin, s.margin),
                     (self.s_orig, s.orig), (self.s_pron, s.pron)):
            w.setValue(v)
        for b, c in ((self.b_color, s.color), (self.b_ocolor, s.outline_color)):
            b.setStyleSheet(f"border-bottom: 4px solid {c};")
        self.filling = False
        self.view.update()

    def pick(self, key):
        c = QColorDialog.getColor(QColor(getattr(self.style_, key)), self, "색 선택")
        if c.isValid():
            self.set_style(**{key: c.name()})

    def load_settings(self):
        try:
            d = json.loads(SETTINGS.read_text(encoding="utf-8"))
            self.dark = bool(d["dark"])
            base = asdict(self.style_)
            self.style_ = core.Style(**{k: type(v)(d["style"].get(k, v)) for k, v in base.items()})
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            pass

    def save_settings(self):
        try:
            SETTINGS.parent.mkdir(parents=True, exist_ok=True)
            SETTINGS.write_text(json.dumps({"dark": self.dark, "style": asdict(self.style_)},
                                           ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass

    # ------------------------------------------------ 작업 실행

    def start(self, work, done):
        self.busy, self.cancel = True, False
        self.player.pause()
        self.update_buttons()

        def target():
            try:
                self.finished.emit(done, work(), None)
            except Cancelled:
                self.finished.emit(None, None, "")
            except core.AppError as e:
                self.finished.emit(None, None, str(e))
            except Exception as e:
                log = Path(tempfile.gettempdir()) / "live_subtitle_error.log"
                log.write_text(traceback.format_exc(), encoding="utf-8")
                self.finished.emit(None, None, f"{type(e).__name__}: {str(e)[:500]}\n\n자세한 기록: {log}")
        threading.Thread(target=target, daemon=True).start()

    def report(self, text, percent=None):
        """작업 스레드에서 호출. 취소 요청이 있으면 여기서 멈춘다."""
        if self.cancel:
            raise Cancelled
        self.status.emit(text, percent)

    def request_cancel(self):
        self.cancel = True
        self.b_cancel.setEnabled(False)
        self.set_status("취소하는 중입니다. 지금 단계가 끝나면 멈춥니다.", None)

    def on_finished(self, done, result, error):
        self.busy = False
        self.update_buttons()
        if error is None:
            done(result)
        else:
            self.set_status("실패했습니다." if error else "취소했습니다.", 0)
            if error:
                QMessageBox.critical(self, "오류", error)

    def set_status(self, text, percent):
        self.l_status.setText(text)
        self.bar.setRange(0, 0 if percent is None else 100)
        if percent is not None:
            self.bar.setValue(round(percent))

    def update_buttons(self):
        idle, has = not self.busy, bool(self.cues)
        row = self.row()
        self.b_open.setEnabled(idle)
        self.b_srt_in.setEnabled(idle and bool(self.video))
        self.b_make.setEnabled(idle and bool(self.video) and bool(self.t_lyrics.toPlainText().strip()))
        self.b_page.setEnabled(bool(self.video) and (has or self.pages.currentIndex() == 1))
        self.b_page.setText("가사 입력으로" if self.pages.currentIndex() else "편집으로")
        self.b_cancel.setVisible(self.busy)
        self.b_cancel.setEnabled(not self.cancel)
        for b in (self.b_srt, self.b_burn):
            b.setEnabled(idle and has)
        for b in (self.b_tap, self.b_tap_end, self.b_back, self.b_fwd, self.b_del):
            b.setEnabled(idle and row >= 0)
        self.b_ok.setEnabled(idle and any(self.cues[r].review for r in self.rows()))
        self.b_review.setEnabled(idle and any(c.review for c in self.cues))
        self.b_merge.setEnabled(idle and len(self.rows()) > 1)
        self.t_cue.setEnabled(idle and row >= 0)
        self.b_undo.setEnabled(idle and bool(self.undo_stack))
        self.b_add.setEnabled(idle)
        self.line.setEnabled(idle)
        for w in (self.e_start, self.e_end, self.e_len):
            w.setEnabled(idle and row >= 0)
        for b in (self.b_all_back, self.b_all_fwd):
            b.setEnabled(idle and has)
        self.table.setEnabled(idle)

    # ------------------------------------------------ 영상, 자막 만들기

    def autosave(self):
        """바뀐 것이 있으면 저장한다. 2초마다, 그리고 창을 닫거나 다른 영상을 열기 직전에 부른다."""
        if not self.video or not self.cues or self.line.press:
            return
        cues = [[round(float(c.start), 3), round(float(c.end), 3), c.text, c.review] for c in self.cues]
        lyrics = self.t_lyrics.toPlainText()
        if (cues, lyrics) == self.last_saved:
            return
        voice = self.line.voice
        if voice is not None:
            voice = base64.b64encode((np.clip(voice, 0, 1) * 255).astype(np.uint8).tobytes()).decode()
        try:
            core.save_project(self.project, {
                "version": VERSION, "time": time.time(), "video": str(self.video), "cues": cues,
                "lyrics": lyrics, "pos": self.now(), "voice": voice or ""})
        except OSError as e:
            self.l_saved.setText(f"자동 저장 실패: {e.strerror or e}")
            return
        self.last_saved = (cues, lyrics)
        self.l_saved.setText(time.strftime("자동 저장됨 %H:%M:%S"))

    def recent(self):
        """영상 파일이 아직 있는 가장 최근 작업. 오래된 것은 정리한다."""
        try:
            files = sorted(AUTOSAVE.glob("*.json"), key=lambda f: f.stat().st_mtime, reverse=True)
            for f in files[KEEP_PROJECTS:]:
                f.unlink()
        except OSError:
            return None
        for f in files[:10]:
            d = core.load_project(f)
            if d and Path(d["video"]).is_file():
                return d
        return None

    def show_recent(self):
        d = self.recent()
        self.b_recent.setVisible(d is not None and not self.video)
        if d:
            self.recent_video = d["video"]
            self.b_recent.setToolTip(f"{Path(d['video']).name}, 자막 {len(d['cues'])}줄")

    def open_recent(self):
        self.open_video(self.recent_video, restore=True)

    def restore(self, d):
        self.t_lyrics.setPlainText(d["lyrics"])
        if d["voice"]:
            try:
                self.line.voice = np.frombuffer(base64.b64decode(d["voice"]), np.uint8).astype(np.float32) / 255
            except ValueError:
                pass
        self.set_cues(d["cues"])
        self.show_editor()
        self.seek(d["pos"])
        self.last_saved = None
        self.set_status(f"편집하던 자막 {len(d['cues'])}줄을 불러왔습니다.", 0)

    def open_video(self, path=None, restore=False):
        if not path:
            path, _ = QFileDialog.getOpenFileName(
                self, "영상 선택", "", f"영상 ({' '.join('*' + e for e in VIDEO_EXT)});;모든 파일 (*)")
        if not path:
            return
        self.autosave()
        try:
            project = core.project_path(AUTOSAVE, path)
            size = core.video_size(path)
        except Exception:
            QMessageBox.critical(self, "오류", "이 영상을 열 수 없습니다. 다른 파일로 시도하세요.")
            return
        was_tall = self.view.size_px[0] < self.view.size_px[1]
        tall = size[0] < size[1]
        self.video = Path(path)
        self.project, self.last_saved = project, None
        self.l_saved.setText("")
        self.b_recent.hide()
        self.view.size_px, self.view.image, self.view.message = size, None, ""
        self.l_video.setText(self.video.name)
        self.l_drop.setText(f"{self.video.name}\n{size[0]}×{size[1]}")
        self.player.setSource(QUrl.fromLocalFile(str(self.video)))
        self.player.pause()
        if tall != was_tall:
            self.set_style(margin=18 if tall else 7)  # 세로 영상은 앱 버튼을 피해 위로
        self.set_cues([])
        self.load_waveform()
        self.pages.setCurrentIndex(0)
        self.update_buttons()
        self.set_status("가사를 붙여 넣고 '자막 만들기'를 누르세요.", 0)
        saved = core.load_project(project)
        if saved and not restore:
            when = time.strftime("%m월 %d일 %H:%M", time.localtime(saved["time"]))
            restore = QMessageBox.question(
                self, "이어서 편집", f"이 영상에서 편집하던 자막 {len(saved['cues'])}줄이 있습니다. ({when})\n"
                "이어서 편집할까요?") == QMessageBox.Yes
            if not restore:  # 새로 시작해도 예전 작업은 한 벌 남겨 둔다
                try:
                    os.replace(project, project.with_suffix(".bak"))
                except OSError:
                    pass
        if saved and restore:
            self.restore(saved)

    def load_waveform(self):
        self.line.peaks = self.line.voice = None
        self.line.zoom_fit()
        video = self.video

        def target():
            try:
                self.peaks_ready.emit(video, core.load_peaks(video))
            except Exception:  # 소리가 없는 영상이면 파형만 비워 둔다
                pass
        threading.Thread(target=target, daemon=True).start()

    def on_peaks(self, video, data):
        if video == self.video:
            self.line.peaks = data
            self.line.update()

    def set_cues(self, cues, undoable=False):
        """undoable이면 되돌리기로 이전 자막 전체를 되살릴 수 있다."""
        old = self.cues
        self.cues, self.undo_stack = cues, [old] if undoable and old else []
        self.refresh(0 if cues else None)

    def show_editor(self):
        self.pages.setCurrentIndex(1)
        self.update_buttons()
        self.table.setFocus()

    def toggle_page(self):
        self.player.pause()
        self.pages.setCurrentIndex(1 - self.pages.currentIndex())
        self.update_buttons()

    def load_srt(self):
        path, _ = QFileDialog.getOpenFileName(self, "SRT 불러오기", str(self.video.parent), "SRT 자막 (*.srt)")
        if not path:
            return
        try:
            cues = sorted(core.read_srt(path), key=lambda c: c.start)
        except (core.AppError, OSError) as e:
            QMessageBox.critical(self, "오류", str(e))
            return
        if not cues:
            QMessageBox.critical(self, "오류", "이 파일에서 자막을 찾지 못했습니다.")
            return
        self.set_cues(cues, undoable=True)
        self.show_editor()
        self.set_status(f"자막 {len(cues)}줄을 불러왔습니다.", 0)

    def make(self):
        lines = core.lyric_groups(self.t_lyrics.toPlainText(), FORMATS[self.c_format.currentText()])
        if not lines:
            QMessageBox.warning(self, "가사 필요", "가사를 먼저 붙여 넣으세요.")
            return
        video, lang = self.video, LANGS[self.c_lang.currentText()]
        model = MODELS[self.c_model.currentText()]
        right = core.lyric_language([g[0] for g in lines], lang)
        if right != lang:
            lang = right
            self.c_lang.setCurrentText(next(k for k, v in LANGS.items() if v == lang))
        everything = self.k_all.isChecked()
        use_gpu, note = DEVICES[self.c_device.currentText()], ""
        if use_gpu and not gpu.available():
            use_gpu, note = False, " (NVIDIA GPU를 찾지 못함)"
        if use_gpu and not gpu.installed():
            use_gpu = QMessageBox.question(
                self, "GPU 가속 설치", "GPU를 쓰려면 NVIDIA 가속 파일 약 1.3GB를 한 번 내려받아야 합니다.\n"
                "(C 드라이브 여유 공간 5GB 필요)\n\n지금 받을까요? '아니요'를 누르면 이번에는 CPU로 합니다."
            ) == QMessageBox.Yes

        def work():
            if use_gpu and not gpu.installed():
                gpu.install(lambda p: self.report(f"GPU 가속 파일 내려받는 중 {p:.0%}", p * 100))
            self.report("소리 추출 중")
            audio = core.load_audio(video)
            self.report("보컬 분리 준비 중 (처음 한 번은 AI 모델을 내려받습니다)")
            vocals = core.separate_vocals(
                audio, lambda p: self.report(f"보컬 분리 중 {p:.0%}", p * 50))
            vocals = core.to_16k(vocals)
            self.report("음성 인식 준비 중 (처음 한 번은 최대 3GB를 내려받아 오래 걸립니다)")
            (words, lang_used), used, whisper = self.recognize(vocals, lang, model, use_gpu, [g[0] for g in lines])
            self.report("가사와 맞추는 중", 99)
            cues = core.make_cues(words, lines, vocals, everything, whisper, lang_used)
            if not cues:
                raise core.AppError("노래에서 이 가사를 찾지 못했습니다.\n가사와 언어 설정이 맞는지 확인하세요.")
            return cues, used, core.peaks(vocals, 16000)

        def done(result):
            cues, used, self.line.voice = result
            self.set_cues(cues, undoable=True)
            if not self.line.scale:
                self.line.scale = self.line.span() / min(30.0, self.line.total)  # 30초씩 보이게
            self.line.set_left(cues[0].start - 2)
            if any(core.JA.search(c.text) for c in cues) and self.style_.font not in core.FONTS:
                self.set_style(**PRESETS["명조"])  # 맑은 고딕에는 없는 일본어 한자가 있다
            self.show_editor()
            n = sum(bool(c.review) for c in cues)
            self.set_status(f"자막 {len(cues)}줄 완성. " + (f"노란 줄 {n}개를 확인하세요." if n else "")
                            + f"  [인식: {used}{note}]", 100)
        self.start(work, done)

    def recognize(self, vocals, lang, model, use_gpu, lines):
        """GPU로 시도하고, 안 되면 CPU로 처음부터 다시 한다."""
        def progress(where):
            return lambda p: self.report(f"노래 듣고 가사 맞추는 중 ({where}) {p:.0%}", 50 + p * 50)
        used = "CPU"
        if use_gpu:
            try:
                compute = gpu.pick_compute(model)
                if compute:
                    gpu.load_dlls()
                    whisper = core.load_whisper(model, "cuda", compute)
                    words = core.transcribe(whisper, vocals, lang, lines, progress("GPU"))
                    gpu.remember(model, compute)
                    return words, "GPU", whisper
            except (RuntimeError, OSError, ValueError):  # 메모리 부족, DLL 문제 등
                gpu.log(traceback.format_exc())
            used = "GPU 실행에 실패해 CPU 사용"
            self.report("GPU를 쓸 수 없어 CPU로 바꾸는 중")
        whisper = core.load_whisper(model)
        return core.transcribe(whisper, vocals, lang, lines, progress("CPU")), used, whisper

    # ------------------------------------------------ 재생

    def now(self):
        """현재 위치. 이동 직후에는 플레이어가 잠깐 옛 위치를 알려 주므로 목표 위치를 쓴다."""
        t = self.player.position() / 1000
        if self.target is not None:
            if abs(t - self.target) > 0.35 and time.monotonic() < self.target_until:
                return self.target
            if not self.line.press:
                self.target = None
            else:
                return self.target
        return t

    def seek(self, t):
        self.target = max(0.0, t)
        self.target_until = time.monotonic() + 1.0
        self.line.follow = True
        self.player.setPosition(round(self.target * 1000))
        self.tick()

    def on_scrub_start(self):
        """재생 중에 끌면 잠시 멈췄다가 놓은 자리에서 이어서 재생한다."""
        self.resume = self.playing()
        self.player.pause()

    def scrub(self, t):
        self.target, self.target_until = t, time.monotonic() + 1.0
        if not self.scrub_timer.isActive():  # 이동 요청이 쌓여 화면이 뒤늦게 튀지 않게 간격을 둔다
            self.scrub_timer.start()
        self.tick()

    def scrub_step(self):
        if self.target is not None:
            self.player.setPosition(round(self.target * 1000))

    def on_scrub_done(self, t):
        self.scrub_timer.stop()
        self.seek(t)
        if self.resume:
            self.player.play()

    def playing(self):
        return self.player.playbackState() == QMediaPlayer.PlayingState

    def toggle_play(self):
        if self.busy or not self.video:
            return
        if self.player.playbackState() == QMediaPlayer.PlayingState:
            self.player.pause()
        else:
            self.player.play()

    def replay(self):
        if self.row() >= 0 and not self.busy:
            self.seek(self.cues[self.row()].start - 1)
            self.player.play()

    def on_state(self, state):
        self.b_play.setText("멈춤" if state == QMediaPlayer.PlayingState else "재생")

    def on_duration(self, ms):
        self.line.total = max(0.1, ms / 1000)
        self.line.set_left(self.line.left)

    def player_error(self):
        self.view.message = "이 영상은 미리보기를 재생할 수 없습니다.\n자막 만들기와 저장은 그대로 할 수 있습니다."
        self.view.update()

    def tick(self):
        if self.pages.currentIndex() != 1:
            return
        t = self.now()
        cur = next((i for i, c in reversed(list(enumerate(self.cues))) if c.start <= t < c.end), -1)
        text = self.cues[cur].text if cur >= 0 else ""
        if text != self.view.text:
            self.view.text = text
            self.view.update()
        if cur != self.line.current:
            old, self.line.current = self.line.current, cur
            self.paint_row(old)
            self.paint_row(cur)
        if t != self.line.pos:
            self.line.pos = t
            self.l_time.setText(f"{fmt(t)} / {fmt(self.line.total)}")
            if self.playing() and not self.line.press:
                self.line.follow_play()
        self.line.update()

    # ------------------------------------------------ 자막 편집

    def row(self):
        rows = self.rows()
        return rows[0] if rows else -1

    def rows(self):
        return sorted({i.row() for i in self.table.selectionModel().selectedRows()
                       if i.row() < len(self.cues)})

    def refresh(self, select=None):
        """표를 다시 채운다. select: 선택할 줄 번호, 여러 개면 목록."""
        if select is None:
            select = self.rows()
        select = [select] if isinstance(select, int) else select
        self.filling = True
        self.table.setRowCount(len(self.cues))
        for i, c in enumerate(self.cues):
            for col, v in enumerate((fmt(c.start), fmt(c.end), c.text, c.review)):
                item = QTableWidgetItem(v)
                if col == 3 or "\n" in v:
                    item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                self.table.setItem(i, col, item)
            self.table.setRowHeight(i, self.row_height(c))
            self.paint_row(i)
        self.table.clearSelection()
        model, sel = self.table.model(), self.table.selectionModel()
        for r in select:
            if r < len(self.cues):
                sel.select(model.index(r, 0), sel.SelectionFlag.Select | sel.SelectionFlag.Rows)
        if select and select[0] < len(self.cues):
            sel.setCurrentIndex(model.index(select[0], 2), sel.SelectionFlag.NoUpdate)
            ahead = min(len(self.cues) - 1, select[0] + 3)  # 다음 줄들도 보이게
            self.table.scrollToItem(self.table.item(ahead, 0))
            self.table.scrollToItem(self.table.item(select[0], 0))
        self.filling = False
        self.editing = None
        self.show_cue_text()
        n = sum(bool(c.review) for c in self.cues)
        self.l_list.setText(f"자막 {len(self.cues)}줄" + (f", 확인할 줄 {n}개" if n else ""))
        self.sync_line()
        self.update_buttons()

    def paint_row(self, i):
        if not 0 <= i < min(len(self.cues), self.table.rowCount()):
            return
        c, filling = self.colors, self.filling
        self.filling = True
        review, current = self.cues[i].review, i == self.line.current
        for col in range(4):
            if item := self.table.item(i, col):
                item.setBackground(QColor(c["review"] if review else c["panel"]))
                item.setForeground(QColor(c["accent"] if current else c["review_text"] if review else c["text"]))
                f = item.font()
                f.setBold(current)
                item.setFont(f)
        self.filling = filling

    def snapshot(self):
        self.undo_stack.append([replace(c) for c in self.cues])
        del self.undo_stack[:-200]

    def undo(self):
        if self.undo_stack and not self.busy:
            row = self.row()
            self.cues = self.undo_stack.pop()
            self.refresh(max(0, min(row, len(self.cues) - 1)))

    def on_edit(self, item):
        if self.filling:
            return
        r, col, text = item.row(), item.column(), item.text().strip()
        new = replace(self.cues[r], review="")
        try:
            if col == 0:
                new.start = parse(text)
            elif col == 1:
                new.end = parse(text)
            else:
                new.text = text
            if new.end <= new.start or not new.text:
                raise ValueError
        except ValueError:
            self.set_status("입력을 되돌렸습니다. 시간은 01:23.45 형식이고, 끝은 시작보다 뒤여야 합니다.", 0)
        else:
            self.snapshot()
            self.cues[r] = new
            self.cues.sort(key=lambda c: c.start)
            r = self.cues.index(new)
        QTimer.singleShot(0, lambda: self.refresh(r))

    def row_height(self, c):
        return 12 + 20 * (c.text.count("\n") + 1)

    def sync_line(self):
        """선택한 자막을 타임라인과 시간 칸에 보여 준다."""
        self.line.cues = self.cues
        self.line.selected = set(self.rows())
        r = self.row()
        if r >= 0:
            c = self.cues[r]
            for w, v in ((self.e_start, c.start), (self.e_end, c.end), (self.e_len, c.end - c.start)):
                w.show_value(v)
            if not self.line.press:
                self.line.reveal(c.start, c.end if c.end - c.start < self.line.span() / self.line.px() else None)
        else:
            for w in (self.e_start, self.e_end, self.e_len):
                w.clear()
        self.line.update()

    def on_pick(self, i, multi):
        rows = self.rows()
        if multi:
            self.refresh(sorted(set(rows) ^ {i}))
        elif i not in rows or len(rows) > 1:
            self.refresh(i)

    def on_open_cue(self, i):
        """두 번 누르면 시작 시간을 바로 입력할 수 있게 한다."""
        self.refresh(i)
        self.e_start.setFocus()
        self.e_start.selectAll()

    def on_drag_start(self):
        self.before_drag = [replace(c) for c in self.cues]
        self.snapshot()

    def on_drag(self, i, part, t):
        """끄는 동안 매번 처음 상태에서 다시 계산해, 되돌아오면 이웃 자막도 원래대로 돌아온다."""
        if i >= len(self.before_drag):
            return
        self.cues = [replace(c) for c in self.before_drag]
        if part == "end":
            core.place(self.cues, i, end=t)
        else:
            core.place(self.cues, i, start=t, keep_length=part == "move")
        self.cues[i].review = ""
        self.line.cues = self.cues
        c = self.cues[i]
        for w, v in ((self.e_start, c.start), (self.e_end, c.end), (self.e_len, c.end - c.start)):
            w.show_value(v)
        self.line.update()

    def on_drag_done(self):
        self.refresh()

    def set_time(self, start=None, end=None):
        r = self.row()
        if r < 0 or self.busy:
            return
        self.snapshot()
        core.place(self.cues, r, start, end)
        self.cues[r].review = ""
        got = self.cues[r].start if start is not None else self.cues[r].end
        want = start if start is not None else end
        self.refresh(r)
        if abs(got - want) > 0.005:
            self.set_status("앞뒤 자막과 순서가 바뀌지 않는 범위까지만 옮겼습니다.", 0)

    def shift_all(self, d):
        if not self.cues or self.busy:
            return
        d = max(d, -self.cues[0].start)
        self.snapshot()
        for c in self.cues:
            c.start += d
            c.end += d
        self.refresh()

    def on_select(self):
        if not self.filling:
            self.editing = None
            self.show_cue_text()
            self.sync_line()
            self.update_buttons()

    def show_cue_text(self):
        row = self.row()
        text = self.cues[row].text if row >= 0 else ""
        if text != self.t_cue.toPlainText():
            self.t_cue.blockSignals(True)
            self.t_cue.setPlainText(text)
            self.t_cue.blockSignals(False)

    def on_cue_text(self):
        r = self.row()
        text = "\n".join(s.strip() for s in self.t_cue.toPlainText().split("\n") if s.strip())
        if r < 0 or self.busy or not text or text == self.cues[r].text:
            return
        if self.editing != r:  # 한 번 이어서 고친 것은 되돌리기 한 번으로
            self.snapshot()
            self.editing = r
        self.cues[r].text = text
        self.cues[r].review = ""
        self.filling = True
        item = self.table.item(r, 2)
        item.setText(text)
        item.setFlags(item.flags() & ~Qt.ItemIsEditable if "\n" in text else item.flags() | Qt.ItemIsEditable)
        self.table.item(r, 3).setText("")
        self.table.setRowHeight(r, self.row_height(self.cues[r]))
        self.filling = False
        self.paint_row(r)
        self.line.update()
        self.b_undo.setEnabled(True)

    def on_double_click(self, r, col):
        if col == 2 and "\n" in self.cues[r].text:
            self.t_cue.setFocus()

    def merge(self):
        rows = self.rows()
        if len(rows) < 2 or self.busy:
            return
        self.snapshot()
        picked = [self.cues[r] for r in rows]
        new = core.Cue(picked[0].start, max(c.end for c in picked), "\n".join(c.text for c in picked))
        self.cues = [c for i, c in enumerate(self.cues) if i not in rows]
        self.cues.insert(rows[0], new)
        self.refresh(rows[0])

    def describe_lyrics(self):
        """가사가 어떻게 묶였는지 바로 보여 준다."""
        groups = core.lyric_groups(self.t_lyrics.toPlainText(), FORMATS[self.c_format.currentText()])
        size = max((len(g) for g in groups), default=0)
        odd = [g for g in groups if len(g) != size]
        text = f"자막 {len(groups)}개" + (f", {size}줄씩 묶음" if size > 1 else "") if groups else ""
        if odd:
            text += f". 줄 수가 다른 묶음 {len(odd)}개 (첫 번째: {odd[0][0][:24]})"
        self.l_groups.setText(text)
        self.update_buttons()

    def tap(self):
        r = self.row()
        if r < 0 or self.busy:
            return
        self.snapshot()
        core.tap_start(self.cues, r, self.now())
        self.refresh(min(r + 1, len(self.cues) - 1))

    def tap_end(self):
        """방금 시작을 찍었다면 다음 줄로 넘어가 있으므로, 지금 나오는 줄을 끝낸다."""
        t = self.now()
        r = self.line.current if self.line.current >= 0 else self.row()
        if r < 0 or self.busy or t <= self.cues[r].start + 0.1:
            return
        self.snapshot()
        self.cues[r].end = t
        self.cues[r].review = ""
        self.refresh()

    def nudge(self, d):
        rows = self.rows()
        if not rows or self.busy:
            return
        self.snapshot()
        picked = [self.cues[r] for r in rows]
        for c in picked:
            length = c.end - c.start
            c.start = max(0.0, c.start + d)
            c.end = c.start + length
        self.cues.sort(key=lambda c: c.start)
        self.refresh([i for i, c in enumerate(self.cues) if any(c is q for q in picked)])

    def add(self):
        self.snapshot()
        new = core.Cue(self.now(), self.now() + 2, "새 자막")
        self.cues.append(new)
        self.cues.sort(key=lambda c: c.start)
        r = next(i for i, c in enumerate(self.cues) if c is new)
        self.refresh(r)
        self.table.editItem(self.table.item(r, 2))

    def delete(self):
        rows = self.rows()
        if rows and not self.busy:
            self.snapshot()
            self.cues = [c for i, c in enumerate(self.cues) if i not in rows]
            self.refresh(max(0, min(rows[0], len(self.cues) - 1)))

    def mark_ok(self):
        self.snapshot()
        for r in self.rows():
            self.cues[r].review = ""
        self.refresh()

    def next_review(self):
        n = len(self.cues)
        for k in range(1, n + 1):
            r = (self.row() + k) % n
            if self.cues[r].review:
                self.refresh(r)
                self.seek(self.cues[r].start + 0.15)
                return

    # ------------------------------------------------ 저장

    def save_srt(self):
        path, _ = QFileDialog.getSaveFileName(self, "SRT 저장", str(self.video.with_suffix(".srt")), "SRT 자막 (*.srt)")
        if path:
            try:
                core.write_srt(self.cues, Path(path))
            except OSError as e:
                QMessageBox.critical(self, "저장 실패", str(e))
                return
            self.set_status(f"저장했습니다: {path}", 100)

    def burn(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "자막 영상 저장", str(self.video.with_name(self.video.stem + "_자막.mp4")), "MP4 영상 (*.mp4)")
        if not path:
            return
        video, cues, style = self.video, [replace(c) for c in self.cues], replace(self.style_)

        def done(_):
            self.set_status(f"저장했습니다: {path}", 100)
            QMessageBox.information(self, "완료", f"자막 영상을 저장했습니다.\n{path}")
        self.start(lambda: core.burn(video, cues, path, style, lambda p: self.report(
            f"영상에 자막을 입히는 중 {p:.0%}", p * 100)), done)

    # ------------------------------------------------ 키보드, 창

    def eventFilter(self, obj, e):
        if (e.type() != QEvent.KeyPress or self.pages.currentIndex() != 1 or not self.isActiveWindow()
                or isinstance(QApplication.focusWidget(), (QLineEdit, QPlainTextEdit, QAbstractSpinBox, QComboBox))):
            return False
        ctrl = bool(e.modifiers() & Qt.ControlModifier)
        # 한글 입력 상태에서도 같은 키로 동작하도록 실제 자판 위치도 본다
        key = {0x54: Qt.Key_T, 0x59: Qt.Key_Y, 0x52: Qt.Key_R, 0x4E: Qt.Key_N, 0x5A: Qt.Key_Z}.get(
            e.nativeVirtualKey() if sys.platform == "win32" else 0, e.key())
        if ctrl:
            act = {Qt.Key_Z: self.undo, Qt.Key_Left: lambda: self.nudge(-0.1),
                   Qt.Key_Right: lambda: self.nudge(0.1)}.get(key)
        else:
            act = {Qt.Key_Space: self.toggle_play, Qt.Key_T: self.tap, Qt.Key_Y: self.tap_end,
                   Qt.Key_R: self.replay, Qt.Key_N: self.next_review, Qt.Key_Delete: self.delete,
                   Qt.Key_Left: lambda: self.seek(self.now() - 2),
                   Qt.Key_Right: lambda: self.seek(self.now() + 2)}.get(key)
        if not act:
            return False
        if not e.isAutoRepeat() or key in (Qt.Key_Left, Qt.Key_Right):
            act()
        return True

    def dragEnterEvent(self, e):
        if not self.busy and any(u.toLocalFile().lower().endswith(VIDEO_EXT) for u in e.mimeData().urls()):
            e.acceptProposedAction()

    def dropEvent(self, e):
        self.open_video(next(u.toLocalFile() for u in e.mimeData().urls()
                             if u.toLocalFile().lower().endswith(VIDEO_EXT)))

    def closeEvent(self, e):
        if self.busy and QMessageBox.question(self, "종료", "작업 중입니다. 그만두고 닫을까요?") != QMessageBox.Yes:
            e.ignore()
        else:
            self.autosave()
            e.accept()
            os._exit(0)


def make_app():
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    app.setFont(QFont(ui.default_font(), 10))
    icon = Path(getattr(sys, "_MEIPASS", Path(__file__).parent)) / "icon.ico"
    for f in core.FONTS.values():
        QFontDatabase.addApplicationFont(str(core.FONT_DIR / f))
    app.setWindowIcon(QIcon(str(icon)))
    return app


def selftest(report):
    global AUTOSAVE
    """빌드 점검: exe 안에서 모든 부품이 실제로 동작하는지 확인한다(모델 다운로드 제외)."""
    lines = []
    try:
        import time
        import ctranslate2, faster_whisper, huggingface_hub, demucs.pretrained, ssl, hf_xet  # noqa
        from demucs.htdemucs import HTDemucs
        from faster_whisper.feature_extractor import FeatureExtractor
        lines.append(f"version {VERSION} from {__file__}")
        lines.append(f"import ok, int8={'int8' in ctranslate2.get_supported_compute_types('cpu')}")
        app = make_app()
        with tempfile.TemporaryDirectory(prefix="한글 폴더 ", ignore_cleanup_errors=True) as tmp:
            AUTOSAVE = Path(tmp) / "autosave"
            v, o = Path(tmp) / "영상 원본.mp4", Path(tmp) / "영상 결과.mp4"
            core.ffmpeg(["-f", "lavfi", "-i", "testsrc2=s=640x360:d=6", "-f", "lavfi", "-i", "sine=d=6",
                         "-shortest", v])
            audio = core.load_audio(v)
            net = HTDemucs(["drums", "bass", "other", "vocals"], channels=8, bottom_channels=0,
                           t_layers=1, t_heads=2)
            mono = core.to_16k(core.separate_vocals(audio, lambda p: None, net))
            lines.append(f"separate ok {audio.shape} -> {mono.shape}")
            lines.append(f"japanese ok {''.join(c for c, _ in core.units('弱い光'))}")
            lines.append(f"features ok {FeatureExtractor()(mono).shape}")
            seen = []
            core.burn(v, [core.Cue(0, 2.5, "Hello 자막")], o, core.Style(), seen.append)
            lines.append(f"burn ok {o.stat().st_size} {core.video_size(o)} progress={seen[-1:]}")
            if os.environ.get("SELFTEST_GPU"):
                if not gpu.installed():
                    gpu.install(lambda p: None)
                gpu.load_dlls()
                lines.append(f"gpu dlls ok {len(list(gpu.DLLS.iterdir()))}")
            w = Window()
            w.show()
            w.open_video(str(v))
            w.set_style(**PRESETS["명조"])
            w.set_cues([core.Cue(0.5, 2, "첫째 줄"), core.Cue(2, 4, "か弱い光が指差す先\n카요와이 히카리가 유비사스 사키\n가냘픈 빛이 가리키는 끝")])
            w.show_editor()
            w.player.play()
            end = time.time() + 6
            while time.time() < end and w.now() < 2.5:
                app.processEvents()
                time.sleep(.01)
            w.grab().save(report + ".png")
            lines.append(f"player pos={w.now():.2f} frame={w.view.image is not None} text={w.view.text} "
                         f"err={w.player.errorString()!r}")
            if w.view.image is None or w.now() < 1:
                raise RuntimeError("preview does not play")
            w.autosave()
            back = core.load_project(w.project)
            if not back or [c.text for c in back["cues"]] != [c.text for c in w.cues]:
                raise RuntimeError("autosave does not round-trip")
            lines.append("autosave ok")
            w.player.stop()
            w.player.setSource(QUrl())
        lines.append("PASS")
    except BaseException:
        lines.append(traceback.format_exc())
    Path(report).write_text("\n".join(lines), encoding="utf-8")


def log_crash(kind, error, tb):
    """화면 조작 중 생긴 예상 밖의 오류를 기록해 둔다. 창은 계속 쓸 수 있다."""
    gpu.log("[앱 오류] v" + VERSION + "\n" + "".join(traceback.format_exception(kind, error, tb)))


def main():
    sys.excepthook = log_crash
    if len(sys.argv) == 4 and sys.argv[1] == "--gpuprobe":
        code = 1
        try:
            gpu.run_probe(sys.argv[2], sys.argv[3])
            code = 0
        except Exception:
            gpu.log(traceback.format_exc())
        finally:
            os._exit(code)
    if len(sys.argv) == 3 and sys.argv[1] == "--selftest":
        selftest(sys.argv[2])
        os._exit(0)
    app = make_app()
    w = Window()
    w.show()
    QTimer.singleShot(3000, updater.started_ok)
    QTimer.singleShot(1000, w.check_update)
    try:
        import pyi_splash
        pyi_splash.close()
    except ImportError:
        pass
    app.exec()


if __name__ == "__main__":
    main()
