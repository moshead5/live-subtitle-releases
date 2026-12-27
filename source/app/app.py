"""라이브 자막 메이커: 라이브 영상 + 가사 -> 싱크 맞춘 자막 영상."""
import os
import re
import shutil
import sys

if sys.stdout is None:  # 창 전용 exe에는 콘솔이 없어 출력하는 라이브러리가 죽는다
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")

# Qt보다 먼저 불러와야 한다. 순서가 바뀌면 Windows에서 torch DLL 초기화가 실패할 수 있다.
import torch  # noqa: F401, I001

import base64
import faulthandler
import json
import tempfile
import threading
import time
import traceback
from dataclasses import asdict, replace
from pathlib import Path

from PySide6.QtCore import Q_ARG, QEvent, QMetaObject, Qt, QTimer, QTranslator, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QFont, QFontDatabase, QIcon
from PySide6.QtMultimedia import QAudio, QAudioFormat, QAudioOutput, QAudioSink, QMediaDevices, QMediaPlayer, QVideoSink
from PySide6.QtWidgets import (QMenu, QAbstractItemView, QAbstractSpinBox, QApplication, QCheckBox, QDoubleSpinBox,
                               QColorDialog, QComboBox, QFileDialog, QFrame,
                               QGridLayout, QHBoxLayout, QHeaderView, QInputDialog, QLabel, QLineEdit, QMainWindow,
                               QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QSlider, QSpinBox,
                               QScrollBar, QSplitter, QStackedWidget, QTabWidget, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

import numpy as np

import core
import gpu
import songs
import ui
import updater
from ui import fmt, parse
from version import VERSION

MODELS = {"빠름 (정확도 낮음)": "small", "보통 (추천)": "large-v3-turbo", "정확 (느림)": "large-v3"}
FORMATS = {"자동": 0, "한 줄씩": 1, "2줄 묶음 (원문+번역)": 2, "3줄 묶음 (원문+발음+번역)": 3}
TIMING = "small"  # 시간 확인용으로 함께 쓰는 모델
LANGS = {"한국어": "ko", "영어": "en", "일본어": "ja", "자동": None}
DEVICES = {"GPU 우선": True, "CPU만": False}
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


def friendly(e):
    """자주 나는 오류를 알아볼 수 있는 말로 바꾼다. 모르는 오류면 None."""
    names = " ".join(t.__name__ for t in type(e).__mro__) + " " + str(e)
    if re.search("ConnectError|ProxyError|ConnectTimeout|ReadTimeout|URLError|LocalEntryNotFound|getaddrinfo|"
                 "ConnectionError|NetworkError|OfflineMode", names):
        return "인터넷에서 AI 모델을 받지 못했습니다.\n인터넷 연결과 방화벽을 확인한 뒤 다시 시도하세요. 한 번 받은 뒤에는 인터넷이 없어도 됩니다."
    if isinstance(e, MemoryError) or "not enough memory" in names or "bad allocation" in names:
        return "메모리가 부족합니다. 다른 프로그램을 닫거나 정확도를 낮춰서 다시 시도하세요."
    if "No space left" in names or getattr(e, "errno", None) == 28:
        return "디스크 공간이 부족합니다."
    if isinstance(e, PermissionError) or "Permission denied" in names:
        return "파일을 쓸 수 없습니다. 다른 프로그램에서 열려 있는지, 저장할 수 있는 폴더인지 확인하세요."
    if isinstance(e, FileNotFoundError) or "No such file or directory" in names:
        return "파일이나 폴더를 찾을 수 없습니다. 옮기거나 지우지 않았는지 확인하세요."
    return None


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


class Player(QMediaPlayer):
    """재생, 멈춤, 이동을 Qt 이벤트로 넘겨서 실행하는 플레이어.

    PySide의 setPosition 등은 끝날 때까지 파이썬 전체를 붙잡은 채 재생 스레드를 기다린다. 그때 그 스레드가
    파이썬을 기다리면 서로 기다리다 앱이 굳는다. 이벤트로 넘기면 파이썬을 놓아 준 상태에서 실행된다.
    """

    def __init__(self, parent):
        super().__init__(parent)
        self.wanted, self.asked = None, 0

    def later(self, name, *args):
        QMetaObject.invokeMethod(self, name, Qt.QueuedConnection, *args)

    def want(self, state):
        """요청이 실행되기 전에 상태를 물어도 요청한 상태로 답한다."""
        self.wanted, self.asked = state, self.asked + 1
        QTimer.singleShot(0, lambda n=self.asked: self.forget(n))

    def forget(self, n):
        if n == self.asked:
            self.wanted = None

    def setSource(self, url):
        self.later("setSource", Q_ARG(QUrl, url))

    def setPosition(self, ms):
        self.later("setPosition", Q_ARG("qlonglong", int(ms)))

    def play(self):
        self.later("play")
        self.want(QMediaPlayer.PlayingState)

    def pause(self):
        self.later("pause")
        self.want(QMediaPlayer.PausedState)

    def stop(self):
        self.later("stop")
        self.want(QMediaPlayer.StoppedState)

    def playbackState(self):
        return super().playbackState() if self.wanted is None else self.wanted


class Window(QMainWindow):
    status = Signal(str, object)
    finished = Signal(object, object, object)
    update_found = Signal(object, object, bool)
    peaks_ready = Signal(object, object)
    job_state = Signal(int, str, bool)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("라이브 자막 메이커")
        self.resize(1320, 880)
        self.setMinimumSize(1200, 760)
        self.setAcceptDrops(True)
        self.video = None
        self.cues, self.undo_stack, self.redo_stack = [], [], []
        self.style_key, self.style_at = None, 0.0
        self.busy = self.cancel = self.filling = False
        self.prefix = self.gpu_note = ""
        self.vocals = None                  # 이번에 뽑아 둔 목소리(16kHz). 다시 맞추기에 쓴다
        self.opened = time.monotonic()
        self.whisper = {}                   # {(모델 이름, 장치): 모델}
        self.designs, self.fast, self.volume, self.no_dml = {}, True, 100, False
        self.frames, self.scrub_sound, self.fps = True, True, 30.0
        self.scrub_pcm, self.scrub_sink, self.scrub_dev, self.scrub_last = None, None, None, -1
        self.scrub_rest = 0.0               # 소리 장치 오류가 나면 이 시각까지 쉬었다가 다시 해 본다
        self.dml_wanted = False
        self.project = self.last_saved = self.recent_video = None
        self.has_saved_cues = False
        self.style_ = core.Style(font=ui.default_font())
        self.dark = True
        self.load_settings()

        self.pages = QStackedWidget()
        self.pages.addWidget(self.build_setup())
        self.pages.addWidget(self.build_editor())
        self.pages.addWidget(self.build_batch())
        self.pages.addWidget(self.build_live())
        root = QWidget()
        lay = QVBoxLayout(root)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.addLayout(self.build_top())
        lay.addWidget(self.build_banner())
        lay.addWidget(self.pages, 1)
        lay.addLayout(self.build_status())
        self.setCentralWidget(root)

        self.player = Player(self)
        self.audio = QAudioOutput(self)
        self.player.setAudioOutput(self.audio)
        self.set_volume(self.volume)
        self.sink = QVideoSink(self)
        self.player.setVideoSink(self.sink)
        self.sink.videoFrameChanged.connect(self.view.set_frame)
        self.live_player = Player(self)  # 라이브 나누기 화면의 미리보기
        self.live_audio = QAudioOutput(self)
        self.live_audio.setVolume((self.volume / 100) ** 2)
        self.live_player.setAudioOutput(self.live_audio)
        self.live_sink = QVideoSink(self)
        self.live_player.setVideoSink(self.live_sink)
        self.live_sink.videoFrameChanged.connect(self.live_view.set_frame)
        self.live_player.positionChanged.connect(self.on_live_position)
        self.live_player.playbackStateChanged.connect(lambda *_: self.update_buttons())
        self.player.durationChanged.connect(self.on_duration)
        self.player.playbackStateChanged.connect(self.on_state)
        self.player.errorOccurred.connect(lambda *_: self.player_error())
        self.devices = QMediaDevices(self)
        self.devices.audioOutputsChanged.connect(self.follow_speaker)
        self.target, self.target_until, self.resume = None, 0.0, False
        self.scrub_timer = QTimer(self, interval=80, singleShot=True)
        self.scrub_timer.timeout.connect(self.scrub_step)
        self.timer = QTimer(self, interval=33)
        self.timer.timeout.connect(self.tick)
        self.timer.start()

        self.save_timer = QTimer(self, interval=2000)
        self.save_timer.timeout.connect(self.autosave)
        self.save_timer.timeout.connect(self.save_lists)
        self.save_timer.start()
        self.show_recent()

        self.status.connect(self.set_status)
        self.finished.connect(self.on_finished)
        self.update_found.connect(self.on_update)
        self.job_state.connect(self.on_job_state)
        self.peaks_ready.connect(self.on_peaks)
        QApplication.instance().installEventFilter(self)
        self.apply_theme()
        self.sync_style_widgets()
        self.apply_timefmt()
        self.refresh()
        self.load_lists()
        self.refresh_jobs(0)
        n = len(self.jobs)
        self.set_status("영상을 고르고 가사를 붙여 넣으세요."
                        + (f" 지난번 '여러 곡 작업' 목록 {n}곡도 그대로 있습니다." if n else ""), 0)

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
        self.b_batch = self.button("여러 곡 작업", self.show_batch)
        row.addWidget(self.b_batch)
        self.b_live = self.button("라이브 나누기", self.show_live, "라이브 풀영상에서 노래 부분만 곡마다 잘라 냅니다.")
        row.addWidget(self.b_live)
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
            if not info["full"] and not manual and self.untouched():
                # 켠 직후 아직 아무것도 안 했다면, 물어보지 않고 바로 새 버전으로 다시 켠다
                self.set_status(f"새 버전 v{info['version']}을 적용하는 중입니다. 잠시 뒤 다시 열립니다.", 0)
                QTimer.singleShot(300, self.apply_update)
                return
            head = (f"새 버전 v{info['version']}이 있습니다. 부품이 바뀌어 약 400MB를 받아야 합니다." if info["full"]
                    else f"새 버전 v{info['version']}을 받았습니다. 다시 시작하면 적용됩니다.")
            self.l_update.setText(f"{head}\n{str(info.get('notes', ''))[:300]}".strip())
            self.b_update.setText("받아서 설치" if info["full"] else "지금 다시 시작")
            self.banner.show()

    def untouched(self):
        return (time.monotonic() - self.opened < 120 and not self.busy and not self.video
                and self.pages.currentIndex() == 0 and not self.t_lyrics.toPlainText().strip())

    def apply_update(self):
        if self.busy:
            QMessageBox.information(self, "작업 중", "지금 작업이 끝난 뒤 다시 눌러 주세요.")
            return

        def go(_=None):
            self.autosave()
            self.save_lists()
            core.shutdown()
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
        self.view.line_moved.connect(lambda role, v: self.set_style(**{role + "_y": v}))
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
        row.addWidget(self.button("1초 전부터", self.replay, "선택한 줄의 1초 전부터 재생합니다. (R)"))
        row.addWidget(self.l_time, 1)
        row.addWidget(label("소리", "dim"))
        self.s_volume = QSlider(Qt.Horizontal, minimum=0, maximum=100, value=self.volume)
        self.s_volume.setFixedWidth(64)
        self.s_volume.setFocusPolicy(Qt.NoFocus)
        self.s_volume.setToolTip("미리보기 소리 크기. 저장하는 영상에는 영향이 없습니다.")
        self.s_volume.valueChanged.connect(self.set_volume)
        row.addWidget(self.s_volume)
        row.addWidget(self.c_rate)
        left.addLayout(row)

        # 오른쪽: 싱크 찍기, 자막 목록, 저장
        right = QVBoxLayout()
        head = QHBoxLayout()
        self.l_list = label("", "head")
        head.addWidget(self.l_list, 1)
        self.b_review = self.button("다음 확인할 줄 (N)", self.next_review, "다음 노란 줄로 가서 1초 전부터 재생합니다.")
        self.b_ok = self.button("확인 완료 (O)", self.mark_ok, "고칠 것이 없으면 노란 표시를 지우고 다음 노란 줄로 갑니다.")
        head.addWidget(self.b_review)
        head.addWidget(self.b_ok)
        right.addLayout(head)

        self.table = ui.CueTable(0, 4)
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
        self.t_cue.setMinimumHeight(46)
        self.t_cue.setMaximumHeight(84)
        self.t_cue.textChanged.connect(self.on_cue_text)
        self.editing = None  # 되돌리기 기록을 이미 남긴 자막
        right.addWidget(self.t_cue, 0)
        self.table.setMinimumHeight(150)

        tap = QHBoxLayout()
        self.b_tap = self.button("지금 시작 (T)", self.tap, "재생 중 줄이 시작될 때 누르세요. 다음 줄로 자동으로 넘어갑니다.", "primary")
        self.b_tap_end = self.button("지금 끝 (Y)", self.tap_end, "선택한 줄을 지금 끝냅니다.")
        self.b_back = self.button("-0.1초", lambda: self.nudge(-0.1), "Ctrl+←")
        self.b_fwd = self.button("+0.1초", lambda: self.nudge(0.1), "Ctrl+→")
        self.b_redo = self.button("다시 맞추기", self.redo,
                                  "선택한 줄만 노래를 다시 듣고 시간을 맞춥니다. 글자와 다른 줄은 그대로입니다.")
        for b in (self.b_tap, self.b_tap_end, self.b_back, self.b_fwd, self.b_redo):
            tap.addWidget(b)
        tap.addStretch(1)
        right.addLayout(tap)
        ops = QHBoxLayout()
        self.b_add = self.button("줄 추가", self.add)
        self.b_del = self.button("줄 삭제", self.delete, "Delete")
        self.b_undo = self.button("되돌리기", self.undo, "Ctrl+Z. 자막과 디자인 바꾼 것을 되돌립니다.")
        self.b_undo2 = self.button("다시 실행", self.undo_undo, "Ctrl+Y. 되돌린 것을 다시 실행합니다.")
        self.b_merge = self.button("합치기", self.merge, "여러 줄을 선택해 한 자막으로 합칩니다. (Ctrl 또는 Shift로 선택)")
        for b in (self.b_add, self.b_del, self.b_merge):
            ops.addWidget(b)
        ops.addStretch(1)
        self.b_save = self.button("작업 저장", self.manual_save,
                                  "지금 자막과 디자인을 저장본으로 따로 남깁니다 (Ctrl+S). 자동 저장은 2초마다 따로 됩니다.")
        self.b_saves = self.button("저장본", self.show_saves, "Ctrl+S로 남긴 저장본으로 되돌립니다.")
        self.b_srt = self.button("SRT 저장", self.save_srt)
        self.b_burn = self.button("자막 영상 저장", self.burn, name="primary")
        ops.addWidget(self.b_srt)
        ops.addWidget(self.b_burn)
        right.addLayout(ops)

        tabs = QTabWidget()
        corner = QWidget()  # 자막과 디자인에 모두 쓰는 것은 두 탭에서 다 보이게 탭 옆에 둔다
        both = QHBoxLayout(corner)
        both.setContentsMargins(0, 0, 0, 2)
        both.setSpacing(6)
        for b in (self.b_undo, self.b_undo2, self.b_save, self.b_saves):
            both.addWidget(b)
        tabs.setCornerWidget(corner, Qt.TopRightCorner)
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
        self.b_all_back = self.button("0.1초 일찍", lambda: self.shift_all(-self.step()), "모든 자막을 앞당깁니다.")
        self.b_all_fwd = self.button("0.1초 늦게", lambda: self.shift_all(self.step()), "모든 자막을 늦춥니다.")
        row.addWidget(self.b_all_back)
        row.addWidget(self.b_all_fwd)
        row.addStretch(1)
        self.line = ui.Timeline()
        for text, slot, tip in (("축소", lambda: self.line.zoom(1 / 1.6), "Ctrl+휠"),
                                ("확대", lambda: self.line.zoom(1.6), "Ctrl+휠"),
                                ("전체 보기", self.line.zoom_fit, "")):
            row.addWidget(self.button(text, slot, tip))
        self.c_timefmt = QComboBox()
        self.c_timefmt.addItems(["초로 보기", "프레임으로 보기"])
        self.c_timefmt.setToolTip("프레임: 시:분:초:프레임 (프리미어와 같은 방식)\n←/→: 1프레임 이동, Shift+←/→: 5프레임 이동")
        self.c_timefmt.setCurrentIndex(int(self.frames))
        self.c_timefmt.currentIndexChanged.connect(lambda i: self.set_frames(bool(i)))
        self.k_scrub = QCheckBox("끌 때 소리")
        self.k_scrub.setToolTip("멈춘 상태에서 프레임을 옮기거나 타임라인을 끌 때 그 자리의 소리를 짧게 들려줍니다.")
        self.k_scrub.setChecked(self.scrub_sound)
        self.k_scrub.toggled.connect(self.set_scrub_sound)
        row.addWidget(self.c_timefmt)
        row.addWidget(self.k_scrub)
        col.addLayout(row)
        self.line.seek.connect(self.scrub)
        self.line.scrub_started.connect(self.on_scrub_start)
        self.line.scrub_done.connect(self.on_scrub_done)
        self.line.picked.connect(self.on_pick)
        self.line.boxed.connect(self.on_box)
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
        self.s_size = QSpinBox(minimum=40, maximum=250, singleStep=5, suffix="%")
        self.s_size.setButtonSymbols(QAbstractSpinBox.NoButtons)
        self.s_size.valueChanged.connect(self.on_size)
        self.c_unit = QComboBox()
        self.c_unit.addItems(["%", "px"])
        self.c_unit.setToolTip("%: 영상 크기 대비(영상마다 같은 비율로 보입니다)\n"
                               "px: 영상의 실제 픽셀(1080p 영상이면 세로 1080 중 몇 픽셀인지)\n"
                               "px로 바꾸면 원문, 발음 줄도 픽셀로 따로 정합니다.")
        self.c_unit.currentTextChanged.connect(self.on_unit)
        size_row = QHBoxLayout()
        size_row.setSpacing(4)
        size_row.addWidget(self.s_size, 1)
        size_row.addWidget(self.c_unit)
        self.s_outline = self.spin(0, 20, 1, "outline")
        self.s_margin = QDoubleSpinBox(minimum=0.0, maximum=90.0, singleStep=0.1, decimals=1, suffix="%")
        self.s_margin.setButtonSymbols(QAbstractSpinBox.NoButtons)
        self.s_margin.setToolTip("화면 아래에서 떨어진 높이. 0.1% 단위로 입력하거나 마우스 휠로 바꿉니다.\n"
                                 "1080p 영상에서 0.1%는 약 1픽셀입니다. 영상의 자막을 직접 끌어도 됩니다.")
        self.s_margin.valueChanged.connect(lambda v: self.set_style(margin=round(v, 1)))
        g.addWidget(label("크기"), 2, 0)
        g.addLayout(size_row, 2, 1)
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
        for w, role in ((self.s_orig, "orig"), (self.s_pron, "pron")):
            w.valueChanged.disconnect()
            w.valueChanged.connect(lambda v, r=role: self.on_line_size(r, v))
        g.addWidget(label("원문"), 4, 0)
        g.addWidget(self.s_orig, 4, 1)
        g.addWidget(label("발음"), 4, 2)
        g.addWidget(self.s_pron, 4, 3)
        self.l_line_size = label("번역 대비 크기", "dim")
        g.addWidget(self.l_line_size, 4, 4, 1, 2)
        # 줄마다 색: 원문, 발음 줄만 따로 정하고, 번역(그 외 모든 자막)은 위의 글자색/테두리색을 쓴다
        tip = ("일본어처럼 원문, 발음, 번역이 함께 있는 자막에서 이 줄의 색을 따로 정합니다.\n"
               "정하지 않으면 위의 글자색, 테두리색을 따릅니다. 번역 줄은 위의 색을 씁니다.")
        self.b_line_colors = {}
        line_row = QHBoxLayout()
        line_row.setSpacing(6)
        for key, text in (("orig_color", "원문 글자"), ("orig_outline", "원문 테두리"),
                          ("pron_color", "발음 글자"), ("pron_outline", "발음 테두리")):
            b = self.button(text, lambda k=key: self.pick(k), tip)
            self.b_line_colors[key] = b
            line_row.addWidget(b)
        self.b_line_same = self.button("같게", self.same_line_colors, "원문, 발음 줄도 위의 글자색, 테두리색을 따르게 되돌립니다.")
        line_row.addWidget(self.b_line_same)
        line_row.addStretch(1)
        g.addWidget(label("줄별 색"), 5, 0)
        g.addLayout(line_row, 5, 1, 1, 5)
        g.setColumnStretch(1, 1)
        g.setColumnStretch(3, 1)
        self.c_design = QComboBox()
        self.c_design.setPlaceholderText("저장한 디자인 없음")
        self.c_design.setToolTip("고르면 저장해 둔 글꼴, 색, 크기, 높이가 한꺼번에 적용됩니다.")
        self.c_design.activated.connect(lambda _: self.use_design())
        self.b_design_del = self.button("지우기", self.delete_design)
        # 줄별 높이: 원문, 발음 줄만 따로 위아래로 옮긴다(번역 줄은 위의 '높이')
        self.s_orig_y, self.s_pron_y = [QDoubleSpinBox(minimum=-50.0, maximum=50.0, singleStep=0.1, decimals=1,
                                                       suffix="%") for _ in range(2)]
        for w, role in ((self.s_orig_y, "orig"), (self.s_pron_y, "pron")):
            w.setButtonSymbols(QAbstractSpinBox.NoButtons)
            w.setToolTip("이 줄만 위로 올립니다(음수면 아래로). 영상 높이 대비 %, 0.1 단위입니다.\n"
                         "미리보기에서 Ctrl을 누른 채 이 줄을 끌어도 됩니다.")
            w.valueChanged.connect(lambda v, r=role: self.set_style(**{r + "_y": round(v, 1)}))
        g.addWidget(label("줄별 높이"), 6, 0)
        y_row = QHBoxLayout()
        y_row.setSpacing(6)
        for text, w in (("원문", self.s_orig_y), ("발음", self.s_pron_y)):
            y_row.addWidget(label(text, "dim"))
            y_row.addWidget(w, 1)
        y_row.addWidget(label("Ctrl+끌기로도 됩니다", "dim"))
        g.addLayout(y_row, 6, 1, 1, 5)
        g.addWidget(label("내 디자인"), 7, 0)
        g.addWidget(self.c_design, 7, 1, 1, 3)
        g.addWidget(self.button("지금 것 저장", self.save_design), 7, 4)
        g.addWidget(self.b_design_del, 7, 5)
        self.k_fast = QCheckBox("영상 저장할 때 그래픽카드 쓰기 (빠름)")
        self.k_fast.setToolTip("NVIDIA, 인텔, AMD 중 되는 것을 찾아 씁니다. 안 되면 CPU로 저장합니다.\n"
                               "끄면 느리지만 같은 화질에서 파일이 더 작습니다.")
        self.k_fast.setChecked(self.fast)
        self.k_fast.toggled.connect(self.set_fast)
        g.addWidget(self.k_fast, 8, 0, 1, 6)
        g.setRowStretch(9, 1)
        self.list_designs()
        return box

    def set_fast(self, on):
        self.fast = on
        self.save_settings()

    def list_designs(self, current=None):
        self.c_design.clear()
        self.c_design.addItems(sorted(self.designs))
        self.c_design.setCurrentIndex(self.c_design.findText(current) if current else -1)
        self.b_design_del.setEnabled(self.c_design.currentIndex() >= 0)

    def use_design(self):
        name = self.c_design.currentText()
        if name in self.designs:
            self.set_style(**{**dict.fromkeys(self.b_line_colors, ""), "px": 0, "orig_px": 0, "pron_px": 0,
                              "orig_y": 0.0, "pron_y": 0.0, **self.designs[name]})
        self.b_design_del.setEnabled(name in self.designs)

    def save_design(self):
        name, ok = QInputDialog.getText(self, "디자인 저장", "이름 (예: 채널 이름)", text=self.c_design.currentText())
        name = name.strip()[:40]
        if not ok or not name:
            return
        if name in self.designs and QMessageBox.question(
                self, "디자인 저장", f"'{name}'이(가) 이미 있습니다. 바꿀까요?") != QMessageBox.Yes:
            return
        self.designs[name] = asdict(self.style_)
        self.list_designs(name)
        self.save_settings()

    def delete_design(self):
        name = self.c_design.currentText()
        if name in self.designs and QMessageBox.question(
                self, "디자인 지우기", f"'{name}'을(를) 지울까요?") == QMessageBox.Yes:
            del self.designs[name]
            self.list_designs()
            self.save_settings()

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
        key, now = tuple(sorted(kw)), time.monotonic()
        if key != self.style_key or now - self.style_at > 1.0:  # 끌거나 이어서 입력한 것은 되돌리기 한 번으로
            self.snapshot()
            self.editing = None
        self.style_key, self.style_at = key, now
        self.put_style(kw)
        self.update_buttons()

    def put_style(self, kw):
        """되돌리기에 남기지 않고 디자인을 바꾼다."""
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
        px = s.px > 0
        self.c_unit.setCurrentText("px" if px else "%")
        self.s_size.setRange(8, 400) if px else self.s_size.setRange(40, 250)
        self.s_size.setSingleStep(2 if px else 5)
        self.s_size.setSuffix("px" if px else "%")
        for w in (self.s_orig, self.s_pron):
            w.setRange(4, 400) if px else w.setRange(30, 150)
            w.setSingleStep(1 if px else 5)
            w.setSuffix("px" if px else "%")
        self.l_line_size.setText("영상 픽셀 크기" if px else "번역 대비 크기")
        for w, v in ((self.s_size, s.px if px else s.size), (self.s_outline, s.outline), (self.s_margin, s.margin),
                     (self.s_orig_y, s.orig_y), (self.s_pron_y, s.pron_y),
                     (self.s_orig, core.line_px(s, "orig") if px else s.orig),
                     (self.s_pron, core.line_px(s, "pron") if px else s.pron)):
            w.setValue(v)
        for b, c in ((self.b_color, s.color), (self.b_ocolor, s.outline_color)):
            b.setStyleSheet(f"border-bottom: 4px solid {c};")
        for key, b in self.b_line_colors.items():  # 따로 정한 색은 굵은 밑줄, 따르는 색은 점선
            own = getattr(s, key)
            c = own or (s.outline_color if key.endswith("outline") else s.color)
            b.setStyleSheet(f"border-bottom: 4px {'solid' if own else 'dotted'} {c};")
        self.b_line_same.setEnabled(any(getattr(s, k) for k in self.b_line_colors))
        self.filling = False
        self.view.update()

    def video_px(self):
        """지금 영상의 크기. 영상이 없으면 1080p로 본다."""
        w, h = self.view.size_px
        return (w, h) if w > 0 and h > 0 else (1920, 1080)

    def on_size(self, v):
        if self.c_unit.currentText() == "px":
            self.set_style(px=v)
        else:
            self.set_style(size=v, px=0)

    def on_unit(self, unit):
        """단위를 바꿔도 지금 보이는 크기는 그대로 둔다."""
        if self.filling:
            return
        s = self.style_
        now = core.font_px(self.video_px(), s)
        if unit == "px":
            px = max(8, round(now))
            self.set_style(px=px, orig_px=max(4, round(now * s.orig / 100)), pron_px=max(4, round(now * s.pron / 100)))
        else:
            # 원문, 발음은 지금 보이는 비율을 %로 옮긴다
            ratio = {r: core.line_scales_px(s, r) for r in ("orig", "pron")}
            self.set_style(size=core.size_as_percent(self.video_px(), now), px=0, orig_px=0, pron_px=0,
                           orig=max(30, min(150, round(ratio["orig"] * 100))),
                           pron=max(30, min(150, round(ratio["pron"] * 100))))

    def on_line_size(self, role, v):
        """원문/발음 크기. px 단위면 픽셀로, 아니면 번역 대비 %로 정한다."""
        if self.style_.px > 0:
            self.set_style(**{role + "_px": v})
        else:
            self.set_style(**{role: v})

    def same_line_colors(self):
        self.set_style(**dict.fromkeys(self.b_line_colors, ""))

    def pick(self, key):
        s = self.style_
        now = getattr(s, key) or (s.outline_color if key.endswith("outline") else s.color)
        c = QColorDialog.getColor(QColor(now), self, "색 선택")
        if c.isValid():
            self.set_style(**{key: c.name()})

    def load_settings(self):
        try:
            d = json.loads(SETTINGS.read_text(encoding="utf-8"))
            self.dark = bool(d["dark"])
            base = asdict(self.style_)

            def clean(x):
                return {k: type(v)(x.get(k, v)) for k, v in base.items()}
            self.style_ = core.Style(**clean(d["style"]))
            self.fast = bool(d.get("fast", True))
            self.volume = max(0, min(100, int(d.get("volume", 100))))
            self.no_dml = bool(d.get("no_dml", False))
            self.frames = bool(d.get("frames", True))
            self.scrub_sound = bool(d.get("scrub_sound", True))
            self.designs = {str(n): clean(x) for n, x in d.get("designs", {}).items()}
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            pass

    def save_settings(self):
        try:
            SETTINGS.parent.mkdir(parents=True, exist_ok=True)
            SETTINGS.write_text(json.dumps({"dark": self.dark, "style": asdict(self.style_), "fast": self.fast, "volume": self.volume, "no_dml": self.no_dml,
                                            "frames": self.frames, "scrub_sound": self.scrub_sound,
                                            "designs": self.designs},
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
                self.finished.emit(None, None, friendly(e) or str(e))
            except Exception as e:
                log = Path(tempfile.gettempdir()) / "live_subtitle_error.log"
                log.write_text(traceback.format_exc(), encoding="utf-8")
                why = friendly(e) or f"{type(e).__name__}: {str(e)[:500]}"
                self.finished.emit(None, None, f"{why}\n\n자세한 기록: {log}")
        threading.Thread(target=target, daemon=True).start()

    def report(self, text, percent=None):
        """작업 스레드에서 호출. 취소 요청이 있으면 여기서 멈춘다."""
        if self.cancel:
            raise Cancelled
        self.status.emit(self.prefix + text, percent)

    def request_cancel(self):
        self.cancel = True
        self.b_cancel.setEnabled(False)
        self.set_status("취소하는 중입니다. 지금 단계가 끝나면 멈춥니다.", None)

    def on_finished(self, done, result, error):
        self.busy, self.prefix = False, ""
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
        page = self.pages.currentIndex()
        self.b_page.setEnabled(page >= 2 or bool(self.video) and (has or page == 1))
        self.b_page.setText("가사 입력으로" if page == 1 or page >= 2 and not has else "편집으로")
        self.b_batch.setEnabled(page != 2)
        self.b_live.setEnabled(page != 3)
        self.update_live_buttons()
        r = self.t_jobs.currentRow()
        picked = 0 <= r < len(self.jobs)
        self.b_job_add.setEnabled(idle)
        self.b_job_del.setEnabled(idle and picked)
        self.b_job_clear.setEnabled(idle and any(j["done"] for j in self.jobs))
        self.b_job_open.setEnabled(idle and picked and self.jobs[r]["done"])
        self.t_job.setEnabled(idle and picked)
        self.k_job_burn.setEnabled(idle)
        self.b_job_run.setEnabled(idle and any(j["lyrics"].strip() and not j["done"] for j in self.jobs))
        self.b_cancel.setVisible(self.busy)
        self.b_cancel.setEnabled(not self.cancel)
        for b in (self.b_srt, self.b_burn):
            b.setEnabled(idle and has)
        for b in (self.b_tap, self.b_tap_end, self.b_back, self.b_fwd, self.b_del, self.b_redo):
            b.setEnabled(idle and row >= 0)
        self.b_ok.setEnabled(idle and any(self.cues[r].review for r in self.rows()))
        self.b_review.setEnabled(idle and any(c.review for c in self.cues))
        self.b_merge.setEnabled(idle and len(self.rows()) > 1)
        self.t_cue.setEnabled(idle and row >= 0)
        self.b_undo.setEnabled(idle and bool(self.undo_stack))
        self.b_undo2.setEnabled(idle and bool(self.redo_stack))
        self.b_save.setEnabled(idle)
        self.b_saves.setEnabled(idle)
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
        if not self.video or self.line.press:
            return
        if not self.cues:  # 만들기 전의 가사도 저장한다. 단, 자막이 든 저장본을 덮어쓰지는 않는다
            if not self.t_lyrics.toPlainText().strip() or self.has_saved_cues:
                return
        cues = [[round(float(c.start), 3), round(float(c.end), 3), c.text, c.review] for c in self.cues]
        lyrics = self.t_lyrics.toPlainText()
        now = (cues, lyrics, asdict(self.style_))
        if now == self.last_saved:
            return
        try:
            core.save_project(self.project, self.project_data(self.video, self.cues, lyrics, self.now(),
                                                              self.line.voice))
        except OSError as e:
            self.l_saved.setText(f"자동 저장 실패: {e.strerror or e}")
            return
        self.last_saved = now
        self.has_saved_cues = bool(cues)
        self.l_saved.setText(time.strftime("자동 저장됨 %H:%M:%S"))

    KEEP_SAVES = 30

    def manual_save(self):
        """자동 저장과 별개로, 지금 상태를 시각이 붙은 저장본으로 남긴다. 나중에 '저장본'에서 되돌릴 수 있다."""
        if not self.video or not self.project:
            self.set_status("영상을 먼저 여세요.", 0)
            return
        lyrics = self.t_lyrics.toPlainText()
        if not self.cues and not lyrics.strip():
            self.set_status("저장할 가사나 자막이 없습니다.", 0)
            return
        data = self.project_data(self.video, self.cues, lyrics, self.now(), None)
        folder = self.project.with_suffix(".saves")
        try:
            name = time.strftime("%Y%m%d-%H%M%S") + f"-{int(time.time() * 1000) % 1000:03d}.json"
            core.save_project(folder / name, data)
            if self.cues or not self.has_saved_cues:
                self.last_saved = None
                self.autosave()
            for f in sorted(folder.glob("*.json"), reverse=True)[self.KEEP_SAVES:]:
                f.unlink()
        except OSError as e:
            self.l_saved.setText(f"저장 실패: {e.strerror or e}")
            self.set_status(f"저장하지 못했습니다: {e.strerror or e}", 0)
            return
        stamp = time.strftime("%H:%M:%S")
        self.l_saved.setText(f"저장됨 {stamp}")
        self.set_status(f"저장했습니다 ({stamp}). '저장본'에서 이 상태로 언제든 되돌릴 수 있습니다.", 0)
        self.update_buttons()

    def saves(self):
        if not self.project:
            return []
        out = []
        for f in sorted(self.project.with_suffix(".saves").glob("*.json"), reverse=True):
            d = core.load_project(f)
            if d:
                out.append(d)
        return out

    def show_saves(self):
        items = self.saves()
        menu = QMenu(self)
        if not items:
            menu.addAction("아직 저장본이 없습니다. Ctrl+S로 남기세요.").setEnabled(False)
        for d in items:
            when = time.strftime("%m월 %d일 %H:%M:%S", time.localtime(d["time"]))
            what = f"자막 {len(d['cues'])}줄" if d["cues"] else "가사만"
            menu.addAction(f"{when}  ·  {what}").triggered.connect(lambda _=False, d=d: self.load_save(d))
        menu.exec(self.b_saves.mapToGlobal(self.b_saves.rect().bottomLeft()))

    def load_save(self, d):
        if self.busy:
            return
        self.snapshot(lyrics=True)
        self.put_style(self.saved_style(d))
        if d["cues"]:
            self.cues = [replace(c) for c in d["cues"]]
            self.t_lyrics.setPlainText(d["lyrics"])
            self.show_editor()
            self.refresh(0)
            self.seek(d["pos"])
        else:
            self.t_lyrics.setPlainText(d["lyrics"])
        when = time.strftime("%H:%M:%S", time.localtime(d["time"]))
        self.set_status(f"{when}에 저장한 상태로 되돌렸습니다. 마음에 안 들면 되돌리기(Ctrl+Z)를 누르세요.", 0)
        self.update_buttons()

    def project_data(self, video, cues, lyrics, pos, voice, style=None):
        if voice is not None:
            voice = base64.b64encode((np.clip(voice, 0, 1) * 255).astype(np.uint8).tobytes()).decode()
        return {"version": VERSION, "time": time.time(), "video": str(video), "lyrics": lyrics, "pos": pos,
                "cues": [[round(float(c.start), 3), round(float(c.end), 3), c.text, c.review] for c in cues],
                "voice": voice or "", "style": asdict(style or self.style_)}

    def saved_style(self, d):
        """저장된 디자인. 예전 버전에서 저장해 없거나 깨졌으면 빈 것(지금 디자인을 그대로 쓴다)."""
        try:
            return {k: type(v)(d["style"].get(k, v)) for k, v in asdict(core.Style(font=self.style_.font)).items()}
        except (KeyError, TypeError, ValueError, AttributeError):
            return {}

    def recent(self):
        """영상 파일이 아직 있는 가장 최근 작업. 오래된 것은 정리한다."""
        try:
            files = sorted(AUTOSAVE.glob("*.json"), key=lambda f: f.stat().st_mtime, reverse=True)
            for f in files[KEEP_PROJECTS:]:
                f.unlink()
                shutil.rmtree(f.with_suffix(".saves"), ignore_errors=True)
                f.with_suffix(".vox.npy").unlink(missing_ok=True)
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
            self.b_recent.setToolTip(f"{Path(d['video']).name}, "
                                     + (f"자막 {len(d['cues'])}줄" if d["cues"] else "가사만 저장됨"))

    def open_recent(self):
        self.open_video(self.recent_video, restore=True)

    def restore(self, d):
        self.t_lyrics.setPlainText(d["lyrics"])
        self.put_style(self.saved_style(d))
        if d["voice"]:
            try:
                self.line.voice = np.frombuffer(base64.b64decode(d["voice"]), np.uint8).astype(np.float32) / 255
            except ValueError:
                pass
        if not d["cues"]:
            self.set_status("붙여 넣었던 가사를 불러왔습니다.", 0)
            return
        for c in d["cues"] if updater.number(d["version"]) < (1, 8, 2) else ():
            c.text = "\n".join(core.merge_same(c.text.split("\n")))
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
        had_cues = bool(self.video and self.cues)
        try:
            project = core.project_path(AUTOSAVE, path)
            size = core.video_size(path)
        except Exception:
            QMessageBox.critical(self, "오류", "이 영상을 열 수 없습니다. 다른 파일로 시도하세요.")
            return
        was_tall = self.view.size_px[0] < self.view.size_px[1]
        tall = size[0] < size[1]
        self.video = Path(path)
        self.project, self.last_saved, self.vocals = project, None, None
        self.l_saved.setText("")
        self.b_recent.hide()
        self.view.size_px, self.view.image, self.view.message = size, None, ""
        self.l_video.setText(self.video.name)
        self.l_drop.setText(f"{self.video.name}\n{size[0]}×{size[1]}")
        self.player.setSource(QUrl.fromLocalFile(str(self.video)))
        self.player.pause()
        if tall != was_tall:
            self.put_style(dict(margin=18.0 if tall else 7.0))  # 세로 영상은 앱 버튼을 피해 위로
        if had_cues:  # 앞 영상의 가사가 새 영상에 섞이지 않게 비운다(앞 작업은 저장되어 있다)
            self.t_lyrics.clear()
        self.set_cues([])
        self.load_waveform()
        self.pages.setCurrentIndex(0)
        self.update_buttons()
        self.set_status("가사를 붙여 넣고 '자막 만들기'를 누르세요.", 0)
        saved = core.load_project(project)
        self.has_saved_cues = bool(saved and saved["cues"])
        if saved and not restore:
            when = time.strftime("%m월 %d일 %H:%M", time.localtime(saved["time"]))
            restore = QMessageBox.question(
                self, "이어서 편집", ("이 영상에 쓰던 가사가 있습니다." if not saved["cues"] else
                                        f"이 영상에서 편집하던 자막 {len(saved['cues'])}줄이 있습니다.") + f" ({when})\n"
                "이어서 편집할까요?") == QMessageBox.Yes
            if not restore:  # 새로 시작해도 예전 작업은 한 벌 남겨 둔다
                try:
                    os.replace(project, project.with_suffix(".bak"))
                    self.has_saved_cues = False
                except OSError:
                    pass
        if saved and restore:
            self.restore(saved)

    def load_waveform(self):
        self.line.peaks = self.line.voice = None
        self.line.zoom_fit()
        video = self.video
        self.scrub_pcm = None
        self.fps = core.video_fps(video)
        self.apply_timefmt()

        def target():
            try:
                self.peaks_ready.emit(video, core.load_peaks(video))
            except Exception:  # 소리가 없는 영상이면 파형만 비워 둔다
                return
            try:
                pcm = core.load_scrub_audio(video)
                if video == self.video:
                    self.scrub_pcm = pcm
            except Exception:
                pass
        threading.Thread(target=target, daemon=True).start()

    def on_peaks(self, video, data):
        if video == self.video:
            self.line.peaks = data
            self.line.update()

    def set_cues(self, cues, undoable=False):
        """undoable이면 되돌리기로 이전 자막 전체를 되살릴 수 있다."""
        old = self.state() if undoable and self.cues else None
        self.cues, self.undo_stack, self.redo_stack = cues, [old] if old else [], []
        self.refresh(0 if cues else None)

    def show_editor(self):
        self.pages.setCurrentIndex(1)
        self.update_buttons()
        self.table.setFocus()

    def toggle_page(self):
        self.player.pause()
        self.live_player.pause()
        page = self.pages.currentIndex()
        self.pages.setCurrentIndex(1 if page == 0 or page >= 2 and self.cues else 0)
        self.update_buttons()

    def show_batch(self):
        self.player.pause()
        self.live_player.pause()
        self.pages.setCurrentIndex(2)
        self.refresh_jobs()

    def show_live(self):
        self.player.pause()
        self.pages.setCurrentIndex(3)
        self.wake_live()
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
        for c in cues:
            c.text = "\n".join(core.merge_same(c.text.split("\n")))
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
        lang = core.lyric_language([g[0] for g in lines], LANGS[self.c_lang.currentText()])
        self.c_lang.setCurrentText(next(k for k, v in LANGS.items() if v == lang))
        job = (self.video, lines, lang, *self.options())
        note = self.gpu_note

        def done(result):
            cues, used, self.vocals = result
            self.line.voice = core.peaks(self.vocals, 16000)
            threading.Thread(target=core.save_vocals, args=(self.project, self.vocals), daemon=True).start()
            self.set_cues(cues, undoable=True)
            if not self.line.scale:
                self.line.scale = self.line.span() / min(30.0, self.line.total)  # 30초씩 보이게
            self.line.set_left(cues[0].start - 2)
            if any(core.JA.search(c.text) for c in cues) and self.style_.font not in core.FONTS:
                self.put_style(PRESETS["명조"])  # 맑은 고딕에는 없는 일본어 한자가 있다
            self.show_editor()
            n = sum(bool(c.review) for c in cues)
            self.set_status(f"자막 {len(cues)}줄 완성. " + (f"노란 줄 {n}개를 확인하세요." if n else "")
                            + f"  [인식: {used}{note}]", 100)
        self.start(lambda: self.produce(*job), done)

    def options(self):
        """설정 화면에서 고른 (모델, GPU 사용, 모든 줄 넣기). 필요하면 GPU 설치를 묻는다."""
        use_gpu, self.gpu_note = DEVICES[self.c_device.currentText()], ""
        # 보컬 분리는 Windows의 DirectML로 하므로 NVIDIA가 아니어도 GPU를 쓸 수 있다
        self.dml_wanted = use_gpu and sys.platform == "win32" and not os.environ.get("LSM_NO_DML")
        if self.dml_wanted and not gpu.dml_installed() and not gpu.dml_package_ready() and not self.no_dml:
            if QMessageBox.question(
                    self, "보컬 분리 GPU", "보컬 분리도 그래픽카드로 하면 몇 배 빨라집니다.\n"
                    "약 200MB를 한 번 내려받아야 합니다. 지금 받을까요?\n\n"
                    "'아니요'를 누르면 앞으로는 묻지 않고 CPU로 합니다.") != QMessageBox.Yes:
                self.no_dml = True
                self.save_settings()
        self.dml_wanted = self.dml_wanted and not self.no_dml
        if use_gpu and not gpu.available():
            use_gpu, self.gpu_note = False, " (NVIDIA GPU를 찾지 못함)"
        if use_gpu and not gpu.installed():
            use_gpu = QMessageBox.question(
                self, "GPU 가속 설치", "GPU를 쓰려면 NVIDIA 가속 파일 약 1.3GB를 한 번 내려받아야 합니다.\n"
                "(C 드라이브 여유 공간 5GB 필요)\n\n지금 받을까요? '아니요'를 누르면 이번에는 CPU로 합니다."
            ) == QMessageBox.Yes
        return MODELS[self.c_model.currentText()], use_gpu, self.k_all.isChecked()

    def get_vocals(self, video, use_gpu, start=None, end=None):
        """(작업 스레드) 목소리만 뽑는다."""
        if use_gpu and not gpu.installed():
            gpu.install(lambda p: self.report(f"GPU 가속 파일 내려받는 중 {p:.0%}", p * 100))
        session, where = None, ""
        if self.dml_wanted:
            try:
                if not gpu.dml_installed():
                    gpu.install_dml(lambda p: self.report(f"보컬 분리 GPU 파일 내려받는 중 {p:.0%}", p * 100))
                self.report("보컬 분리 GPU 확인 중 (처음 한 번만)")
                if gpu.dml_usable() and gpu.dml_checked():
                    session, where = gpu.dml_session(), " (GPU)"
            except Exception as e:  # GPU가 안 되면 조용히 CPU로 한다
                gpu.log(f"[DirectML] {e}")
                session = None
        self.report("소리 추출과 보컬 분리 준비 중 (처음 한 번은 AI 모델을 내려받습니다)")
        try:
            gpu_part = {"session": session} if session is not None else {}
            return core.extract_vocals(video, lambda p: self.report(f"보컬 분리 중{where} {p:.0%}", p * 50),
                                       start, end, **gpu_part)
        except core.AppError:
            raise
        except Exception as e:
            if session is None:
                raise
            gpu.log(f"[DirectML] 분리 중 실패, CPU로 다시 합니다: {e}")
            gpu.DML_BAD.write_text("1")
            return core.extract_vocals(video, lambda p: self.report(f"보컬 분리 중 {p:.0%}", p * 50), start, end)

    def produce(self, video, lines, lang, model, use_gpu, everything):
        """(작업 스레드) 영상 하나의 자막을 만든다: (자막들, 쓴 장치, 목소리)."""
        vocals = self.get_vocals(video, use_gpu)
        words, lang_used, used, whisper = self.listen(vocals, lang, [g[0] for g in lines], model, use_gpu)
        self.report("가사와 맞추는 중", 99)
        cues = core.make_cues(words, lines, vocals, everything, whisper, lang_used)
        if not cues:
            raise core.AppError("노래에서 이 가사를 찾지 못했습니다.\n가사와 언어 설정이 맞는지 확인하세요.")
        return cues, used, vocals

    def listen(self, vocals, lang, originals, model, use_gpu):
        """(작업 스레드) 고른 모델과 작은 모델이 각각 듣는다: (단어 목록들, 언어, 쓴 장치, 모델).

        큰 모델은 글자를 잘 알아듣지만 시간이 1초 넘게 틀리기도 한다. 작은 모델의 시간과 서로 견주어 바로잡는다.
        """
        heard, names = [], [model] + ([TIMING] if model != TIMING else [])
        for n, name in enumerate(names):
            at, part = 50 + 48 * n / len(names), 48 / len(names)
            what = "노래 듣고 가사 맞추는 중" if n == 0 else "시간을 한 번 더 확인하는 중"
            self.report(f"{what}: 모델 준비 (처음 한 번은 내려받아 오래 걸립니다)")
            try:
                (words, lang), where_used, ready = self.with_whisper(name, use_gpu, lambda m, where: core.transcribe(
                    m, vocals, lang, originals,
                    lambda p: self.report(f"{what} ({where}) {p:.0%}", at + p * part)))
            except Cancelled:
                raise
            except Exception:
                if not heard:
                    raise
                gpu.log(traceback.format_exc())  # 확인용 모델이 없어도 결과는 낸다
                break
            heard.append(words)
            if n == 0:
                used = where_used
            whisper = ready
        return heard, lang, used, whisper

    def with_whisper(self, model, use_gpu, job):
        """job(모델, 장치 이름)을 GPU로 시도하고, 안 되면 CPU로 처음부터 다시 한다. 모델은 다음에도 쓰게 둔다."""
        used = "CPU"
        if use_gpu:
            try:
                if ready := self.whisper.get((model, "GPU")):
                    return job(ready, "GPU"), "GPU", ready
                compute = gpu.pick_compute(model)
                if compute:
                    gpu.load_dlls()
                    self.forget(model)
                    whisper = core.load_whisper(model, "cuda", compute)
                    result = job(whisper, "GPU")
                    gpu.remember(model, compute)
                    self.whisper[model, "GPU"] = whisper
                    return result, "GPU", whisper
            except (RuntimeError, OSError, ValueError):  # 메모리 부족, DLL 문제 등
                gpu.log(traceback.format_exc())
            self.whisper.clear()
            used = "GPU 실행에 실패해 CPU 사용"
            self.report("GPU를 쓸 수 없어 CPU로 바꾸는 중")
        if (model, "CPU") not in self.whisper:
            self.forget(model)
            self.whisper[model, "CPU"] = core.load_whisper(model)
        ready = self.whisper[model, "CPU"]
        return job(ready, "CPU"), used, ready

    def forget(self, model):
        """메모리를 아끼려고, 지금 쓸 모델과 시간 확인용 모델만 남긴다."""
        for key in list(self.whisper):
            if key[0] not in (model, TIMING):
                del self.whisper[key]

    def redo(self):
        """선택한 줄만 다시 듣고 맞춘다. 글자와 다른 줄은 그대로 둔다."""
        rows = self.rows()
        if not rows or self.busy:
            return
        if rows != list(range(rows[0], rows[-1] + 1)):
            self.set_status("서로 이어진 줄만 선택하세요. 첫 줄을 누르고 Shift를 누른 채 끝 줄을 누르면 됩니다.", 0)
            return
        old = [replace(c) for c in self.cues]
        first, last = rows[0], rows[-1]
        prev = old[first - 1] if first else None
        nxt = old[last + 1] if last + 1 < len(old) else None
        # 앞뒤 줄의 소리를 이 줄로 착각하지 않게, 앞뒤 한 줄씩 함께 들려주고 결과는 선택한 줄만 쓴다
        a = max(0.0, prev.start - 0.3 if prev else old[first].start - 6)
        b = min(self.line.total, nxt.end + 0.3 if nxt else old[last].end + 8)
        around = [c for c in (prev, *old[first:last + 1], nxt) if c]
        skip = 1 if prev else 0
        groups = [c.text.split("\n") for c in around]
        lang = core.lyric_language([g[0] for g in groups], LANGS[self.c_lang.currentText()])
        model, use_gpu, _ = self.options()
        video, ready, shape, project = self.video, self.vocals, self.line.voice, self.project

        def work():
            nonlocal ready
            if ready is None:
                ready = core.load_vocals(project)
                if ready is not None and abs(len(ready) / 16000 - self.line.total) > 2:
                    ready = None  # 다른 영상의 것이거나 망가진 파일
                self.vocals = ready
            if ready is not None:
                clip = ready[int(a * 16000):int(b * 16000)]
            else:
                clip = self.get_vocals(video, use_gpu, a, b)
            self.report("선택한 줄을 다시 듣는 중")
            words, lang_used, _, whisper = self.listen(clip, lang, [g[0] for g in groups], model, use_gpu)
            if ready is not None:
                top = core.voice_curve(core.loudness(ready))[1]
            else:
                top = core.song_level(clip, shape, a, b)
            got = core.realign(words, clip, groups, whisper, lang_used, top)
            return got[skip:skip + len(rows)]

        def done(new):
            self.snapshot()
            low = prev.start + core.MIN_LEN if prev else 0.0
            for k, (r, n) in enumerate(zip(rows, new)):
                high = (nxt.start if nxt else float("inf")) - core.MIN_LEN * (len(rows) - k)
                start = max(low, min(float(n.start) + a, high))
                self.cues[r] = core.Cue(start, max(float(n.end) + a, start + core.MIN_LEN), old[r].text, n.review)
                low = start + core.MIN_LEN
            for x, y in zip(self.cues[max(0, first - 1):last + 1], self.cues[max(1, first):last + 2]):
                if x.end > y.start or (x is self.cues[first - 1] if first else False) and y.start - x.end < 1.0:
                    x.end = y.start
            self.refresh(rows)
            moved = max(abs(self.cues[r].start - old[r].start) for r in rows)
            self.set_status(f"{len(rows)}줄을 다시 맞췄습니다. 가장 많이 옮긴 줄은 {moved:.2f}초입니다. "
                            "마음에 안 들면 되돌리기(Ctrl+Z)를 누르세요.", 100)
        self.start(work, done)

    # ------------------------------------------------ 여러 곡 작업

    # ------------------------------------------------ 라이브 나누기

    def build_live(self):
        self.live_video, self.live_songs, self.live_left = None, [], []
        self.live_waiting, self.lists_text = None, ""  # 지난번 목록(화면을 열 때 불러온다), 마지막으로 저장한 내용
        left = QVBoxLayout()
        top = QHBoxLayout()
        top.addWidget(label("라이브 나누기", "head"))
        self.l_live = label("", "dim")
        top.addWidget(self.l_live, 1)
        self.b_live_open = self.button("영상 선택", self.open_live)
        top.addWidget(self.b_live_open)
        left.addLayout(top)
        tip = label("라이브 풀영상에서 목소리로 부르는 부분을 찾아 곡마다 나눕니다. 반주만 나오는 대기 음악은 뺍니다. 부른 가사를 알아듣고 무료 가사 데이터베이스(LRCLIB)에서 "
                    "곡 제목을 찾습니다. 오른쪽에 곡 목록(세트리스트)을 붙여 넣으면 훨씬 잘 찾습니다. "
                    "시작, 끝, 제목은 두 번 눌러 고칠 수 있습니다.", "dim")
        tip.setWordWrap(True)
        left.addWidget(tip)
        self.t_live = QTableWidget(0, 6)
        self.t_live.setHorizontalHeaderLabels(["", "시작", "끝", "길이", "제목", "확인"])
        h = self.t_live.horizontalHeader()
        h.setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        h.setSectionResizeMode(4, QHeaderView.Stretch)
        for c, w in ((0, 34), (1, 86), (2, 86), (3, 60), (5, 150)):
            self.t_live.setColumnWidth(c, w)
        self.t_live.verticalHeader().hide()
        self.t_live.setShowGrid(False)
        self.t_live.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.t_live.setSelectionMode(QAbstractItemView.SingleSelection)
        self.t_live.setEditTriggers(QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed)
        self.t_live.itemChanged.connect(self.on_live_edit)
        self.t_live.itemSelectionChanged.connect(self.on_live_pick)
        left.addWidget(self.t_live, 1)
        row = QHBoxLayout()
        self.b_live_find = self.button("노래 찾기", self.find_live, name="primary")
        self.b_live_del = self.button("목록에서 빼기", self.live_remove, "노래가 아닌 부분이면 뺍니다.")
        self.b_live_join = self.button("다음 곡과 합치기", self.live_join, "한 곡이 둘로 나뉘었으면 합칩니다.")
        self.b_live_cut = self.button("여기서 나누기", self.live_cut,
                                      "두 곡이 붙어 있으면, 다음 곡이 시작되는 곳에 재생을 멈추고 누르세요.")
        self.b_live_left = self.button("뺀 음악 보기", self.live_restore,
                                       "부르는 소리가 거의 없어서 뺀 음악(대기 음악, 연주곡)을 목록에 넣습니다. 저장하기 전에 필요 없는 것은 빼세요.")
        for b in (self.b_live_find, self.b_live_del, self.b_live_join, self.b_live_cut, self.b_live_left):
            row.addWidget(b)
        row.addStretch(1)
        left.addLayout(row)

        right = QVBoxLayout()
        self.live_view = ui.VideoView()
        self.live_view.setMinimumHeight(180)
        right.addWidget(self.live_view, 3)
        ctl = QHBoxLayout()
        self.b_live_play = self.button("재생", self.live_play_toggle)
        self.b_live_head = self.button("곡 처음부터", lambda: self.live_seek(0), "고른 곡의 시작 5초 전부터 재생합니다.")
        self.b_live_tail = self.button("곡 끝부분", lambda: self.live_seek(1), "고른 곡이 끝나기 15초 전부터 재생합니다.")
        self.l_live_time = label("", "dim")
        for b in (self.b_live_play, self.b_live_head, self.b_live_tail):
            ctl.addWidget(b)
        ctl.addWidget(self.l_live_time, 1)
        right.addLayout(ctl)
        right.addWidget(label("곡 목록 (있으면 붙여 넣기)", "head"))
        self.t_setlist = QPlainTextEdit()
        self.t_setlist.setPlaceholderText("한 줄에 한 곡. 예:\n夜に駆ける / YOASOBI\n花の塔 - さユり\n\n"
                                          "방송 설명이나 댓글의 세트리스트를 그대로 붙여 넣어도 됩니다.")
        right.addWidget(self.t_setlist, 2)
        self.b_live_save = self.button("곡마다 영상 저장", self.save_live, name="primary")
        self.b_live_send = self.button("저장한 곡을 '여러 곡 작업'으로 보내기", self.send_live,
                                       "잘라 낸 곡 영상을 찾은 가사와 함께 여러 곡 작업 목록에 넣습니다.")
        right.addWidget(self.b_live_save)
        right.addWidget(self.b_live_send)
        page = QWidget()
        lay = QHBoxLayout(page)
        lay.setContentsMargins(0, 6, 0, 6)
        lay.addWidget(panel(left), 3)
        lay.addWidget(panel(right), 2)
        self.live_saved = []
        return page

    def update_live_buttons(self):
        if not hasattr(self, "b_live_find"):
            return
        idle, r = not self.busy, self.t_live.currentRow()
        picked = 0 <= r < len(self.live_songs)
        self.b_live_open.setEnabled(idle)
        self.b_live_find.setEnabled(idle and bool(self.live_video))
        self.b_live_del.setEnabled(idle and picked)
        self.b_live_join.setEnabled(idle and 0 <= r < len(self.live_songs) - 1)
        self.b_live_cut.setEnabled(idle and picked)
        self.b_live_left.setEnabled(idle and bool(self.live_left))
        self.b_live_left.setText(f"뺀 음악 보기 ({len(self.live_left)})" if self.live_left else "뺀 음악 보기")
        self.b_live_save.setEnabled(idle and bool(self.live_songs))
        self.b_live_send.setEnabled(idle and bool(self.live_saved))
        self.t_live.setEnabled(idle)
        for b in (self.b_live_head, self.b_live_tail):
            b.setEnabled(picked)
        self.b_live_play.setEnabled(bool(self.live_video))
        self.b_live_play.setText("멈춤" if self.live_player.playbackState() == QMediaPlayer.PlayingState else "재생")

    def open_live(self, path=None):
        if not path:
            path, _ = QFileDialog.getOpenFileName(
                self, "라이브 영상 선택", "", f"영상 ({' '.join('*' + e for e in VIDEO_EXT)});;모든 파일 (*)")
        if not path:
            return
        self.live_video, self.live_songs, self.live_saved, self.live_left = Path(path), [], [], []
        self.live_waiting = None
        self.l_live.setText(self.live_video.name)
        self.live_player.setSource(QUrl.fromLocalFile(str(self.live_video)))
        self.refresh_live()
        self.set_status("'노래 찾기'를 누르세요. 1시간짜리 영상이면 몇 분 걸립니다.", 0)

    def refresh_live(self, select=None):
        if select is None:
            select = self.t_live.currentRow()
        self.t_live.blockSignals(True)
        self.t_live.setRowCount(len(self.live_songs))
        warn, warn_text = QColor(self.colors["review"]), QColor(self.colors["review_text"])
        for i, s in enumerate(self.live_songs):
            title = s.title + (f" / {s.artist}" if s.artist else "")
            check = s.doubt or s.note or (f"가사 일치 {s.score:.0%}" if s.score else "")
            for c, v in enumerate((str(i + 1), fmt(s.start), fmt(s.end), fmt(s.end - s.start)[:-3], title, check)):
                item = QTableWidgetItem(v)
                item.setToolTip(v if c != 5 else (s.heard[:300] or v))
                if c in (0, 3, 5):
                    item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                if s.doubt or s.note or not s.title:
                    item.setBackground(warn)
                    item.setForeground(warn_text)
                self.t_live.setItem(i, c, item)
        self.t_live.blockSignals(False)
        if self.live_songs:
            self.t_live.selectRow(max(0, min(select, len(self.live_songs) - 1)))
        self.update_buttons()

    def on_live_edit(self, item):
        r, c = item.row(), item.column()
        if not 0 <= r < len(self.live_songs):
            return
        s, text = self.live_songs[r], item.text().strip()
        if c in (1, 2):
            t = parse(text)
            if t is not None:
                if c == 1:
                    s.start = max(0.0, min(t, s.end - 1))
                else:
                    s.end = max(t, s.start + 1)
        elif c == 4:
            s.title, s.artist = (text.rsplit(" / ", 1) + [""])[:2] if " / " in text else (text, "")
            s.note = "" if text else s.note
        self.live_saved = []
        QTimer.singleShot(0, lambda: self.refresh_live(r))

    def on_live_pick(self):
        r = self.t_live.currentRow()
        if 0 <= r < len(self.live_songs) and self.live_player.playbackState() != QMediaPlayer.PlayingState:
            self.live_player.setPosition(int(self.live_songs[r].start * 1000))  # 고른 곡의 첫 장면을 보여 준다
        self.update_buttons()

    def live_remove(self):
        r = self.t_live.currentRow()
        if 0 <= r < len(self.live_songs):
            del self.live_songs[r]
            self.live_saved = []
            self.refresh_live(r)

    def live_join(self):
        r = self.t_live.currentRow()
        if 0 <= r < len(self.live_songs) - 1:
            a, b = self.live_songs[r], self.live_songs.pop(r + 1)
            a.end = max(a.end, b.end)
            if not a.title:
                a.title, a.artist, a.score, a.lyrics, a.note = b.title, b.artist, b.score, b.lyrics, b.note
            self.live_saved = []
            self.refresh_live(r)

    def live_cut(self):
        """고른 곡을 지금 재생 위치에서 둘로 나눈다."""
        r, t = self.t_live.currentRow(), self.live_player.position() / 1000
        if not 0 <= r < len(self.live_songs):
            return
        s = self.live_songs[r]
        if not s.start + 5 < t < s.end - 5:
            self.set_status("고른 곡 안에서, 나눌 곳으로 재생을 옮긴 뒤 누르세요 (양 끝 5초는 나눌 수 없습니다).", 0)
            return
        self.live_songs.insert(r + 1, songs.Song(t, s.end, note="제목을 적어 주세요"))
        s.end = t
        self.live_saved = []
        self.refresh_live(r + 1)

    def live_restore(self):
        """목소리가 없어서 뺀 음악을 목록에 넣는다."""
        self.live_songs += [songs.Song(a, b, doubt="목소리가 거의 없음") for a, b in self.live_left]
        self.live_songs.sort(key=lambda x: x.start)
        self.live_left, self.live_saved = [], []
        self.refresh_live()

    def live_seek(self, where):
        r = self.t_live.currentRow()
        if 0 <= r < len(self.live_songs):
            s = self.live_songs[r]
            t = max(0.0, s.start - 5) if where == 0 else max(s.start, s.end - 15)
            self.live_player.setPosition(int(t * 1000))
            self.live_player.play()

    def live_play_toggle(self):
        if self.live_player.playbackState() == QMediaPlayer.PlayingState:
            self.live_player.pause()
        else:
            self.live_player.play()

    def on_live_position(self, ms):
        total = self.live_player.duration() / 1000
        self.l_live_time.setText(f"{fmt(ms / 1000)[:-3]} / {fmt(total)[:-3]}" if total else "")

    def find_live(self):
        if self.busy or not self.live_video:
            return
        self.live_player.pause()
        video, setlist = self.live_video, songs.parse_setlist(self.t_setlist.toPlainText())
        model, use_gpu, _ = self.options()

        def work():
            self.report("노래 부분 찾는 중 (처음 한 번은 모델을 내려받습니다)", 0)
            songs.load_model()
            prob, level = songs.music_curve(video, lambda p: self.report(f"노래 부분 찾는 중 {p:.0%}", p * 30))
            step = songs.STEP * songs.HOP / songs.SR
            music = songs.find_music(prob, level)
            total, done_s = sum(b - a for a, b in music) or 1, 0.0
            found, left, voices = [], [], {}
            for a, b in music:  # 음악이 나오는 곳에서 목소리만 뽑아, 정말 부르는 곳만 곡으로 본다
                i, j = int(round(a / step)), int(b / step)
                a, b, parts = i * step, j * step, []
                for c in np.arange(a, b, 600.0):  # 긴 구간은 10분씩 나눠 메모리를 적게 쓴다
                    e = min(b, c + 600.0)
                    if b - e < 5:  # 끝에 남는 짧은 토막은 앞에 붙인다
                        e = b
                    self.prefix = f"[부르는 곳 찾기 {done_s / total:.0%}] "
                    v = self.get_vocals(video, use_gpu, float(c), float(e))[:int(round((e - c) * songs.SR))]
                    done_s += e - c
                    parts.append((np.clip(v, -1, 1) * 32767).astype(np.int16))
                    if e == b:
                        break
                voice = np.concatenate(parts)
                kinds, loud = songs.classify(voice.astype(np.float32))
                got, out = songs.sung_songs(a, prob[i:j], level[i:j], kinds, loud)
                left += out
                for song, lv in got:
                    k = int((song.sing - a) * songs.SR)
                    voices[id(song)] = voice[k:k + min(150, int(song.end - song.sing)) * songs.SR].copy()
                    found.append((song, lv))
            found = songs.mark_quiet(found)
            for k, song in enumerate(found):
                self.prefix = f"[{k + 1}/{len(found)}번째 곡] "
                vocals = voices[id(song)].astype(np.float32) / 32768
                song.heard, _, _ = self.with_whisper(model, use_gpu, lambda m, where: songs.hear(m, vocals))
            self.prefix = ""
            songs.identify(found, setlist, lambda t: self.report(t, 95))
            merged = []
            for song in found:  # 같은 곡이 둘로 나뉘었으면 합친다
                if merged and song.title and song.title == merged[-1].title and song.start - merged[-1].end < 30:
                    merged[-1].end = song.end
                    merged[-1].doubt = merged[-1].doubt and song.doubt
                else:
                    merged.append(song)
            return merged, left

        def done(got):
            found, self.live_left = got
            self.live_songs, self.live_saved = found, []
            gone = sum(b - a for a, b in self.live_left)
            self.refresh_live(0)
            n = sum(bool(s.title) for s in found)
            self.set_status(f"노래 {len(found)}곡을 찾았고, 그중 {n}곡의 제목을 찾았습니다. 노란 줄은 들어 보고 고쳐 주세요."
                            + (f" 부르는 소리가 거의 없는 음악 {len(self.live_left)}곳({gone / 60:.0f}분)은 뺐습니다." if self.live_left else "")
                            if found else "노래 부분을 찾지 못했습니다.", 100)
        self.start(work, done)

    def save_live(self):
        if self.busy or not self.live_songs:
            return
        self.live_player.pause()
        video, fast = self.live_video, self.fast
        folder = core.free_path(video.parent / f"{video.stem} 노래")
        items = [(i, s) for i, s in enumerate(self.live_songs)]

        def work():
            folder.mkdir(parents=True)
            try:
                return save_all()
            except BaseException:
                if not any(folder.iterdir()):
                    folder.rmdir()  # 하나도 못 만들었으면 빈 폴더를 남기지 않는다
                raise

        def save_all():
            out, chapters = [], []
            for n, (i, s) in enumerate(items):
                name = re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", s.title or "노래").strip(" .")[:60] or "노래"
                path = folder / f"{i + 1:02d} {name}.mp4"
                core.cut(video, s.start, s.end, path,
                         lambda p: self.report(f"{n + 1}/{len(items)}번째 곡 저장 중 {p:.0%}",
                                               (n + p) / len(items) * 100), fast)
                out.append((path, s))
                chapters.append(f"{fmt(s.start)[:-3]} {s.title or '노래'}" + (f" / {s.artist}" if s.artist else ""))
            (folder / "곡 목록.txt").write_text("\n".join(chapters) + "\n", encoding="utf-8")
            return out

        def done(out):
            self.live_saved = out
            self.update_buttons()
            self.set_status(f"{len(out)}곡을 저장했습니다: {folder}", 100)
            box = QMessageBox(QMessageBox.Information, "저장 완료",
                              f"{len(out)}곡을 저장했습니다.\n{folder}\n\n'곡 목록.txt'에 시작 시간과 제목을 적어 두었습니다"
                              " (유튜브 챕터로 쓸 수 있습니다).", QMessageBox.Ok, self)
            opener = box.addButton("폴더 열기", QMessageBox.ActionRole)
            box.exec()
            if box.clickedButton() is opener:
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))
        self.start(work, done)

    def send_live(self):
        paths = [str(p) for p, _ in self.live_saved]
        before = len(self.jobs)
        self.add_jobs(paths)
        lyrics = {str(p): s.lyrics for p, s in self.live_saved}
        for j in self.jobs[before:]:
            if not j["lyrics"] and lyrics.get(str(j["video"])):
                j["lyrics"] = lyrics[str(j["video"])]
        self.show_batch()
        self.set_status("가사를 찾은 곡은 원문 가사가 들어가 있습니다. 발음, 번역이 필요하면 덧붙이세요.", 0)

    # ------------------------------------------------ 목록 기억하기 (여러 곡 작업, 라이브 나누기)

    def save_lists(self):
        """두 목록을 파일에 남겨, 앱을 껐다 켜도 이어서 할 수 있게 한다. 바뀌었을 때만 쓴다."""
        live = self.live_waiting
        if live is None and self.live_video:
            order = {id(x): i for i, x in enumerate(self.live_songs)}
            live = {"video": str(self.live_video), "songs": [asdict(x) for x in self.live_songs],
                    "left": [list(map(float, x)) for x in self.live_left], "setlist": self.t_setlist.toPlainText(),
                    "saved": [[str(f), order[id(x)]] for f, x in self.live_saved if id(x) in order]}
        text = json.dumps({"jobs": [{**j, "video": str(j["video"])} for j in self.jobs],
                           "burn": self.k_job_burn.isChecked(), "live": live}, ensure_ascii=False)
        if text == self.lists_text:
            return
        try:
            path = SETTINGS.with_name("lists.json")
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(text, encoding="utf-8")
            os.replace(tmp, path)
            self.lists_text = text
        except OSError:
            pass  # 다음 번에 다시 해 본다

    def load_lists(self):
        try:
            d = json.loads(SETTINGS.with_name("lists.json").read_text(encoding="utf-8"))
            for j in d.get("jobs", []):
                state, done = str(j.get("state", "대기")), bool(j.get("done"))
                if state == "작업 중":  # 하던 중에 꺼졌으면 처음부터 다시 한다
                    state = "대기"
                self.jobs.append({"video": Path(j["video"]), "lyrics": str(j.get("lyrics", "")), "state": state,
                                  "done": done})
            self.k_job_burn.setChecked(bool(d.get("burn")))
            if isinstance(d.get("live"), dict) and d["live"].get("video"):
                self.live_waiting = d["live"]
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            pass

    def wake_live(self):
        """지난번에 하던 라이브 나누기를 화면을 처음 열 때 불러온다."""
        d, self.live_waiting = self.live_waiting, None
        if not d or self.live_video:
            return
        if not Path(d["video"]).is_file():
            self.live_waiting = d  # 외장 디스크가 빠져 있을 수도 있으니 지우지 않는다
            self.set_status(f"지난번 라이브 영상을 찾을 수 없습니다: {d['video']}", 0)
            return
        try:
            known = songs.Song.__dataclass_fields__
            found = [songs.Song(**{k: v for k, v in x.items() if k in known}) for x in d.get("songs", [])]
            left = [(float(a), float(b)) for a, b in d.get("left", [])]
            saved = [(Path(f), found[i]) for f, i in d.get("saved", []) if Path(f).is_file()]
        except (TypeError, ValueError, IndexError, AttributeError):
            return
        self.open_live(d["video"])
        self.live_songs, self.live_left, self.live_saved = found, left, saved
        self.t_setlist.setPlainText(str(d.get("setlist", "")))
        self.refresh_live(0)
        if found:
            self.set_status(f"지난번에 나눈 {len(found)}곡을 불러왔습니다.", 0)

    def remove_done(self):
        self.jobs = [j for j in self.jobs if not j["done"]]
        self.refresh_jobs(0)

    def build_batch(self):
        left = QVBoxLayout()
        left.addWidget(label("여러 곡 작업", "head"))
        tip = label("영상을 여러 개 넣고 곡마다 가사를 붙여 넣으세요. 영상과 이름이 같은 txt 파일이 있으면 가사를 자동으로 "
                    "가져옵니다. 언어, 정확도, 장치는 가사 입력 화면의 설정을 씁니다.", "dim")
        tip.setWordWrap(True)
        left.addWidget(tip)
        self.jobs = []
        self.t_jobs = QTableWidget(0, 3)
        self.t_jobs.setHorizontalHeaderLabels(["영상", "가사", "상태"])
        h = self.t_jobs.horizontalHeader()
        h.setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        h.setSectionResizeMode(0, QHeaderView.Stretch)
        h.setSectionResizeMode(2, QHeaderView.Stretch)
        self.t_jobs.setColumnWidth(1, 90)
        self.t_jobs.verticalHeader().hide()
        self.t_jobs.setShowGrid(False)
        self.t_jobs.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.t_jobs.setSelectionMode(QAbstractItemView.SingleSelection)
        self.t_jobs.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.t_jobs.itemSelectionChanged.connect(self.show_job)
        self.t_jobs.cellDoubleClicked.connect(lambda r, _: self.open_job(r))
        left.addWidget(self.t_jobs, 1)
        row = QHBoxLayout()
        self.b_job_add = self.button("영상 추가", self.add_jobs)
        self.b_job_del = self.button("목록에서 빼기", self.remove_job)
        self.b_job_open = self.button("편집으로 열기", lambda: self.open_job(self.t_jobs.currentRow()),
                                      "완성된 곡을 편집 화면에서 엽니다.")
        self.b_job_clear = self.button("끝난 곡 빼기", self.remove_done,
                                       "끝난 곡을 목록에서만 뺍니다. 만든 자막과 영상은 그대로 있습니다.")
        for b in (self.b_job_add, self.b_job_del, self.b_job_clear, self.b_job_open):
            row.addWidget(b)
        row.addStretch(1)
        left.addLayout(row)
        right = QVBoxLayout()
        self.l_job = label("가사", "head")
        right.addWidget(self.l_job)
        self.t_job = QPlainTextEdit()
        self.t_job.textChanged.connect(self.on_job_text)
        right.addWidget(self.t_job, 1)
        self.k_job_burn = QCheckBox("자막을 입힌 영상까지 저장")
        self.k_job_burn.setToolTip("끄면 SRT만 저장합니다. 확인하기 전의 자막이 그대로 입혀지니 주의하세요.")
        right.addWidget(self.k_job_burn)
        self.b_job_run = self.button("모두 시작", self.run_jobs, name="primary")
        right.addWidget(self.b_job_run)
        page = QWidget()
        lay = QHBoxLayout(page)
        lay.setContentsMargins(0, 6, 0, 6)
        lay.addWidget(panel(left), 3)
        lay.addWidget(panel(right), 2)
        return page

    def add_jobs(self, paths=None):
        if paths is None:
            paths, _ = QFileDialog.getOpenFileNames(
                self, "영상 선택", "", f"영상 ({' '.join('*' + e for e in VIDEO_EXT)});;모든 파일 (*)")
        have = {j["video"] for j in self.jobs}
        for p in map(Path, paths):
            if p in have:
                continue
            lyrics, txt = "", p.with_suffix(".txt")
            if txt.is_file():
                try:
                    lyrics = core.read_text(txt)
                except (core.AppError, OSError):
                    pass
            old = core.load_project(core.project_path(AUTOSAVE, p))
            if old and old["cues"]:  # 전에 만들어 둔 자막이 있으면 다시 만들지 않고 바로 열 수 있게 한다
                self.jobs.append({"video": p, "lyrics": old["lyrics"] or lyrics, "done": True,
                                  "state": f"만들어 둔 자막 {len(old['cues'])}줄 있음 (가사를 고치면 다시 만듭니다)"})
                continue
            self.jobs.append({"video": p, "lyrics": lyrics, "state": "대기", "done": False})
        self.refresh_jobs(len(self.jobs) - 1)

    def refresh_jobs(self, select=None):
        if select is None:
            select = self.t_jobs.currentRow()
        self.t_jobs.blockSignals(True)
        self.t_jobs.setRowCount(len(self.jobs))
        for i, j in enumerate(self.jobs):
            n = len(self.job_lines(j))
            for c, v in enumerate((j["video"].name, f"자막 {n}개" if n else "없음", j["state"])):
                item = QTableWidgetItem(v)
                item.setToolTip(v)
                self.t_jobs.setItem(i, c, item)
        self.t_jobs.blockSignals(False)
        if self.jobs:
            self.t_jobs.selectRow(max(0, min(select, len(self.jobs) - 1)))
        self.show_job()

    def job_lines(self, job):
        return core.lyric_groups(job["lyrics"], FORMATS[self.c_format.currentText()])

    def show_job(self):
        r = self.t_jobs.currentRow()
        job = self.jobs[r] if 0 <= r < len(self.jobs) else None
        self.l_job.setText(f"가사: {job['video'].name}" if job else "가사")
        text = job["lyrics"] if job else ""
        if text != self.t_job.toPlainText():
            self.t_job.blockSignals(True)
            self.t_job.setPlainText(text)
            self.t_job.blockSignals(False)
        self.update_buttons()

    def on_job_text(self):
        r = self.t_jobs.currentRow()
        if 0 <= r < len(self.jobs):
            job = self.jobs[r]
            job["lyrics"] = self.t_job.toPlainText()
            if job["state"] != "대기":
                job["state"], job["done"] = "대기", False
                self.t_jobs.item(r, 2).setText("대기")
            n = len(self.job_lines(job))
            self.t_jobs.item(r, 1).setText(f"자막 {n}개" if n else "없음")
            self.update_buttons()

    def remove_job(self):
        r = self.t_jobs.currentRow()
        if 0 <= r < len(self.jobs):
            del self.jobs[r]
            self.refresh_jobs(r)

    def open_job(self, r):
        if 0 <= r < len(self.jobs) and not self.busy:
            self.open_video(str(self.jobs[r]["video"]), restore=True)

    def on_job_state(self, r, text, done):
        self.jobs[r]["state"], self.jobs[r]["done"] = text, done
        self.t_jobs.item(r, 2).setText(text.replace("\n", " "))
        self.t_jobs.item(r, 2).setToolTip(text)

    def run_jobs(self):
        self.autosave()
        chosen = LANGS[self.c_lang.currentText()]
        model, use_gpu, everything = self.options()
        burn, fast, style = self.k_job_burn.isChecked(), self.fast, replace(self.style_)
        tall_now = self.view.size_px[0] < self.view.size_px[1]
        todo = []
        for i, j in enumerate(self.jobs):
            lines = self.job_lines(j)
            if lines and not j["done"]:
                todo.append((i, j["video"], j["lyrics"], lines,
                             core.lyric_language([g[0] for g in lines], chosen)))

        def one(video, lyrics, lines, lang):
            project = core.project_path(AUTOSAVE, video)
            size = core.video_size(video)
            cues, _, vocals = self.produce(video, lines, lang, model, use_gpu, everything)
            if project.is_file():  # 이 영상에서 편집하던 것이 있으면 한 벌 남겨 둔다
                os.replace(project, project.with_suffix(".bak"))
            look = replace(style)
            if any(core.JA.search(c.text) for c in cues) and look.font not in core.FONTS:
                look = replace(look, **PRESETS["명조"])
            tall = size[0] < size[1]
            if tall != tall_now:
                look.margin = 18.0 if tall else 7.0
            core.save_project(project, self.project_data(video, cues, lyrics, 0.0, core.peaks(vocals, 16000), look))
            core.save_vocals(project, vocals)
            srt = core.free_path(video.with_suffix(".srt"))
            core.write_srt(cues, srt)
            n = sum(bool(c.review) for c in cues)
            text = f"완료, 자막 {len(cues)}줄" + (f" (확인할 줄 {n}개)" if n else "")
            if burn:
                core.burn(video, cues, core.free_path(video.with_name(video.stem + "_자막.mp4")), look,
                          lambda p: self.report(f"영상에 자막을 입히는 중 {p:.0%}", p * 100), fast)
            return text

        def work():
            good = 0
            for n, (i, video, lyrics, lines, lang) in enumerate(todo, 1):
                self.prefix = f"[{n}/{len(todo)}] {video.name}: "
                self.job_state.emit(i, "작업 중", False)
                try:
                    text = one(video, lyrics, lines, lang)
                    good += 1
                    self.job_state.emit(i, text, True)
                except Cancelled:
                    self.job_state.emit(i, "취소됨", False)
                    raise
                except Exception as e:  # 한 곡이 실패해도 나머지는 계속한다
                    if not isinstance(e, core.AppError):
                        gpu.log(traceback.format_exc())
                    self.job_state.emit(i, f"실패: {friendly(e) or str(e)[:200] or type(e).__name__}", False)
            return good

        def done(good):
            names = {v for _, v, *_ in todo}
            if self.video in names:  # 열려 있던 영상이면 새 자막으로 바꿔 준다
                self.open_video(str(self.video), restore=True)
                self.pages.setCurrentIndex(2)
                self.update_buttons()
            self.set_status(f"{len(todo)}곡 중 {good}곡을 마쳤습니다. 두 번 누르면 편집 화면에서 열립니다.", 100)
        self.start(work, done)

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
        n = ui.frame_of(t, self.fps)
        if n != self.scrub_last:
            self.scrub_last = n
            self.play_scrub(t)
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

    # ------------------------------------------------ 프레임 단위

    def set_frames(self, on):
        self.frames = on
        self.apply_timefmt()
        self.save_settings()

    def apply_timefmt(self):
        """시간을 초(01:23.45)로 볼지 프레임(00:01:23:12)으로 볼지."""
        ui.FPS = self.fps if self.frames else 0.0
        self.b_all_back.setText("1프레임 일찍" if self.frames else "0.1초 일찍")
        self.b_all_fwd.setText("1프레임 늦게" if self.frames else "0.1초 늦게")
        self.l_time.setText(f"{fmt(self.now())} / {fmt(self.line.total)[:-3]}")
        if self.cues:
            self.refresh()
        if getattr(self, "live_songs", None):
            self.refresh_live()
        self.line.update()

    def step(self):
        """한 번 옮길 작은 단위: 프레임 보기면 1프레임, 아니면 0.1초."""
        return 1 / self.fps if self.frames else 0.1

    def step_frames(self, k):
        """k프레임 앞/뒤로. 프레임의 한가운데로 가서 정확히 그 장면이 보이게 한다."""
        if self.playing():
            self.player.pause()
        n = max(0, ui.frame_of(self.now(), self.fps) + k)
        t = min((n + 0.5) / self.fps, max(0.0, self.line.total - 0.5 / self.fps))
        self.line.follow = True
        self.seek(t)
        self.line.reveal(t)
        self.play_scrub(t)

    def set_scrub_sound(self, on):
        self.scrub_sound = on
        self.save_settings()

    def follow_speaker(self):
        """Windows의 기본 소리 장치가 바뀌면(스피커, 헤드셋) 따라간다."""
        now = QMediaDevices.defaultAudioOutput()
        if now.isNull():
            return
        for out in (self.audio, self.live_audio):
            if out.device().id() != now.id():
                out.setDevice(now)
        self.drop_scrub()
        self.scrub_rest = 0.0

    def drop_scrub(self):
        """끌 때 소리용 장치를 닫는다. 다음에 필요할 때 지금 기본 장치로 다시 연다."""
        sink, self.scrub_sink, self.scrub_dev = self.scrub_sink, None, None
        if sink is not None:
            sink.stop()
            sink.deleteLater()

    def play_scrub(self, t):
        """멈춘 상태에서 움직일 때 그 자리 소리를 한 프레임(최소 0.07초)만큼 들려준다."""
        pcm = self.scrub_pcm
        if not self.scrub_sound or pcm is None or self.playing() or time.monotonic() < self.scrub_rest:
            return
        try:
            if self.scrub_sink is None:
                fmt_ = QAudioFormat()
                fmt_.setSampleRate(core.SCRUB_SR)
                fmt_.setChannelCount(1)
                fmt_.setSampleFormat(QAudioFormat.Int16)
                self.scrub_sink = QAudioSink(QMediaDevices.defaultAudioOutput(), fmt_, self)
                self.scrub_sink.setBufferSize(core.SCRUB_SR * 2 // 4)  # 0.25초: 쌓여서 늦게 들리지 않게
                self.scrub_dev = self.scrub_sink.start()
            sink = self.scrub_sink
            if self.scrub_dev is None or sink.error() not in (QAudio.NoError, QAudio.UnderrunError):
                raise OSError("소리 장치를 쓸 수 없음")
            sink.setVolume(self.audio.volume())
            if sink.bufferSize() - sink.bytesFree() > core.SCRUB_SR * 2 * 0.05:
                return  # 아직 앞 소리가 나는 중: 끌 때 소리가 밀리지 않게 건너뛴다
            n = int(max(0.07, 1 / self.fps) * core.SCRUB_SR)
            i = int(t * core.SCRUB_SR)
            piece = pcm[i:i + n].astype(np.float32)
            if not len(piece):
                return
            fade = min(len(piece) // 2, core.SCRUB_SR // 400)  # 2.5ms씩 부드럽게 켜고 꺼서 '딱' 소리를 없앤다
            if fade:
                ramp = np.linspace(0, 1, fade, dtype=np.float32)
                piece[:fade] *= ramp
                piece[-fade:] *= ramp[::-1]
            self.scrub_dev.write(piece.astype(np.int16).tobytes())
        except Exception:
            self.drop_scrub()  # 소리 장치 문제면 잠시 쉬었다가 다시 연다(설정은 그대로)
            self.scrub_rest = time.monotonic() + 3

    def set_volume(self, v):
        """슬라이더 값을 귀에 자연스러운 크기로 바꾼다."""
        self.audio.setVolume((v / 100) ** 2)
        if hasattr(self, "live_audio"):
            self.live_audio.setVolume((v / 100) ** 2)
        if v != self.volume:
            self.volume = v
            self.save_settings()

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
        self.l_time.setText(f"{fmt(self.now())} / {fmt(self.line.total)[:-3]}")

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
        ahead = next((c.text for c in self.cues if c.start > t), "")
        if ahead != text:
            self.view.prepare(ahead)
        if cur != self.line.current:
            old, self.line.current = self.line.current, cur
            self.paint_row(old)
            self.paint_row(cur)
        if t != self.line.pos:
            self.line.pos = t
            self.l_time.setText(f"{fmt(t)} / {fmt(self.line.total)[:-3]}")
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

    def state(self, lyrics=False):
        """되돌릴 때 필요한 것: 자막, 디자인, (저장본을 불러올 때만) 가사."""
        return ([replace(c) for c in self.cues], asdict(self.style_),
                self.t_lyrics.toPlainText() if lyrics else None)

    def snapshot(self, lyrics=False):
        self.undo_stack.append(self.state(lyrics))
        del self.undo_stack[:-200]
        self.redo_stack.clear()
        self.style_key = None

    def undo(self):
        self.travel(self.undo_stack, self.redo_stack, "되돌렸습니다")

    def undo_undo(self):
        self.travel(self.redo_stack, self.undo_stack, "다시 실행했습니다")

    def travel(self, source, other, what):
        if not source or self.busy or self.line.press:
            return
        cues, style, lyrics = source.pop()
        other.append(self.state(lyrics is not None))
        rows, row = self.rows(), self.row()
        same, look = cues == self.cues, style != asdict(self.style_)
        self.cues, self.style_key = cues, None
        if look:
            self.put_style(style)
        if lyrics is not None:
            self.t_lyrics.setPlainText(lyrics)
        self.refresh(rows if same else max(0, min(row, len(cues) - 1)))
        self.set_status(("디자인을 " if look and same else "") + what + ".", 0)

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

    def on_pick(self, i, mode):
        """타임라인에서 자막을 누름. Ctrl: 하나씩 더하거나 빼기, Shift: 지금 줄부터 누른 줄까지."""
        rows = self.rows()
        if mode == "toggle":
            self.refresh(sorted(set(rows) ^ {i}) or [i])
        elif mode == "range" and rows:
            anchor = self.row() if self.row() >= 0 else rows[0]
            a, b = sorted((anchor, i))
            self.refresh(sorted(set(rows) | set(range(a, b + 1))))
        elif i not in rows or len(rows) > 1:
            self.refresh(i)

    def on_box(self, rows, add):
        """빈 자막 칸을 끌어 둘러싼 줄들을 고른다. Ctrl/Shift를 누르고 있으면 기존 선택에 더한다."""
        want = sorted(set(rows))
        if want == self.rows():
            return
        if want:
            self.refresh(want)
        else:
            self.table.clearSelection()

    def on_open_cue(self, i):
        """두 번 누르면 시작 시간을 바로 입력할 수 있게 한다."""
        self.refresh(i)
        self.e_start.setFocus()
        self.e_start.selectAll()

    def on_drag_start(self):
        self.before_drag, self.drag_rows = [replace(c) for c in self.cues], None
        self.snapshot()

    def on_drag(self, i, part, t):
        """끄는 동안 매번 처음 상태에서 다시 계산해, 되돌아오면 이웃 자막도 원래대로 돌아온다."""
        if i >= len(self.before_drag):
            return
        self.cues = [replace(c) for c in self.before_drag]
        group = self.line.press[6] if self.line.press and len(self.line.press) > 6 else {i}
        if part == "move":  # 길이와 간격 그대로 어디로든 옮긴다
            moved = [self.cues[k] for k in group]
            core.move_free(self.cues, group, t - self.before_drag[i].start, self.line.total or float("inf"))
            for c in moved:
                c.review = ""
            self.line.cues = self.cues
            rows = [k for k, c in enumerate(self.cues) if any(c is m for m in moved)]
            self.line.selected = self.drag_rows = set(rows)
            first, last = self.cues[rows[0]], self.cues[rows[-1]]
            for w, v in ((self.e_start, first.start), (self.e_end, last.end), (self.e_len, last.end - first.start)):
                w.show_value(v)
            self.line.update()
            return
        if part == "end":
            core.place(self.cues, i, end=t)
        else:
            core.place(self.cues, i, start=t, keep_length=False)
        self.cues[i].review = ""
        self.line.cues = self.cues
        c = self.cues[i]
        for w, v in ((self.e_start, c.start), (self.e_end, c.end), (self.e_len, c.end - c.start)):
            w.show_value(v)
        self.line.update()

    def on_drag_done(self):
        rows, self.drag_rows = self.drag_rows, None
        self.refresh(sorted(rows) if rows else None)  # 순서가 바뀌어도 옮긴 줄이 골라져 있게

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
        self.b_undo2.setEnabled(bool(self.redo_stack))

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
        groups = core.raw_groups(self.t_lyrics.toPlainText(), FORMATS[self.c_format.currentText()])
        size = max((len(g) for g in groups), default=0)
        odd = [g for g in groups if len(g) != size]
        text = f"자막 {len(groups)}개" + (f", {size}줄씩 묶음" if size > 1 else "") if groups else ""
        if odd:
            text += f". 줄 수가 다른 묶음 {len(odd)}개 (첫 번째: {odd[0][0][:24]})"
        same = sum(len(core.merge_same(g)) < len(g) for g in groups)
        if same:
            text += f". 발음이 원문과 같은 {same}개는 한 번만 표시"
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
        r = self.line.current if 0 <= self.line.current < len(self.cues) else self.row()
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
        got = core.move_group(self.cues, rows, d)
        self.refresh([i for i, c in enumerate(self.cues) if any(c is q for q in picked)])
        if abs(got - d) > 1e-6:
            self.set_status("앞뒤 자막과 순서가 바뀌지 않는 범위까지만 옮겼습니다.", 0)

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
        rows = [r for r in self.rows() if self.cues[r].review]
        if not rows or self.busy:
            return
        self.snapshot()
        for r in rows:
            self.cues[r].review = ""
        self.refresh()
        if any(c.review for c in self.cues):
            self.next_review()
        else:
            self.player.pause()
            self.set_status("확인할 줄을 모두 확인했습니다.", 100)

    def next_review(self):
        n = len(self.cues)
        for k in range(1, n + 1):
            r = (self.row() + k) % n
            if self.cues[r].review:
                self.refresh(r)
                self.replay()  # 바로 들어 보고 판단할 수 있게 1초 전부터 재생한다
                return

    # ------------------------------------------------ 저장

    def save_srt(self):
        path, _ = QFileDialog.getSaveFileName(self, "SRT 저장", str(self.video.with_suffix(".srt")), "SRT 자막 (*.srt)")
        if path:
            try:
                core.write_srt(self.cues, Path(path))
            except OSError as e:
                QMessageBox.critical(self, "저장 실패", friendly(e) or str(e))
                return
            self.set_status(f"저장했습니다: {path}", 100)

    def burn(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "자막 영상 저장", str(self.video.with_name(self.video.stem + "_자막.mp4")), "MP4 영상 (*.mp4)")
        if not path:
            return
        video, cues, style = self.video, [replace(c) for c in self.cues], replace(self.style_)

        fast = self.fast
        if fast:
            self.set_status("그래픽카드를 확인하는 중", None)

        def done(used):
            self.set_status(f"저장했습니다: {path}  [저장: {used}]", 100)
            box = QMessageBox(QMessageBox.Information, "완료", f"자막 영상을 저장했습니다.\n{Path(path)}", parent=self)
            show = box.addButton("폴더 열기", QMessageBox.ActionRole)
            box.setDefaultButton(box.addButton("확인", QMessageBox.AcceptRole))
            box.exec()
            if box.clickedButton() is show:
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(path).parent)))
        self.start(lambda: core.burn(video, cues, path, style, lambda p: self.report(
            f"영상에 자막을 입히는 중 {p:.0%}", p * 100), fast), done)

    # ------------------------------------------------ 키보드, 창

    def eventFilter(self, obj, e):
        if (e.type() == QEvent.KeyPress and e.key() == Qt.Key_Escape and self.pages.currentIndex() == 1
                and QApplication.focusWidget() is self.t_cue):
            self.table.setFocus()  # 내용 칸에서 Esc를 누르면 단축키를 다시 쓸 수 있게 목록으로 돌아간다
            return True
        if (e.type() == QEvent.KeyPress and e.modifiers() & Qt.ControlModifier and self.isActiveWindow()
                and (e.key() == Qt.Key_S or sys.platform == "win32" and e.nativeVirtualKey() == 0x53)
                and self.pages.currentIndex() in (0, 1) and not e.isAutoRepeat()):
            if not self.busy:
                self.manual_save()
            return True
        # 디자인 숫자 칸에서는 칸 안의 글자가 아니라 디자인을 되돌린다
        design = (e.type() == QEvent.KeyPress and e.modifiers() & Qt.ControlModifier
                  and isinstance(QApplication.focusWidget(), (QSpinBox, QDoubleSpinBox, QComboBox))
                  and (e.key() in (Qt.Key_Z, Qt.Key_Y) or sys.platform == "win32" and e.nativeVirtualKey() in (0x5A, 0x59)))
        if (e.type() != QEvent.KeyPress or self.pages.currentIndex() != 1 or not self.isActiveWindow()
                or not design and isinstance(QApplication.focusWidget(), (QLineEdit, QPlainTextEdit, QAbstractSpinBox, QComboBox))):
            return False
        ctrl = bool(e.modifiers() & Qt.ControlModifier)
        # 한글 입력 상태에서도 같은 키로 동작하도록 실제 자판 위치도 본다
        key = {0x54: Qt.Key_T, 0x59: Qt.Key_Y, 0x52: Qt.Key_R, 0x4E: Qt.Key_N, 0x4F: Qt.Key_O, 0x5A: Qt.Key_Z}.get(
            e.nativeVirtualKey() if sys.platform == "win32" else 0, e.key())
        if ctrl:
            again = e.modifiers() & Qt.ShiftModifier
            act = {Qt.Key_Z: self.undo_undo if again else self.undo, Qt.Key_Y: self.undo_undo, Qt.Key_Left: lambda: self.nudge(-self.step()),
                   Qt.Key_Right: lambda: self.nudge(self.step())}.get(key)
        elif e.modifiers() & Qt.ShiftModifier and key in (Qt.Key_Left, Qt.Key_Right):
            act = lambda: self.step_frames(5 if key == Qt.Key_Right else -5)  # noqa: E731
        else:
            act = {Qt.Key_Space: self.toggle_play, Qt.Key_T: self.tap, Qt.Key_Y: self.tap_end,
                   Qt.Key_R: self.replay, Qt.Key_N: self.next_review, Qt.Key_O: self.mark_ok, Qt.Key_Delete: self.delete,
                   Qt.Key_Left: lambda: self.step_frames(-1),
                   Qt.Key_Right: lambda: self.step_frames(1)}.get(key)
        if not act:
            return False
        if not e.isAutoRepeat() or key in (Qt.Key_Left, Qt.Key_Right):
            act()
        return True

    def dragEnterEvent(self, e):
        if not self.busy and any(u.toLocalFile().lower().endswith(VIDEO_EXT) for u in e.mimeData().urls()):
            e.acceptProposedAction()

    def dropEvent(self, e):
        videos = [u.toLocalFile() for u in e.mimeData().urls() if u.toLocalFile().lower().endswith(VIDEO_EXT)]
        if len(videos) > 1 or self.pages.currentIndex() == 2:
            self.show_batch()
            self.add_jobs(videos)
        else:
            self.open_video(videos[0])

    def closeEvent(self, e):
        if self.busy and QMessageBox.question(self, "종료", "작업 중입니다. 그만두고 닫을까요?") != QMessageBox.Yes:
            e.ignore()
        else:
            self.cancel = True
            self.autosave()
            self.save_lists()
            core.shutdown()
            e.accept()
            os._exit(0)


class Korean(QTranslator):
    """확인 창의 기본 버튼을 한국어로 보여 준다."""
    WORDS = {"&Yes": "예(&Y)", "&No": "아니요(&N)", "OK": "확인", "Cancel": "취소", "Close": "닫기"}

    def translate(self, context, text, *_):
        return self.WORDS.get(text, "") if context in ("QPlatformTheme", "QDialogButtonBox") else ""

    def isEmpty(self):
        return False


def make_app():
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.words = Korean(app)
    app.installTranslator(app.words)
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
            net = HTDemucs(["drums", "bass", "other", "vocals"], channels=8, bottom_channels=0,
                           t_layers=1, t_heads=2)
            mono = core.extract_vocals(v, lambda p: None, model=net)
            lines.append(f"separate ok {mono.shape}")
            lines.append(f"japanese ok {''.join(c for c, _ in core.units('弱い光'))}")
            lines.append(f"features ok {FeatureExtractor()(mono).shape}")
            seen = []
            core.burn(v, [core.Cue(0, 2.5, "Hello 자막")], o, core.Style(), seen.append, True)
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
            app.processEvents()
        lines.append("PASS")
    except BaseException:
        lines.append(traceback.format_exc())
    Path(report).write_text("\n".join(lines), encoding="utf-8")


def log_crash(kind, error, tb):
    """화면 조작 중 생긴 예상 밖의 오류를 기록해 둔다. 창은 계속 쓸 수 있다."""
    gpu.log("[앱 오류] v" + VERSION + "\n" + "".join(traceback.format_exception(kind, error, tb)))


def close_frozen(seconds=15):
    """전에 켠 이 앱이 멈춘 채 남아 있으면 끝낸다. 계속 멈춰 있을 때만이고, 잘 움직이는 창은 건드리지 않는다."""
    if sys.platform != "win32" or not getattr(sys, "frozen", False):
        return []
    import ctypes
    from ctypes import wintypes as wt
    user, kernel = ctypes.WinDLL("user32"), ctypes.WinDLL("kernel32")
    visit = ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
    user.EnumWindows.argtypes = [visit, wt.LPARAM]
    user.IsHungAppWindow.argtypes = [wt.HWND]
    user.IsWindowVisible.argtypes = [wt.HWND]
    user.GetWindowTextW.argtypes = [wt.HWND, wt.LPWSTR, ctypes.c_int]
    user.GetWindowThreadProcessId.argtypes = [wt.HWND, ctypes.POINTER(wt.DWORD)]
    kernel.OpenProcess.argtypes, kernel.OpenProcess.restype = [wt.DWORD, wt.BOOL, wt.DWORD], wt.HANDLE
    kernel.QueryFullProcessImageNameW.argtypes = [wt.HANDLE, wt.DWORD, wt.LPWSTR, ctypes.POINTER(wt.DWORD)]
    kernel.TerminateProcess.argtypes = [wt.HANDLE, wt.UINT]
    kernel.CloseHandle.argtypes = [wt.HANDLE]
    me = os.path.normcase(os.path.abspath(sys.executable))

    def same_app(pid, end=False):
        h = kernel.OpenProcess(0x1001, False, pid)  # 정보 읽기 + 끝내기
        if not h:
            return False
        try:
            name, size = ctypes.create_unicode_buffer(1024), wt.DWORD(1024)
            ok = kernel.QueryFullProcessImageNameW(h, 0, name, ctypes.byref(size))
            same = bool(ok) and os.path.normcase(name.value) == me
            return bool(kernel.TerminateProcess(h, 1)) if same and end else same
        finally:
            kernel.CloseHandle(h)

    def frozen():
        found = set()

        def each(window, _):
            # 켜지는 중에 잠깐 응답이 없는 로딩 창이나 실행 파일의 바깥 프로세스는 건드리지 않고,
            # 다 켜진 뒤의 본 창이 멈춘 경우만 본다
            if user.IsHungAppWindow(window) and user.IsWindowVisible(window):
                title = ctypes.create_unicode_buffer(64)
                user.GetWindowTextW(window, title, 64)
                pid = wt.DWORD()
                user.GetWindowThreadProcessId(window, ctypes.byref(pid))
                if title.value == "라이브 자막 메이커" and pid.value not in (os.getpid(), os.getppid()):
                    found.add(pid.value)
            return True
        user.EnumWindows(visit(each), 0)
        return {p for p in found if same_app(p)}

    left = frozen()
    for _ in range(seconds):
        if not left:
            return []
        time.sleep(1)
        left &= frozen()
    closed = [p for p in left if same_app(p, True)]
    if closed:
        gpu.log(f"멈춰 있던 이전 창을 정리했습니다: {closed}")
    return closed


def watch_freeze(window):
    """화면이 10초 넘게 멈추면, 그 순간 어디에서 멈췄는지 autosave/freeze.txt에 남긴다."""
    try:
        AUTOSAVE.mkdir(parents=True, exist_ok=True)
        path = AUTOSAVE / "freeze.txt"
        if path.is_file() and "Timeout" in path.read_text("utf-8", "replace"):  # 지난번에 멈췄던 기록은 남겨 둔다
            os.replace(path, AUTOSAVE / "freeze_last.txt")
        file = open(path, "w", encoding="utf-8")
        file.write(f"v{VERSION}\n")
        file.flush()
    except (OSError, RuntimeError, ValueError):
        return
    window.freeze_file = file  # 열린 채로 두어야 멈춘 순간에도 쓸 수 있다
    window.freeze_timer = QTimer(window, interval=1000)
    window.freeze_timer.timeout.connect(lambda: faulthandler.dump_traceback_later(10, file=file))
    window.freeze_timer.start()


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
    if len(sys.argv) == 2 and sys.argv[1] == "--dmlprobe":
        try:
            gpu.run_dml_probe()
        except SystemExit as e:
            os._exit(int(e.code or 0))
        except Exception:
            gpu.log(traceback.format_exc())
            os._exit(1)
        os._exit(0)
    if len(sys.argv) == 3 and sys.argv[1] == "--selftest":
        selftest(sys.argv[2])
        os._exit(0)
    app = make_app()
    w = Window()
    w.show()
    watch_freeze(w)
    QTimer.singleShot(3000, updater.started_ok)
    QTimer.singleShot(1000, w.check_update)
    threading.Thread(target=core.clean_leftovers, daemon=True).start()
    threading.Thread(target=close_frozen, daemon=True).start()
    try:
        import pyi_splash
        pyi_splash.close()
    except ImportError:
        pass
    app.exec()


if __name__ == "__main__":
    main()
