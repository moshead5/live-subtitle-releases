"""화면 부품: 테마, 영상 미리보기, 타임라인."""
import math
import sys
import threading
from dataclasses import replace
from pathlib import Path

import numpy as np
from PySide6.QtCore import QLineF, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QImage, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QLineEdit, QTableWidget, QWidget

import core

RES = Path(getattr(sys, "_MEIPASS", Path(__file__).parent)).as_posix()
DARK = dict(bg="#15171b", panel="#1d2026", field="#262a31", line="#343943", text="#e9ebee",
            dim="#949ba7", accent="#37b894", on_accent="#08221a", hover="#2f343d",
            review="#4a3b14", review_text="#ffd66b", select="#24483e",
            wave="#4b5361", play="#ff6b57")
LIGHT = dict(bg="#f2f3f5", panel="#ffffff", field="#f5f6f8", line="#d5d9df", text="#1c1f24",
             dim="#646c78", accent="#12805f", on_accent="#ffffff", hover="#e7eaee",
             review="#fff0c2", review_text="#7a5600", select="#cfe9e0",
             wave="#b9c0ca", play="#d8402a")


def qss(c):
    return """
* {{ color: {text}; font-size: 10pt; }}
QMainWindow, QDialog, QMessageBox {{ background: {bg}; }}
QFrame#panel {{ background: {panel}; border: 1px solid {line}; border-radius: 8px; }}
QLabel {{ background: transparent; border: none; }}
QLabel#title {{ font-size: 15pt; font-weight: 700; }}
QLabel#head {{ font-weight: 700; }}
QLabel#dim {{ color: {dim}; }}
QPushButton, QToolButton {{ background: {field}; border: 1px solid {line}; border-radius: 6px; padding: 6px 12px; }}
QPushButton:hover, QToolButton:hover {{ background: {hover}; }}
QPushButton:disabled, QToolButton:disabled {{ color: {dim}; background: {panel}; }}
QPushButton:focus {{ border-color: {accent}; }}
QPushButton#primary {{ background: {accent}; border-color: {accent}; color: {on_accent}; font-weight: 700; padding: 8px 18px; }}
QPushButton#primary:disabled {{ background: {field}; border-color: {line}; color: {dim}; }}
QPushButton:checked {{ border-color: {accent}; }}
QPlainTextEdit, QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{ background: {field}; border: 1px solid {line}; border-radius: 6px; padding: 5px 7px; selection-background-color: {accent}; selection-color: {on_accent}; }}
QPlainTextEdit:focus, QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{ border-color: {accent}; }}
QComboBox::drop-down {{ border: none; width: 24px; }}
QComboBox::down-arrow {{ image: url("{res}/arrow.png"); width: 12px; height: 12px; }}
QComboBox QAbstractItemView {{ background: {panel}; border: 1px solid {line}; selection-background-color: {select}; selection-color: {text}; }}
QTableWidget {{ background: {panel}; border: none; gridline-color: {line}; selection-background-color: {select}; selection-color: {text}; outline: none; }}
QTableWidget QLineEdit {{ border-radius: 0; padding: 0 4px; }}
QHeaderView {{ background: {panel}; border: none; }}
QHeaderView::section {{ background: {panel}; color: {dim}; border: none; border-bottom: 1px solid {line}; padding: 6px; }}
QTableCornerButton::section {{ background: {panel}; border: none; }}
QProgressBar {{ background: {field}; border: none; border-radius: 3px; max-height: 6px; min-height: 6px; }}
QProgressBar::chunk {{ background: {accent}; border-radius: 3px; }}
QScrollBar:vertical {{ background: transparent; width: 11px; }}
QScrollBar::handle:vertical {{ background: {line}; border-radius: 5px; min-height: 28px; }}
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; height: 0; }}
QScrollBar:horizontal {{ height: 0; }}
QSlider::groove:horizontal {{ height: 4px; background: {line}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {accent}; border-radius: 2px; }}
QSlider::handle:horizontal {{ width: 12px; margin: -4px 0; border-radius: 6px; background: {text}; }}
QCheckBox::indicator {{ width: 15px; height: 15px; border: 1px solid {dim}; border-radius: 4px; background: {field}; }}
QCheckBox::indicator:checked {{ image: url("{res}/check.png"); background: {accent}; border-color: {accent}; }}
QToolTip {{ background: {panel}; color: {text}; border: 1px solid {line}; padding: 4px; }}
QTabWidget::pane {{ border: none; }}
QTabBar::tab {{ background: transparent; color: {dim}; padding: 9px 14px; border-bottom: 2px solid transparent; }}
QTabBar::tab:selected {{ color: {text}; border-bottom-color: {accent}; }}
QScrollBar#time {{ height: 11px; background: transparent; }}
QScrollBar#time::handle {{ background: {line}; border-radius: 5px; min-width: 28px; }}
QScrollBar#time::add-line, QScrollBar#time::sub-line {{ width: 0; }}
QSplitter::handle {{ background: transparent; }}
""".format(res=RES, **c)


def wrap(text, fm, width):
    """libass의 기본 줄바꿈과 같은 방식: 넘치면 나누고 두 줄 길이를 비슷하게 맞춘다."""
    out = []
    for para in text.split("\n"):
        lines = [[]]
        for w in para.split():
            if lines[-1] and fm.horizontalAdvance(" ".join(lines[-1] + [w])) > width:
                lines.append([])
            lines[-1].append(w)

        def ln(ws):
            return fm.horizontalAdvance(" ".join(ws))
        for a, b in zip(lines, lines[1:]):
            while len(a) > 1 and abs(ln(a[:-1]) - ln(a[-1:] + b)) < abs(ln(a) - ln(b)):
                b.insert(0, a.pop())
        out += [" ".join(x) for x in lines]
    return out


def make_font(style, height):
    f = QFont(style.font)
    f.setBold(style.bold)
    f.setHintingPreference(QFont.PreferNoHinting)
    f.setPixelSize(200)
    # ASS의 글자 크기는 줄 높이 기준이라 Qt 글자 크기로 환산한다
    f.setPixelSize(max(1, round(200 * height / QFontMetricsF(f).height())))
    return f


def render_text(*args):
    """자막을 투명한 그림으로 그린다: (그림, 여백, 글자 너비, 글자 높이)."""
    return paint_text(*shape_text(*args))


def shape_text(text, st, width, size_px, s, ratio):
    """글자를 윤곽선으로 바꾼다. 글꼴을 쓰므로 화면 스레드에서만 부른다(두 곳에서 글꼴을 같이 만지지 않게)."""
    h = core.font_px(size_px, st) * s
    shift = {"orig": st.orig_y, "pron": st.pron_y, "main": 0.0}
    rows = []
    for raw, k, colors, role in zip(text.split("\n"), core.line_scales(text, st), core.line_colors(text, st),
                                    core.line_roles(text)):
        font = make_font(st, h * k)
        fm = QFontMetricsF(font)
        dy = size_px[1] * s * shift[role] / 100  # 이 줄만 위로 올리는 만큼(화면 픽셀)
        rows += [(t, font, fm, h * k, colors, dy, role) for t in wrap(raw, fm, width * .86)]
    base = sum(x[3] for x in rows)  # 따로 올리지 않았을 때의 높이. 아래쪽 끝(번역 줄)이 기준이다
    widest = max(fm.horizontalAdvance(t) for t, _, fm, *_ in rows)
    pad = math.ceil(h * (.3 + st.outline / 100 + core.SOFT * 2)) + 2
    y, tops = 0.0, []
    for row in rows:
        tops.append(y - row[5])
        y += row[3]
    up = max(0.0, -min(tops))                                       # 위로 넘친 만큼
    down = max(0.0, max(t + r[3] for t, r in zip(tops, rows)) - base)  # 아래로 넘친 만큼
    paths, roles = [], []
    for (t, font, fm, lh, colors, dy, role), top in zip(rows, tops):
        path = QPainterPath()
        path.addText(QPointF(pad + (widest - fm.horizontalAdvance(t)) / 2, pad + up + top + fm.ascent()), font, t)
        paths.append((path, lh, colors))
        roles.append((role, pad + up + top, lh))
    return paths, st, pad, widest, base + up, h, ratio, down, roles


def paint_text(paths, st, pad, widest, total, h, ratio, down=0.0, roles=()):
    """윤곽선에 테두리와 색을 입힌다. 오래 걸리지만 글꼴을 쓰지 않아 다른 스레드에서 불러도 된다.
    total은 기준선(번역 줄 아래 끝)까지의 높이, down은 그보다 아래로 내려간 줄의 높이."""
    image = QImage(max(1, math.ceil((widest + pad * 2) * ratio)), max(1, math.ceil((total + down + pad * 2) * ratio)),
                   QImage.Format_ARGB32_Premultiplied)
    image.setDevicePixelRatio(ratio)
    image.fill(0)
    p = QPainter(image)
    p.setRenderHint(QPainter.Antialiasing)
    if st.box:  # 상자는 줄을 따로 올리기 전 자리에 그린다(저장되는 영상과 같게)
        e = h * .22
        base = sum(lh for _, _, lh in roles) if roles else total
        p.fillRect(QRectF(pad - e, pad + total - base - e, widest + e * 2, base + e * 2), QColor(0, 0, 0, 153))
    for path, lh, (_, line) in paths:
        o = lh * st.outline / 100
        if o and not st.box:
            p.save()
            p.translate(h * .03, h * .03)
            stroke(p, path, QColor(0, 0, 0, 120), o, lh, st.soft)
            p.restore()
        if o:
            stroke(p, path, QColor(line), o, lh, st.soft)
    for path, _, (fill, _) in paths:
        p.fillPath(path, QColor(fill))
    p.end()
    return image, pad, widest, total, list(roles)


def stroke(p, path, color, o, lh, soft):
    """테두리. 번짐은 점점 좁고 진한 선을 겹쳐 흉내 낸다."""
    if not soft:
        p.strokePath(path, QPen(color, o * 2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        return
    sigma, n, done = lh * core.SOFT, 9, 0.0
    for i in range(n):
        d = 1.8 - 3.6 * i / (n - 1)  # 가장자리에서의 거리(표준편차 단위)
        want = 0.5 * (1 - math.erf(d / math.sqrt(2)))
        layer = QColor(color)
        layer.setAlphaF(color.alphaF() * (want - done) / (1 - done))
        done = want
        width = 2 * (o + d * sigma)
        if width > 0:
            p.strokePath(path, QPen(layer, width, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))


class VideoView(QWidget):
    """영상 위에 저장될 모습 그대로 자막을 그린다. 자막을 끌면 높이가 바뀐다."""
    margin_changed = Signal(float)
    line_moved = Signal(str, float)  # "orig"/"pron", 새 높이(%)
    clicked = Signal()

    def __init__(self):
        super().__init__()
        self.setMinimumSize(360, 220)
        self.frame = None
        self.image = None
        self.size_px = (1280, 720)
        self.text = ""
        self.style_ = core.Style()
        self.message = ""
        self.text_rect = QRectF()
        self.role_rects = []
        self.drag = None
        self.cache = {}              # 그려 둔 자막. 테두리 그리기가 무거워 한 번만 그린다
        self.cache_lock = threading.Lock()
        self.drawing = None
        self.setMouseTracking(True)

    def set_frame(self, frame):
        self.frame = frame
        self.update()

    def video_rect(self):
        w, h = self.size_px
        s = min(self.width() / w, self.height() / h)
        return QRectF((self.width() - w * s) / 2, (self.height() - h * s) / 2, w * s, h * s), s

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        p.fillRect(self.rect(), QColor("#000000"))
        r, s = self.video_rect()
        if self.frame is not None and self.frame.isValid():
            self.image = self.frame.toImage()
            self.frame = None
        if self.image is not None and not self.image.isNull():
            p.drawImage(r, self.image)
        if self.message:
            p.setPen(QColor("#c8ccd3"))
            p.drawText(self.rect(), Qt.AlignCenter | Qt.TextWordWrap, self.message)
        self.draw_text(p, r, s)

    def look(self, text, r, s):
        """같은 모습으로 그려지는 자막인지 구별하는 값. 높이(margin)는 그림이 아니라 위치라서 뺀다."""
        st = self.style_
        return (text, round(r.width()), round(s, 4), self.devicePixelRatioF(), st.font, st.size, st.px, st.bold, st.color,
                st.outline_color, st.outline, st.box, st.soft, st.orig, st.pron, st.orig_px, st.pron_px,
                st.orig_y, st.pron_y,
                st.orig_color, st.orig_outline, st.pron_color, st.pron_outline)

    def prepared(self, text, r, s):
        key = self.look(text, r, s)
        with self.cache_lock:
            got = self.cache.pop(key, None)
            if got is not None:
                self.cache[key] = got  # 최근에 쓴 것을 뒤로
        return key, got

    def remember(self, key, made):
        with self.cache_lock:
            self.cache[key] = made
            while len(self.cache) > 12:
                del self.cache[next(iter(self.cache))]

    def prepare(self, text):
        """다음에 나올 자막을 미리 뒤에서 그려 두어, 자막이 바뀌는 순간에도 멈칫하지 않게 한다."""
        if not text or (self.drawing and self.drawing.is_alive()):
            return
        r, s = self.video_rect()
        key, got = self.prepared(text, r, s)
        if got is None:
            shape = shape_text(text, replace(self.style_), r.width(), self.size_px, s, self.devicePixelRatioF())
            self.drawing = threading.Thread(target=lambda: self.remember(key, paint_text(*shape)), daemon=True)
            self.drawing.start()

    def draw_text(self, p, r, s):
        self.text_rect = QRectF()
        if not self.text:
            return
        key, got = self.prepared(self.text, r, s)
        if got is None:
            got = render_text(self.text, replace(self.style_), r.width(), self.size_px, s, self.devicePixelRatioF())
            self.remember(key, got)
        image, pad, w, h, roles = got
        top = r.bottom() - r.height() * self.style_.margin / 100 - h
        self.text_rect = QRectF(r.center().x() - w / 2, top, w, h)
        # 줄 역할마다 화면에서 차지하는 칸. Ctrl을 누르고 끌면 원문/발음 줄만 따로 올리고 내린다
        self.role_rects = [(role, QRectF(self.text_rect.x(), top - pad + y, w, lh)) for role, y, lh in roles]
        p.drawImage(QPointF(self.text_rect.x() - pad, top - pad), image)

    def role_at(self, pos):
        for role, rect in self.role_rects:
            if role in ("orig", "pron") and rect.adjusted(-8, 0, 8, 0).contains(pos):
                return role
        return None

    def over_text(self, pos):
        return (self.text_rect.adjusted(-8, -8, 8, 8).contains(pos)
                or any(r.adjusted(-8, 0, 8, 0).contains(pos) for _, r in self.role_rects))

    def mousePressEvent(self, e):
        role = self.role_at(e.position()) if e.modifiers() & Qt.ControlModifier else None
        if role:
            self.drag = (e.position().y(), getattr(self.style_, role + "_y"), role)
        elif self.over_text(e.position()):
            self.drag = (e.position().y(), self.style_.margin, None)
        else:
            self.clicked.emit()

    def mouseMoveEvent(self, e):
        over = self.drag or self.over_text(e.position())
        self.setCursor(Qt.SizeVerCursor if over else Qt.ArrowCursor)
        if self.drag:
            r, _ = self.video_rect()
            m = self.drag[1] + (self.drag[0] - e.position().y()) / r.height() * 100
            if self.drag[2]:
                self.line_moved.emit(self.drag[2], max(-50.0, min(50.0, round(m, 1))))
            else:
                self.margin_changed.emit(max(0.0, min(90.0, round(m, 1))))

    def mouseReleaseEvent(self, _):
        self.drag = None


class Timeline(QWidget):
    """소리 트랙과 자막 트랙. 자막 블록을 끌어 옮기거나 양 끝을 끌어 길이를 바꾼다."""
    seek = Signal(float)
    picked = Signal(int, str)             # 줄 번호, ""(하나만)/"toggle"(Ctrl)/"range"(Shift)
    boxed = Signal(list, bool)            # 끌어서 고른 줄들(Ctrl/Shift면 기존 선택 포함), 예비
    opened = Signal(int)
    drag_started = Signal()
    dragged = Signal(int, str, float)     # 줄 번호, move/start/end, 새 시각
    drag_done = Signal()
    view_changed = Signal()
    scrub_started = Signal()
    scrub_done = Signal(float)

    HEAD, RULER, AUDIO, SUBS = 52, 24, 64, 58
    EDGE = 7

    def __init__(self):
        super().__init__()
        self.setFixedHeight(self.RULER + self.AUDIO + self.SUBS + 8)
        self.setFocusPolicy(Qt.ClickFocus)
        self.setMouseTracking(True)
        self.cues, self.total, self.pos, self.current = [], 1.0, 0.0, -1
        self.selected = set()
        self.colors = DARK
        self.peaks = self.voice = None
        self.left, self.scale = 0.0, 0.0  # 왼쪽 끝 시각, 1초당 픽셀(0=전체 보기)
        self.press = None
        self.active = False
        self.snap_x = None
        self.box = None    # 빈 자막 칸을 끌어 여러 줄을 고를 때 (시작 x, 지금 x)
        self.pending = -1  # 여러 줄 선택 중 하나를 그냥 누르면, 끌지 않고 놓을 때 그 줄만 고른다
        self.follow = True  # 재생 위치를 따라 화면을 넘길지. 직접 움직이면 꺼진다
        # 끌다가 왼쪽/오른쪽 끝에 닿으면 그쪽으로 저절로 넘긴다
        self.edge_timer = QTimer(self, interval=30)
        self.edge_timer.timeout.connect(self.edge_scroll)
        self.drag_x, self.drag_mods = 0.0, Qt.NoModifier

    # ---- 좌표

    def span(self):
        return max(10, self.width() - self.HEAD)

    def fit(self):
        return self.span() / self.total

    def px(self):
        return max(self.scale, self.fit())

    def x(self, t):
        return self.HEAD + (t - self.left) * self.px()

    def t(self, x):
        return self.left + (x - self.HEAD) / self.px()

    def scroll_to(self, left):
        """사람이 직접 움직인 경우. 재생 중이라도 보던 자리를 지킨다."""
        self.follow = False
        self.set_left(left)

    def follow_play(self):
        """재생 위치가 화면 밖으로 나가면 다음 쪽으로 넘긴다."""
        shown = self.left <= self.pos <= self.left + self.span() / self.px()
        if shown:
            self.follow = True  # 보던 자리로 재생 위치가 들어오면 다시 따라간다
        elif self.follow:
            self.set_left(self.pos - self.span() / self.px() * 0.05)

    def set_left(self, left):
        self.left = max(0.0, min(left, self.total - self.span() / self.px()))
        self.view_changed.emit()
        self.update()

    def zoom(self, factor, at=None):
        """at(픽셀) 위치의 시각이 그대로 있도록 확대한다. 기본은 재생 위치."""
        if at is None:
            at = self.x(self.pos)
            if not self.HEAD <= at <= self.width():
                at = self.HEAD + self.span() / 2
        t = self.t(at)
        self.scale = max(self.fit(), min(400.0, self.px() * factor))
        self.set_left(t - (at - self.HEAD) / self.px())

    def zoom_fit(self):
        self.scale = 0.0
        self.set_left(0.0)

    def reveal(self, t, t2=None):
        """시각 t가 보이도록 움직인다."""
        wide = self.span() / self.px()
        if t < self.left or (t2 or t) > self.left + wide:
            self.set_left(t - wide * 0.15)

    def resizeEvent(self, _):
        self.set_left(self.left)

    def wheelEvent(self, e):
        d = e.angleDelta().y() or e.angleDelta().x()
        if e.modifiers() & Qt.ControlModifier:
            self.zoom(1.25 ** (d / 120), max(self.HEAD, e.position().x()))
        else:
            self.scroll_to(self.left - d / 120 * 60 / self.px())
        e.accept()

    # ---- 그리기

    def wave(self, p, data, color, top, height):
        if data is None or not len(data):
            return
        n, mid = self.span(), top + height / 2
        edges = ((self.left + np.arange(n + 1) / self.px()) / core.HOP).astype(int)
        last = int(np.searchsorted(edges, len(data)))
        if last < 2:
            return
        edges = edges[:last]
        v = np.minimum(np.maximum.reduceat(data, edges), 1.0) * (height / 2 - 2)
        p.setPen(QPen(QColor(color), 1))
        p.drawLines([QLineF(self.HEAD + i, mid - h, self.HEAD + i, mid + h)
                     for i, h in enumerate(v[:last - 1].tolist()) if h >= .3])

    def paintEvent(self, _):
        p = QPainter(self)
        c, w = self.colors, self.width()
        a0, s0 = self.RULER, self.RULER + self.AUDIO + 4
        p.fillRect(self.rect(), QColor(c["panel"]))
        p.fillRect(self.HEAD, a0, w, self.AUDIO, QColor(c["field"]))
        p.fillRect(self.HEAD, s0, w, self.SUBS, QColor(c["field"]))
        p.setPen(QColor(c["dim"]))
        p.drawText(QRectF(0, a0, self.HEAD - 8, self.AUDIO), Qt.AlignVCenter | Qt.AlignLeft, "소리")
        p.drawText(QRectF(0, s0, self.HEAD - 8, self.SUBS), Qt.AlignVCenter | Qt.AlignLeft, "자막")
        p.setClipRect(self.HEAD, 0, w, self.height())
        # 눈금
        step = next((s for s in (.1, .2, .5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 1800)
                     if s * self.px() >= 74), 3600)
        k = int(self.left / step)
        while (x := self.x(k * step)) < w:
            t = k * step
            p.setPen(QColor(c["line"]))
            p.drawLine(QPointF(x, 16), QPointF(x, s0 + self.SUBS))
            p.setPen(QColor(c["dim"]))
            text = f"{int(t + 1e-6) // 60:02}:{int(t + 1e-6) % 60:02}"
            if step < 1:
                text += f":{frame_of(t) % max(1, round(FPS)):02}" if FPS else f".{round(t * 10) % 10}"
            p.drawText(QPointF(x + 4, 13), text)
            k += 1
        # 원래 소리는 흐리게, 분리한 목소리는 진하게
        self.wave(p, self.peaks, c["wave"], a0, self.AUDIO)
        self.wave(p, self.voice, c["accent"], a0, self.AUDIO)
        # 자막 블록
        p.setRenderHint(QPainter.Antialiasing)
        fm = p.fontMetrics()
        for i, q in enumerate(self.cues):
            x1, x2 = self.x(q.start), self.x(q.end)
            if x2 < self.HEAD or x1 > w:
                continue
            sel = i in self.selected
            r = QRectF(x1 + .5, s0 + 3, max(2.0, x2 - x1 - 1), self.SUBS - 6)
            p.setPen(QPen(QColor(c["text"] if sel else c["review_text"] if q.review else c["accent"]),
                          2 if sel else 1))
            p.setBrush(QColor(c["review"] if q.review else c["select"]))
            p.drawRoundedRect(r, 4, 4)
            if r.width() > 36:
                p.setPen(QColor(c["review_text"] if q.review else c["text"]))
                lines = q.text.split("\n")[:3]
                h = min(16, (r.height() - 4) / len(lines))
                left = max(r.left(), self.HEAD) + 6  # 블록이 왼쪽으로 잘려도 글자는 보이게
                y = r.center().y() - h * len(lines) / 2
                for n, line in enumerate(lines):
                    p.drawText(QRectF(left, y + n * h, r.right() - left - 4, h), Qt.AlignVCenter | Qt.AlignLeft,
                               fm.elidedText(line, Qt.ElideRight, max(0, int(r.right() - left - 4))))
        p.setRenderHint(QPainter.Antialiasing, False)
        if self.snap_x is not None:
            p.setPen(QPen(QColor(c["review_text"]), 1, Qt.DashLine))
            p.drawLine(QPointF(self.snap_x, a0), QPointF(self.snap_x, self.height()))
        if self.box:
            x1, x2 = sorted(self.box)
            p.setPen(QPen(QColor(c["accent"]), 1, Qt.DashLine))
            p.setBrush(QColor(0, 0, 0, 0))
            p.drawRect(QRectF(max(x1, self.HEAD), s0 + 1, x2 - max(x1, self.HEAD), self.SUBS - 2))
        x = self.x(self.pos)
        p.fillRect(QRectF(x - 1, 0, 2, self.height()), QColor(c["play"]))
        p.setBrush(QColor(c["play"]))
        p.setPen(Qt.NoPen)
        p.drawPolygon(QPolygonF([QPointF(x - 6, 0), QPointF(x + 6, 0), QPointF(x, 9)]))

    # ---- 마우스

    def hit(self, pos):
        """(줄 번호, move/start/end). 빈 곳이면 (-1, "")."""
        if pos.y() < self.RULER + self.AUDIO + 4 or pos.x() < self.HEAD:
            return -1, ""
        x = pos.x()
        for i, q in enumerate(self.cues):
            x1, x2 = self.x(q.start), self.x(q.end)
            if x1 <= x <= x2:
                # 작은 블록은 양 끝을 좁게 잡아, 웬만하면 옮기기로 잡히게 한다
                edge = 0 if x2 - x1 < 18 else min(self.EDGE, (x2 - x1) / 6)
                return i, "start" if x - x1 < edge else "end" if x2 - x < edge else "move"
        return -1, ""

    def mousePressEvent(self, e):
        if e.button() != Qt.LeftButton or not self.isEnabled():
            return
        i, part = self.hit(e.position())
        mods = e.modifiers()
        if i < 0:
            if e.position().y() >= self.RULER + self.AUDIO + 4 and e.position().x() >= self.HEAD:
                # 자막 칸의 빈 곳: 그냥 누르면 그 자리로 가고, 끌면 둘러싼 자막들을 고른다
                x = e.position().x()
                add = bool(mods & (Qt.ControlModifier | Qt.ShiftModifier))
                self.press = ("box", x, set(self.selected) if add else set())
                self.box = None
                return
            self.press = ("seek",)
            self.follow = True
            self.scrub_started.emit()
            self.scrub(e.position().x())
            return
        mode = "range" if mods & Qt.ShiftModifier else "toggle" if mods & Qt.ControlModifier else ""
        group = part == "move" and i in self.selected and len(self.selected) > 1
        self.pending = -1
        if group and not mode:
            self.pending = i  # 여러 줄을 함께 끌 수 있게 지금은 선택을 그대로 둔다
        elif mode == "toggle" and i in self.selected and part == "move":
            self.pending = -2 - i  # Ctrl로 이미 고른 줄을 누르면, 끌지 않았을 때만 선택에서 뺀다
            group = len(self.selected) > 1
        else:
            self.picked.emit(i, mode)
            group = part == "move" and i in self.selected and len(self.selected) > 1
        q = self.cues[i]
        x0 = e.position().x()
        self.press = (part, i, x0, q.start, q.end, self.t(x0), set(self.selected) if group else {i})

    def mouseMoveEvent(self, e):
        x = e.position().x()
        if not self.press:
            part = self.hit(e.position())[1]
            self.setCursor({"move": Qt.OpenHandCursor, "": Qt.ArrowCursor}.get(part, Qt.SizeHorCursor))
            return
        self.drag_x, self.drag_mods = x, e.modifiers()
        self.drag_to(x, e.modifiers())
        if self.edge_speed(x) and not self.edge_timer.isActive():
            self.edge_timer.start()

    def edge_speed(self, x):
        """끝에서 얼마나 안쪽/바깥에 있는지에 따라 넘길 속도(픽셀/번). 가운데면 0."""
        zone = 36
        if x < self.HEAD + zone:
            return -min(40.0, (self.HEAD + zone - x) / 2)
        if x > self.width() - zone:
            return min(40.0, (x - self.width() + zone) / 2)
        return 0.0

    def edge_scroll(self):
        v = self.edge_speed(self.drag_x)
        whole = self.span() / self.px() >= self.total - 1e-6
        if not self.press or not v or whole:
            self.edge_timer.stop()
            return
        before = self.left
        self.follow = False
        self.set_left(self.left + v / self.px())
        if self.left != before:
            self.drag_to(self.drag_x, self.drag_mods)
        else:
            self.edge_timer.stop()  # 맨 끝에 닿았다

    def drag_to(self, x, mods):
        if self.press[0] == "seek":
            self.scrub(x)
            return
        if self.press[0] == "box":
            x0 = self.press[1]
            if self.box is None and abs(x - x0) < 4:
                return
            self.box = (x0, x)
            a, b = sorted((self.t(x0), self.t(x)))
            inside = {k for k, q in enumerate(self.cues) if q.end > a and q.start < b}
            self.boxed.emit(sorted(inside | self.press[2]), False)
            self.update()
            return
        part, i, x0, start, end, t0, group = self.press
        if not self.active:
            if abs(self.t(x) - t0) * self.px() < 4:
                return  # 그냥 누른 것은 이동으로 치지 않는다
            self.active = True
            self.base = list(self.cues)  # 끌면서 순서가 바뀌므로 처음 상태를 기준으로 맞춘다
            self.drag_started.emit()
        # 끄는 동안 화면이 넘어가도 맞도록 픽셀이 아니라 시각의 차이로 옮긴다
        t = (end if part == "end" else start) + (self.t(x) - t0)
        self.snap_x = None
        if not mods & Qt.AltModifier:
            marks = [self.pos] + [m for k, q in enumerate(self.base) if k not in group for m in (q.start, q.end)]
            tries = [(abs(m - t), m, m) for m in marks]
            if part == "move":  # 옮길 때는 끝도 다른 자막에 맞춰 붙는다
                tries += [(abs(m - t - (end - start)), m - (end - start), m) for m in marks]
            far, near, mark = min(tries)
            if far * self.px() < 7:
                t, self.snap_x = near, self.x(mark)
        self.dragged.emit(i, part, max(0.0, t))

    def scrub(self, x):
        x = max(self.HEAD, min(self.width(), x))
        self.pos = max(0.0, min(self.total, self.t(x)))
        self.seek.emit(self.pos)
        self.update()

    def mouseReleaseEvent(self, e):
        self.edge_timer.stop()
        self._release_x = e.position().x()
        if self.press and self.press[0] == "seek":
            self.press = None
            self.scrub_done.emit(self.pos)
            return
        if self.press and self.press[0] == "box":
            box, self.press, self.box = self.box, None, None
            if box is None:  # 끌지 않고 눌렀다 놓았으면 그 자리로 간다
                self.follow = True
                self.scrub(self._release_x)
                self.scrub_done.emit(self.pos)
            self.update()
            return
        moved, self.press, self.active, self.snap_x = self.active, None, False, None
        pending, self.pending = self.pending, -1
        if moved:
            self.drag_done.emit()
        elif pending >= 0:
            self.picked.emit(pending, "")
        elif pending <= -2:
            self.picked.emit(-2 - pending, "toggle")
        self.update()

    def mouseDoubleClickEvent(self, e):
        i, _ = self.hit(e.position())
        if i >= 0:
            self.opened.emit(i)


class CueTable(QTableWidget):
    """한글 입력 상태에서도 T, Y 같은 단축키가 글자로 먹히지 않게 하는 표. 칸을 고칠 때는 평소처럼 입력된다."""

    def inputMethodQuery(self, query):
        return False if query == Qt.ImEnabled else super().inputMethodQuery(query)


class TimeEdit(QLineEdit):
    """01:23.45 형식의 시간 입력. Enter로 적용, 위아래 키와 휠로 0.01초씩 조절."""
    committed = Signal(float)

    def __init__(self, tip):
        super().__init__()
        self.setFixedWidth(100)
        self.setToolTip(tip + "\nEnter: 적용, ↑↓: 0.01초(프레임 표시일 때 1프레임), PageUp/PageDown: 0.1초(10프레임)")
        self.value = 0.0
        self.editingFinished.connect(self.commit)

    def show_value(self, v):
        self.value = v
        if not (self.hasFocus() and self.isModified()):
            self.setText(fmt(v))

    def commit(self):
        if not self.isModified():
            return
        self.setModified(False)
        try:
            v = parse(self.text())
        except ValueError:
            self.setText(fmt(self.value))
            return
        self.committed.emit(v)

    def step(self, d):
        try:
            v = parse(self.text())
        except ValueError:
            v = self.value
        self.setModified(False)
        self.committed.emit(max(0.0, v + d))

    def keyPressEvent(self, e):
        one = 1 / FPS if FPS else .01
        d = {Qt.Key_Up: one, Qt.Key_Down: -one, Qt.Key_PageUp: one * 10, Qt.Key_PageDown: -one * 10}.get(e.key())
        if d:
            self.step(d)
        else:
            super().keyPressEvent(e)

    def wheelEvent(self, e):
        if self.hasFocus():
            one = 1 / FPS if FPS else .01
            self.step(one if e.angleDelta().y() > 0 else -one)
            e.accept()


FPS = 0.0  # 0이 아니면 시간을 프레임 단위(시:분:초:프레임)로 보여 준다


def frame_of(t, fps=None):
    """t초가 들어 있는 프레임 번호."""
    return int(math.floor(t * (fps or FPS) + 1e-6))


def fmt(t):
    if FPS:
        n = frame_of(max(0.0, t))
        per = max(1, round(FPS))  # 29.97fps도 30프레임마다 1초로 센다(프리미어의 NDF와 같은 방식)
        sec, ff = divmod(n, per)
        return f"{sec // 3600:02}:{sec // 60 % 60:02}:{sec % 60:02}:{ff:02}"
    cs = round(t * 100)
    return f"{cs // 6000:02}:{cs // 100 % 60:02}.{cs % 100:02}"


def parse(s):
    """'01:23.45'(분:초) 또는 프레임 표시일 때 '00:01:23:12'(시:분:초:프레임)."""
    s = s.strip()
    if FPS and "." not in s:
        parts = [int(x) for x in s.split(":")]
        if not 1 <= len(parts) <= 4 or any(x < 0 for x in parts):
            raise ValueError
        ff = parts[-1]
        sec = sum(x * 60 ** k for k, x in enumerate(reversed(parts[:-1])))
        value = (sec * max(1, round(FPS)) + ff) / FPS
    else:
        m, _, sec = s.rpartition(":")
        h, _, m = m.rpartition(":")
        value = float(sec) + 60 * int(m or 0) + 3600 * int(h or 0)
    if not 0 <= value < 360000:
        raise ValueError
    return value


def default_font():
    return {"win32": "Malgun Gothic", "darwin": "Apple SD Gothic Neo"}.get(sys.platform, "Noto Sans CJK KR")
