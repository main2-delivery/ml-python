"""자동 발주 노트북 그래프 공통 모양 (DUDU-42, 실사 보정 노트북과 같은 모양). 색: 파랑·주황·청록 (색약 구분 통과)"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager

BLUE, ORANGE, AQUA, GRAY, INK, INK2 = "#2a78d6", "#eb6834", "#1baf7a", "#a3a29b", "#0b0b0b", "#5f5e5a"


def setup():
    """한글 글꼴(있으면 Noto Sans CJK, Colab 은 나눔) + 차분한 축"""
    names = {f.name for f in font_manager.fontManager.ttflist}
    family = next((n for n in ("Noto Sans CJK KR", "NanumGothic", "Malgun Gothic", "AppleGothic") if n in names), None)
    if family is None:
        for f in font_manager.findSystemFonts():
            if "NotoSansCJK" in f or "Nanum" in f:
                font_manager.fontManager.addfont(f)
        names = {f.name for f in font_manager.fontManager.ttflist}
        family = next((n for n in ("Noto Sans CJK KR", "NanumGothic") if n in names), "sans-serif")
    plt.rcParams.update({
        "font.family": family, "font.size": 10.5, "axes.unicode_minus": False,
        "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb",
        "axes.edgecolor": "#c9c8c1", "axes.labelcolor": "#3d3d3a", "xtick.color": INK2, "ytick.color": INK2,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#e8e7e2", "grid.linewidth": 0.8, "axes.axisbelow": True,
    })


def titled(fig, main, sub=""):
    fig.text(0.01, 1.05, main, fontsize=13, weight="bold", ha="left", va="bottom")
    if sub:
        fig.text(0.01, 1.0, sub, fontsize=9.5, color=INK2, ha="left", va="bottom")


def save(fig, folder: Path, name: str):
    folder.mkdir(exist_ok=True)
    fig.savefig(folder / name, dpi=160, bbox_inches="tight")
    return folder / name
