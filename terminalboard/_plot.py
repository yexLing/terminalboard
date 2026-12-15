"""Thin adapter over plotext so the renderer works on both major versions.

plotext 5.x exposes a module-level, stateful API (``plt.plot(...)``,
``plt.build()``); plotext 6.0 replaced it with a figure object
(``plotext.figure.signal(...)``, ``figure.build().string()``) and dropped
``clear_figure`` and the private ``_core`` module we used to reset state.
This module hides that difference behind one tiny interface — the only
plotting features terminalboard actually needs.
"""
from __future__ import annotations

import re
from typing import Sequence

# plotext 6 paints every cell of ``figure.line()`` with a white *background*
# even on themes that leave the canvas unpainted (so a cursor line comes out
# white-on-white). For the transparent themes we strip background codes from
# the finished render; nothing else in those themes sets one.
_BG_RE = re.compile(r"\x1b\[48;[0-9;]*m")
_TRANSPARENT_6 = {"simple", "colorless"}

# plotext 5 theme names -> closest plotext 6 theme. Names present in both
# versions pass through unchanged; anything unknown falls back to "simple",
# which (like 5's "pro") paints no background so the terminal shows through.
_THEME_5_TO_6 = {
    "pro": "simple",
    "clear": "simple",
    "elegant": "simple",
    "mature": "simple",
    "serious": "simple",
    "grandpa": "simple",
}
_THEMES_6 = {
    "default", "simple", "colorless", "dusk", "sand", "wine", "garden",
    "dark", "dreamland", "retro", "windows", "matrix",
}


def _is_v6(plotext) -> bool:
    return hasattr(plotext, "figure") and not hasattr(plotext, "plot")


class Plot:
    """One chart: sized, themed, then drawn into a multi-line string.

    ``line`` adds a connected series; ``xlim``/``ylim``/``logy``/``vline``/
    ``xlabel`` are optional decorations; ``build`` returns the rendered text
    (``\\n``-separated rows, ANSI-colored).
    """

    def __init__(self, width: int, height: int, theme: str):
        import plotext

        self._p = plotext
        self._v6 = _is_v6(plotext)
        if self._v6:
            f = plotext.figure
            f.clear()
            f.plot_size(width, height)
            self._theme = self._theme6(theme)
            f.theme(self._theme)
            self._f = f
        else:
            self._reset5()
            plotext.plotsize(width, height)
            plotext.theme(theme)

    # -- version plumbing --------------------------------------------------

    def _reset5(self) -> None:
        """Fully reset plotext 5's global figure (clear_figure only re-inits the
        active subplot, leaking state across calls)."""
        try:
            import plotext._core as _pc  # type: ignore[import-not-found]
            _pc._figure.__init__()
        except Exception:
            self._p.clear_figure()

    @staticmethod
    def _theme6(theme: str) -> str:
        if theme in _THEMES_6:
            return theme
        return _THEME_5_TO_6.get(theme, "simple")

    # -- drawing -------------------------------------------------------------

    def line(self, xs: Sequence[float], ys: Sequence[float], marker: str,
             color: str) -> None:
        if self._v6:
            p, f = self._p, self._f
            sig = f.signal(list(xs), list(ys), marker=p.marker(marker, pixel=color))
            f.draw(sig.lines())
        else:
            self._p.plot(xs, ys, marker=marker, color=color)

    def xlim(self, lo: float, hi: float) -> None:
        if self._v6:
            self._f.ruler("x", 0).lim(lo, hi)
        else:
            self._p.xlim(lo, hi)

    def ylim(self, lo: float, hi: float) -> None:
        if self._v6:
            self._f.ruler("y", 0).lim(lo, hi)
        else:
            self._p.ylim(lo, hi)

    def logy(self) -> bool:
        """Switch the y axis to log scale; returns False if plotext refused."""
        try:
            if self._v6:
                self._f.ruler("y", 0).scale("log")
            else:
                self._p.yscale("log")
            return True
        except Exception:
            return False

    def vline(self, x: float, color: str = "white") -> None:
        try:
            if self._v6:
                self._f.line(x, orientation="v", pixel=color)
            else:
                self._p.vertical_line(x, color=color)
        except Exception:
            pass

    def xlabel(self, text: str) -> None:
        try:
            if self._v6:
                self._f.label(text, axis="x")
            else:
                self._p.xlabel(text)
        except Exception:
            pass

    def build(self) -> str:
        if self._v6:
            out = self._f.build().string()
            if self._theme in _TRANSPARENT_6:
                out = _BG_RE.sub("", out)
            return out
        return self._p.build()


def plotext_version() -> str:
    """Installed plotext version string (for --version / bug reports)."""
    try:
        from importlib.metadata import version
        return version("plotext")
    except Exception:  # pragma: no cover
        return "unknown"
