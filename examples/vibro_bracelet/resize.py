"""Resizable, collapsible panes on top of MyoGestic's ``Grid``.

- Drag a gap between panes to resize them.
- A pane's corner buttons collapse it to a one-line bar (the pane above, or below for
  the top one, takes the space) or pop it out into its own OS window. Clicking the bar,
  or closing that window, brings the pane back.
- Right-click a pane's heading for the same actions plus collapse others, expand all
  and reset layout.

``Grid`` tracks are fixed at construction, so this rewrites them at runtime. It uses
Grid internals (``_row_tracks``, ``_col_tracks``, ``_place``, ``_resolve_tracks``) and
is tied to the MyoGestic version it was written against.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass

from imgui_bundle import icons_fontawesome_6 as fa
from imgui_bundle import imgui

from myogestic import Fr, Grid, Px
from myogestic._scale import current_scale
from myogestic.grid import GUTTER, _resolve_tracks
from myogestic.widgets.common import muted, panel_header, primary

MIN_PX = 60.0  # smallest pane size when dragging, logical px
COLLAPSED_PX = 50.0  # collapsed pane: window padding + one heading line, logical px
CORNER_PX = 12.0  # corner button, fits inside the theme's window padding
POPOUT_SIZE = (900, 520)  # first size of a popped-out window, logical px
ICON_COLLAPSED = fa.ICON_FA_CHEVRON_RIGHT
ICON_POPPED = fa.ICON_FA_UP_RIGHT_FROM_SQUARE


def resize_tracks(tracks: list, i: int, delta: float, sizes: list[float]) -> list:
    """Move the boundary between track ``i`` and ``i + 1`` by ``delta`` logical px.

    ``sizes`` are the tracks' current sizes in logical px. Fixed (Px) tracks change by
    the delta; flexible (Fr) tracks absorb it, or share it by weight when both are Fr.
    """
    a, b = tracks[i], tracks[i + 1]
    ha, hb = sizes[i], sizes[i + 1]
    delta = max(MIN_PX - ha, min(hb - MIN_PX, delta))
    out = list(tracks)
    if isinstance(a, Px):
        out[i] = Px(ha + delta)
    if isinstance(b, Px):
        out[i + 1] = Px(hb - delta)
    if isinstance(a, Fr) and isinstance(b, Fr) and ha + hb > 0:
        total = a.value + b.value
        out[i] = Fr(total * (ha + delta) / (ha + hb))
        out[i + 1] = Fr(total * (hb - delta) / (ha + hb))
    return out


def collapsed_tracks(base: list, collapsed: set[int], total: float) -> list:
    """Tracks with the ``collapsed`` rows shrunk to a heading line.

    Each collapsed row gives its space to the nearest open row above it (below, if
    none is above). ``total`` is the space the tracks share, logical px.
    """
    if not collapsed:
        return list(base)
    sizes = _resolve_tracks(base, total, 1.0)
    open_rows = [i for i in range(len(base)) if i not in collapsed]
    if not open_rows:
        return [Px(COLLAPSED_PX)] * len(base)
    gain = dict.fromkeys(open_rows, 0.0)
    for i in collapsed:
        above = [r for r in open_rows if r < i]
        receiver = above[-1] if above else min(open_rows)
        gain[receiver] += sizes[i] - COLLAPSED_PX
    out: list = [Px(COLLAPSED_PX) if i in collapsed else Px(sizes[i]) for i in range(len(base))]
    # Receivers become flexible, weighted by their target size, so the column still
    # fills the window when it is resized.
    for r, g in gain.items():
        if g:
            out[r] = Fr(max(sizes[r] + g, 1.0))
    if not any(isinstance(t, Fr) for t in out):
        out[open_rows[0]] = Fr(1)
    return out


@dataclass(frozen=True)
class Gap:
    """Draggable boundary after column (``axis="col"``) or row (``"row"``) ``index``.

    ``span`` is the range of rows (for a column gap) or columns (for a row gap) it covers.
    """

    axis: str
    index: int
    span: tuple[int, int]


class GridResizer:
    """Invisible handles on the given gaps; dragging resizes the neighbouring panes."""

    def __init__(self, grid: Grid, gaps: list[Gap]) -> None:
        self._grid = grid
        self._gaps = gaps
        self.on_change = None  # called with the axis after a drag changes tracks

    def sizes(self, axis: str) -> list[float]:
        """Current track sizes, logical px."""
        g, scale = self._grid, current_scale()
        if axis == "col":
            return [g._place((0, 1, c, c + 1))[1].x / scale for c in range(g.cols)]
        return [g._place((r, r + 1, 0, 1))[1].y / scale for r in range(g.rows)]

    def ui(self) -> None:
        """Draw the handles. Call after the grid's panes, in the same window."""
        g = self._grid
        gutter = GUTTER * current_scale()
        for n, gap in enumerate(self._gaps):
            lo, hi = gap.span
            if gap.axis == "col":
                pos, size = g._place((lo, hi + 1, gap.index, gap.index + 1))
                origin = imgui.ImVec2(pos.x + size.x, pos.y)
                extent = imgui.ImVec2(gutter, size.y)
                cursor = imgui.MouseCursor_.resize_ew
            else:
                pos, size = g._place((gap.index, gap.index + 1, lo, hi + 1))
                origin = imgui.ImVec2(pos.x, pos.y + size.y)
                extent = imgui.ImVec2(size.x, gutter)
                cursor = imgui.MouseCursor_.resize_ns
            if extent.x < 1 or extent.y < 1:
                continue
            imgui.set_cursor_pos(origin)
            imgui.invisible_button(f"##gap_{n}", extent)
            if imgui.is_item_hovered() or imgui.is_item_active():
                imgui.set_mouse_cursor(cursor)
            if imgui.is_item_active():
                d = imgui.get_io().mouse_delta
                delta = (d.x if gap.axis == "col" else d.y) / current_scale()
                if delta:
                    sizes = self.sizes(gap.axis)
                    if gap.axis == "col":
                        g._col_tracks = resize_tracks(g._col_tracks, gap.index, delta, sizes)
                    else:
                        g._row_tracks = resize_tracks(g._row_tracks, gap.index, delta, sizes)
                    if self.on_change is not None:
                        self.on_change(gap.axis)


class PaneColumn:
    """A single-column ``Grid`` of panes that can be resized, collapsed and popped out.

    Each pane is drawn by a zero-argument callable, so the same content can go in the
    grid or in its own window. A collapsed or popped-out pane leaves a one-line bar
    in the grid; clicking the bar brings it back.

    Parameters
    ----------
    names
        Pane names, top to bottom.
    heights
        Row tracks, one per pane.
    titles
        Display title per pane name; defaults to the capitalised name.
    """

    def __init__(self, names: list[str], heights: list, titles: dict | None = None) -> None:
        self.names = list(names)
        self.titles = {n: (titles or {}).get(n, n.capitalize()) for n in self.names}
        self.grid = Grid.areas("\n".join(names), row_height=list(heights))
        self._base = list(heights)
        self._initial = list(heights)
        self.collapsed: set[int] = set()
        self.popped: set[int] = set()
        self._bodies: dict[str, Callable[[], None]] = {}
        self._resizer = GridResizer(
            self.grid, [Gap("row", i, (0, 0)) for i in range(len(names) - 1)]
        )
        self._resizer.on_change = self._dragged

    # --- state ---

    def _dragged(self, _axis: str) -> None:
        if not (self.collapsed or self.popped):
            self._base = list(self.grid._row_tracks)

    def _relayout(self, total: float | None = None) -> None:
        if total is None:
            total = sum(self._resizer.sizes("row"))
        self.grid._row_tracks = collapsed_tracks(self._base, self.collapsed | self.popped, total)

    def toggle(self, name: str, total: float | None = None) -> None:
        """Collapse or expand pane ``name``. ``total``: column height, logical px."""
        self.collapsed ^= {self.names.index(name)}
        self._relayout(total)

    def expand_all(self, total: float | None = None) -> None:
        """Expand every collapsed pane (popped-out panes stay out)."""
        self.collapsed = set()
        self._relayout(total)

    def collapse_others(self, name: str, total: float | None = None) -> None:
        """Collapse every pane except ``name``."""
        keep = self.names.index(name)
        self.collapsed = {i for i in range(len(self.names)) if i != keep}
        self._relayout(total)

    def reset(self, total: float | None = None) -> None:
        """Original sizes, every pane expanded and back in the grid."""
        self._base = list(self._initial)
        self.collapsed = set()
        self.popped = set()
        self._relayout(total)

    def pop_out(self, name: str, total: float | None = None) -> None:
        """Show pane ``name`` in its own window."""
        i = self.names.index(name)
        self.popped.add(i)
        self.collapsed.discard(i)
        self._relayout(total)

    def bring_back(self, name: str, total: float | None = None) -> None:
        """Put a popped-out pane back in the grid."""
        self.popped.discard(self.names.index(name))
        self._relayout(total)

    # --- drawing ---

    def pane(self, name: str, body: Callable[[], None]) -> None:
        """Draw pane ``name``: its content, or a one-line bar if collapsed or popped out."""
        self._bodies[name] = body
        i = self.names.index(name)
        with self.grid.area(name):
            if i in self.popped:
                self._bar(
                    name,
                    ICON_POPPED,
                    "in its own window · click to bring back",
                    lambda: self.bring_back(name),
                )
            elif i in self.collapsed:
                self._bar(name, ICON_COLLAPSED, "", lambda: self.toggle(name))
            else:
                body()
                self._corner_buttons(name)
            self._context_menu(name)

    def gaps_ui(self) -> None:
        """Draw the drag handles between panes. Call after all panes."""
        self._resizer.ui()

    def popouts_ui(self) -> None:
        """Draw the popped-out panes as separate windows. Call once per frame."""
        for i in sorted(self.popped):
            name = self.names[i]
            body = self._bodies.get(name)
            if body is None:
                continue
            # Own OS window with the system title bar (minimise, maximise, close).
            cls = imgui.WindowClass()
            cls.viewport_flags_override_set = imgui.ViewportFlags_.no_auto_merge
            cls.viewport_flags_override_clear = (
                imgui.ViewportFlags_.no_decoration | imgui.ViewportFlags_.no_task_bar_icon
            )
            imgui.set_next_window_class(cls)
            main = imgui.get_main_viewport()
            scale = current_scale()
            imgui.set_next_window_pos(
                imgui.ImVec2(main.pos.x + 80 * scale, main.pos.y + 80 * scale),
                imgui.Cond_.appearing,
            )
            imgui.set_next_window_size(
                imgui.ImVec2(POPOUT_SIZE[0] * scale, POPOUT_SIZE[1] * scale),
                imgui.Cond_.appearing,
            )
            flags = imgui.WindowFlags_.no_title_bar | imgui.WindowFlags_.no_collapse
            visible, keep_open = imgui.begin(
                f"{self.titles[name]}###vibro_popout_{name}", True, flags
            )
            if visible:
                body()
            imgui.end()
            if keep_open is False:  # the window's close button
                self.bring_back(name)

    def _bar(self, name: str, icon: str, note: str, on_click: Callable[[], None]) -> None:
        imgui.set_scroll_y(0.0)
        panel_header(f"{self.titles[name]}  {note}".strip(), icon)
        if imgui.is_window_hovered(imgui.HoveredFlags_.child_windows):
            imgui.set_mouse_cursor(imgui.MouseCursor_.hand)
            imgui.set_tooltip("Click to bring back" if note else "Click to expand")
            if imgui.is_mouse_clicked(imgui.MouseButton_.left):
                on_click()

    def _corner_buttons(self, name: str) -> None:
        scale = current_scale()
        size = CORNER_PX * scale
        pad = 2 * scale
        right = imgui.get_window_width() - size - pad
        if imgui.get_scroll_max_y() > 0:
            right -= imgui.get_style().scrollbar_size
        y = imgui.get_scroll_y() + pad
        draw = imgui.get_window_draw_list()

        def button(x: float, tip: str, key: str) -> tuple[bool, imgui.ImVec2, int]:
            imgui.set_cursor_pos(imgui.ImVec2(x, y))
            clicked = imgui.invisible_button(f"##{key}_{name}", imgui.ImVec2(size, size))
            imgui.set_item_tooltip(tip)
            color = imgui.get_color_u32(primary() if imgui.is_item_hovered() else muted())
            return clicked, imgui.get_item_rect_min(), color

        m = size * 0.25
        if len(self.names) > 1:  # collapsing the only pane of a column gains nothing
            clicked, p, color = button(right, "Collapse", "collapse")
            draw.add_triangle_filled(
                imgui.ImVec2(p.x + m, p.y + m),
                imgui.ImVec2(p.x + size - m, p.y + m),
                imgui.ImVec2(p.x + size / 2, p.y + size - m),
                color,
            )
            if clicked:
                self.toggle(name)
            right -= size + 4 * scale
        clicked, p, color = button(right, "Pop out into its own window", "popout")
        # Square with an arrow leaving its top-right corner.
        draw.add_rect(
            imgui.ImVec2(p.x + m * 0.6, p.y + m * 1.4),
            imgui.ImVec2(p.x + size - m * 1.4, p.y + size - m * 0.6),
            color,
        )
        draw.add_line(
            imgui.ImVec2(p.x + size / 2, p.y + size / 2),
            imgui.ImVec2(p.x + size - m * 0.4, p.y + m * 0.4),
            color,
            1.5 * scale,
        )
        if clicked:
            self.pop_out(name)

    def _context_menu(self, name: str) -> None:
        popup = f"##pane_menu_{name}"
        heading = COLLAPSED_PX * current_scale()
        on_heading = imgui.get_mouse_pos().y - imgui.get_window_pos().y < heading
        if (
            on_heading
            and imgui.is_window_hovered(imgui.HoveredFlags_.child_windows)
            and imgui.is_mouse_clicked(imgui.MouseButton_.right)
        ):
            imgui.open_popup(popup)
        if not imgui.begin_popup(popup):
            return
        i = self.names.index(name)
        popped = i in self.popped
        if imgui.menu_item_simple("Bring back" if popped else "Pop out"):
            if popped:
                self.bring_back(name)
            else:
                self.pop_out(name)
        if len(self.names) > 1 and not popped:
            if imgui.menu_item_simple("Expand" if i in self.collapsed else "Collapse"):
                self.toggle(name)
            if imgui.menu_item_simple("Collapse others"):
                self.collapse_others(name)
        if imgui.menu_item_simple("Expand all", enabled=bool(self.collapsed)):
            self.expand_all()
        imgui.separator()
        if imgui.menu_item_simple("Reset layout"):
            self.reset()
        imgui.end_popup()


@contextmanager
def region(grid: Grid, name: str) -> Iterator[None]:
    """Borderless, unpadded child over ``grid``'s area ``name``, to nest another grid in."""
    pos, size = grid._place(grid._areas[name])
    imgui.set_cursor_pos(pos)
    imgui.push_style_var(imgui.StyleVar_.window_padding, imgui.ImVec2(0, 0))
    imgui.begin_child(
        f"##region_{name}",
        size,
        window_flags=imgui.WindowFlags_.no_background | imgui.WindowFlags_.no_scrollbar,
    )
    imgui.pop_style_var()
    try:
        yield
    finally:
        imgui.end_child()
