# Theme refresh contract

**Audience:** Contributors implementing `ThemeManager` / `ThemeApplicator` (see [theme customization design](theme_customization_design.md)).  
**Status:** Phase 3 — `ThemeManager.apply()` is the single front door; `MainWindow._toggle_theme()` delegates to it.

---

## Trigger

Theme refresh runs when:

1. User clicks the nav sidebar moon/sun button (`MainWindow._toggle_theme()` → `ThemeManager.apply()`).
2. (Future) Settings → Themes **Apply** or startup persistence load.
3. Startup after `MainWindow` construction (`theme_manager.apply(persist=False)` loads persisted mode/scheme without rewriting settings).

Default at launch: **dark** mode, rendered QSS from `ThemeApplicator` (built-in Catppuccin Mocha scheme).

---

## Sequence (authoritative)

```
ThemeManager.apply(resolved mode/scheme)
  ├─ subscribe_before_apply → MainWindow._on_theme_about_to_apply: light ↔ dark? keep the old picture
  ├─ ThemeApplicator.apply(resolved) → render_stylesheet OR static QSS → apply_window_stylesheet
  └─ subscribers → MainWindow._on_theme_applied(resolved)
       ├─ [toggle only] palette reset + optional stylesheet clear (before apply)
       ├─ Nav theme icon + tooltip (qube_tooltip_set_theme)
       ├─ apply_app_link_palette(app, theme=resolved)
       ├─ _refresh_global_theme_chrome(is_dark)
       ├─ _refresh_stage_theme(active_main_stage_index, is_dark)
       ├─ _leave_theme_for_hidden_stages(hidden built stages) → refreshed in _route_view, when they are opened
       └─ ThemeCrossfade.start() → waits for the wallpaper (250 ms at most), then fades for 150 ms
```

Updates are batched with `setUpdatesEnabled(False)` around the active-stage refresh.

---

## Per-surface responsibilities

| Surface | Owner | Notes |
|---------|-------|-------|
| Global QSS | `core.window_stylesheet.apply_window_stylesheet` | Whole-sheet swap (`base.qss` / `light.qss`) on every window without a parent, **never on `QApplication`** (see [Speed](#speed)) |
| Sidebar row title **colors** | `sidebar_list_qss.apply_sidebar_row_title_colors` | QSS owns typography only |
| Sidebar row action **icons** (chevron, ellipsis) | `sidebar_list_qss.apply_sidebar_row_action_icons` / `apply_sidebar_row_theme` | qtawesome icons; use `shell_theme.sidebar_row_action_icon_color` at build time |
| Sidebar row title **typography** | QSS `#HistoryRowTitle` rules | No color literals in QSS |
| Brand primary buttons | `brand_buttons.apply_brand_*` | Widget-level QSS |
| Wide dropdowns | `SelectorButton.apply_theme` | Custom paint + stored palette |
| Tooltips | `qube_tooltip_set_theme` | Separate from app QSS |
| Markdown links | `apply_app_link_palette` | `QPalette` link colors |
| Prestige toggles | `PrestigeToggle.apply_theme` | Track color per mode |
| Hidden stages | `_theme_stage_dirty`, `_route_view` | Not built and not refreshed on toggle; refreshed when opened |
| Wallpaper | `TranscriptWallpaperHost.refresh_surface_fill` | Built on a worker thread; keeps the finished light and dark one |
| Light ↔ dark cross-fade | `ui/components/theme_crossfade.py` | Main window only; none with reduced motion |

---

## Speed

What a switch costs is the number of widgets times how often Qt restyles each one. Five rules keep it low:

1. **The sheet goes on the windows, never on `QApplication`.** `QApplication.setStyleSheet` restyles each widget once
   for each of its ancestors (`QStyleSheetStyle::repolish(QApplication *)` in Qt 6.11), 17 times on average in Qube. On
   a window, it is 2 or 3 times. Qt ranks the rules in the same order either way.
2. **Nothing builds a page that the user hasn't opened.** Settings alone has ten times the widgets of a new window.
   Read `host._settings_view` (or `peek_settings_view()`), not `host.settings_view`: the property builds the page.
   `core/lazy_main_stage_footguns.py` finds the mistake; don't add a file to its allowlist to silence it.

3. **Nothing refreshes a page that isn't on screen.** A hidden page is marked in `_theme_stage_dirty`, and `_route_view`
   refreshes it before it shows it. Code that restyles a hidden page after a switch brings the second freeze back.
4. **A Settings section stays out of the window until it is shown.** Settings builds all sections ahead, so that they open
   at once and the search knows their words, and keeps them in `_sections_waiting`. Go through
   `find_settings_children(host, type)` instead of `host.findChildren(type)`, which doesn't see them.
5. **No Python loop over pixels.** It holds the GIL, so a worker thread doesn't help: the window stutters all the same.
   Use numpy, as in `SurfaceFillCompositor._desaturate_argb32_image` (0.09 s instead of 1.9 s for a large window).

Time until a switch was finished, with real data: 48 chats, a chat of 18 messages open, 2560×1560 (off-screen, one
laptop, 30 December 2026). The new times include the fade of 150 ms; the window is blocked for the time in brackets.

| Pages opened before | Before | Now |
|---------------------|--------|-----|
| Conversations only, no tour | 0.5–0.6 s | 0.4 s (0.2 s) |
| Library and Settings, too; or a first start with the tour | 4.2 s | 0.5 s (0.35 s) |
| And each section of Settings | not measured | 0.85 s (0.7 s) |
| Settings on screen | not measured | 0.7 s (0.5 s) |

In return, Settings takes 0.3–0.5 s longer to open the first time after a switch, Conversations 0.15 s.

What follows from the first rule when you write UI code:

- A dialog or menu with a parent takes the sheet from the parent's window. One without a parent gets it by itself if it is
  a `QMainWindow` or has the type `Dialog`, `Popup`, `Tool`, `ToolTip` or `SplashScreen`. A plain `QWidget` that you
  show as a window needs a parent or one of those types.
- A window without a parent that has a stylesheet of its own is left alone. That sheet must then style all of it.
- A widget without a parent has no theme yet. Give it its parent **before** you measure it (`sizeHint()`,
  `fontMetrics()`) or put it in a `QScrollArea`, which remembers the first size it reads. A Settings section that waited
  is measured again when it is shown (`refit_settings_selectors_in`).

### Not done yet

1. **Fewer event filters on the application.** Every event of every widget goes through `QubeApplication.notify` and
   one Python filter for each page with type-to-search (`ui/components/type_to_search.py`), and one more while a tour
   runs. Without them, setting the sheet took 0.27–0.3 s instead of 0.4 s. One filter that is installed only while it is
   needed, or on the window for key presses, would make all of Qube a little lighter.
2. **Style the menus of the chat list when they open.** Each switch styles all of them, 156 with 48 chats:
   a quarter of its time, and it grows with the list (`ConversationsView.refresh_menu_themes`).
3. **A cheaper refresh of Settings.** Each of its 74 cards sets a stylesheet of its own, and each time Qt restyles
   all that is in the card (`apply_settings_section_card_theme`).

Not measured: what a long chat adds (`stage_0.refresh`).

---

## Tests (regression guard)

- `tests/test_window_stylesheet.py` — how often a switch restyles a widget (a count, as times depend on the computer), which windows get the sheet, that a tour builds no page, and that a hidden page takes the theme when it is opened
- `tests/test_settings_lazy_sections.py` — sections that wait outside the window
- `tests/test_theme_crossfade.py` — the fade: clicks go through, no fade with reduced motion, quick second switch
- `tests/test_surface_fill_performance.py` — same colors as the pixel loop, wallpapers reused
- `tests/test_ui_nav_sidebar.py` — toggle flips `_is_dark_theme`
- `tests/test_lazy_main_stages.py` — toggle does not build new stages
- `tests/test_theme_toggle_profile.py` — profiling / regression thresholds
- `tests/test_prestige_toggle_theme.py` — toggle track colors per mode

---

## Future (`ThemeApplicator`)

Pass `ResolvedTheme` into migrated P0 helpers (`theme=` kwarg) as stages adopt token-aware styling. Phase 4 adds persistence; Phase 5 adds Settings → Themes UI with isolated preview.
