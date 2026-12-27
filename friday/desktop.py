"""Windows desktop shell: tray icon, app window, and a global hotkey (Ctrl+Alt+Space)."""

from __future__ import annotations

import ctypes
import logging
import subprocess
import sys
import threading
import webbrowser
from collections.abc import Callable

logger = logging.getLogger(__name__)

_HOTKEY_ID = 1
_MOD_CTRL_ALT_NOREPEAT = 0x0002 | 0x0001 | 0x4000
_VK_SPACE = 0x20
_WM_HOTKEY = 0x0312


def open_app_window(url: str, title: str) -> None:
    """Bring the existing window forward, or open one (Edge app mode, else the default browser)."""
    import win32con
    import win32gui

    found: list[int] = []

    def _visit(hwnd: int, _extra) -> bool:
        if win32gui.IsWindowVisible(hwnd) and win32gui.GetClassName(hwnd).startswith("Chrome_WidgetWin"):
            if win32gui.GetWindowText(hwnd) == title:
                found.append(hwnd)
        return True

    win32gui.EnumWindows(_visit, None)
    if found:
        try:
            if win32gui.IsIconic(found[0]):
                win32gui.ShowWindow(found[0], win32con.SW_RESTORE)
            win32gui.SetForegroundWindow(found[0])
            return
        except win32gui.error:
            logger.debug("Could not focus the existing window; opening another.")

    from friday.tools.os_tools import _find_approved_executable

    edge = _find_approved_executable("edge") or _find_approved_executable("chrome")
    if edge:
        subprocess.Popen([edge, f"--app={url}", "--window-size=1280,860"], shell=False)
    else:
        webbrowser.open(url)


class TrayApp:
    """Tray icon with a small menu. run() blocks on the Windows message loop until quit."""

    def __init__(self, title: str, on_open: Callable[[], None]) -> None:
        self.title = title
        self.on_open = on_open
        self.hotkey_registered = False
        self.ready = threading.Event()
        self._hwnd = 0

    def run(self) -> None:
        if sys.platform != "win32":
            raise RuntimeError("Desktop mode is available on Windows only.")
        import win32api
        import win32con
        import win32gui

        tray_message = win32con.WM_USER + 20

        def _open() -> None:
            threading.Thread(target=self.on_open, daemon=True).start()

        def _tray(hwnd, _msg, _wparam, lparam) -> int:
            if lparam == win32con.WM_LBUTTONUP:
                _open()
            elif lparam == win32con.WM_RBUTTONUP:
                menu = win32gui.CreatePopupMenu()
                win32gui.AppendMenu(menu, win32con.MF_STRING, 1, f"Open {self.title}\tCtrl+Alt+Space")
                win32gui.AppendMenu(menu, win32con.MF_SEPARATOR, 0, "")
                win32gui.AppendMenu(menu, win32con.MF_STRING, 2, "Quit")
                win32gui.SetForegroundWindow(hwnd)  # Needed so the menu closes when clicking elsewhere.
                x, y = win32gui.GetCursorPos()
                choice = win32gui.TrackPopupMenu(
                    menu, win32con.TPM_RETURNCMD | win32con.TPM_NONOTIFY, x, y, 0, hwnd, None
                )
                win32gui.DestroyMenu(menu)
                if choice == 1:
                    _open()
                elif choice == 2:
                    win32gui.DestroyWindow(hwnd)
            return 0

        def _hotkey(_hwnd, _msg, _wparam, _lparam) -> int:
            _open()
            return 0

        def _destroy(hwnd, _msg, _wparam, _lparam) -> int:
            win32gui.Shell_NotifyIcon(win32gui.NIM_DELETE, (hwnd, 0))
            if self.hotkey_registered:
                ctypes.windll.user32.UnregisterHotKey(hwnd, _HOTKEY_ID)
            win32gui.PostQuitMessage(0)
            return 0

        def _add_icon(hwnd) -> None:
            icon = win32gui.LoadIcon(0, win32con.IDI_APPLICATION)
            flags = win32gui.NIF_ICON | win32gui.NIF_MESSAGE | win32gui.NIF_TIP
            win32gui.Shell_NotifyIcon(win32gui.NIM_ADD, (hwnd, 0, flags, tray_message, icon, self.title))

        def _taskbar_restarted(hwnd, _msg, _wparam, _lparam) -> int:
            _add_icon(hwnd)
            return 0

        window_class = win32gui.WNDCLASS()
        window_class.lpszClassName = "FridayTray"
        window_class.hInstance = win32api.GetModuleHandle(None)
        window_class.lpfnWndProc = {
            tray_message: _tray,
            _WM_HOTKEY: _hotkey,
            win32con.WM_DESTROY: _destroy,
            win32gui.RegisterWindowMessage("TaskbarCreated"): _taskbar_restarted,
        }
        atom = win32gui.RegisterClass(window_class)
        self._hwnd = win32gui.CreateWindow(atom, self.title, 0, 0, 0, 0, 0, 0, 0, window_class.hInstance, None)
        try:
            _add_icon(self._hwnd)
            self.hotkey_registered = bool(
                ctypes.windll.user32.RegisterHotKey(self._hwnd, _HOTKEY_ID, _MOD_CTRL_ALT_NOREPEAT, _VK_SPACE)
            )
            if not self.hotkey_registered:
                logger.warning("Ctrl+Alt+Space is used by another program; use the tray icon instead.")
            self.ready.set()
            win32gui.PumpMessages()
        finally:
            win32gui.UnregisterClass(atom, window_class.hInstance)

    def quit(self) -> None:
        """Close from any thread."""
        import win32con
        import win32gui

        if self._hwnd:
            win32gui.PostMessage(self._hwnd, win32con.WM_CLOSE, 0, 0)
