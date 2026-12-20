"""Windows dashboard and notification-area controller for Phone Network.

The DNS listener is a separate process. Closing the dashboard never stops DNS.
"""
import argparse
import os
from pathlib import Path
import queue
import sys
import threading
import tkinter as tk
from tkinter import messagebox, simpledialog, ttk
import webbrowser

from adblock import DEFAULT_STATE, atomic_json, read_json
from auto_discovery import discover_candidates
from bot_config import bot_start_enabled, set_bot_start
from dashboard_core import (confirmed_stop, listener_status, log_tail, run_cli, saved_setup,
                            set_mode, spawn_listener)
from local_control import exclusive_lock, startup_command, startup_enabled, set_startup


class Dashboard:
    def __init__(self, root, state, at_startup=False):
        self.root, self.state = root, Path(state)
        self.settings_path = self.state / "dashboard.json"
        self.prefs = read_json(self.settings_path, {})
        self.events = queue.Queue()
        self.busy = False
        self.closed = False
        self.child = None
        self.retry_epoch = 0
        self.retry_count = 0
        self.tray = None
        self.tray_title = None
        self.status = {}
        self.root.title("Phone Network")
        self.root.geometry("720x710")
        self.root.minsize(620, 640)
        self.root.configure(bg="#f0f3f7")
        self.root.protocol("WM_DELETE_WINDOW", self.hide)
        self.build()
        self.install_tray()
        self.root.after(150, self.process_events)
        self.poll()
        if at_startup:
            if self.tray is not None:
                self.root.withdraw()
            if self.prefs.get("start_listener_at_login") is True:
                self.root.after(3000, self.resume_saved)

    def build(self):
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("TFrame", background="#f0f3f7")
        style.configure("TLabel", background="#f0f3f7", foreground="#17263b",
                        font=("Segoe UI", 10))
        style.configure("Heading.TLabel", font=("Segoe UI Semibold", 22))
        style.configure("Metric.TLabel", font=("Segoe UI Semibold", 19))
        style.configure("TLabelframe", background="#f0f3f7", padding=9)
        style.configure("TLabelframe.Label", background="#f0f3f7",
                        foreground="#17263b", font=("Segoe UI Semibold", 10))
        style.configure("TCheckbutton", background="#f0f3f7", font=("Segoe UI", 10))
        style.configure("TButton", padding=(10, 7), font=("Segoe UI", 10))
        body = ttk.Frame(self.root, padding=20)
        body.pack(fill="both", expand=True)
        ttk.Label(body, text="Phone Network", style="Heading.TLabel").pack(anchor="w")
        self.summary = tk.StringVar(value="Checking local listener…")
        ttk.Label(body, textvariable=self.summary, wraplength=650).pack(anchor="w", pady=(0, 12))
        metrics = ttk.LabelFrame(body, text="iPhone DNS requests")
        metrics.pack(fill="x")
        self.metrics = {}
        for i, (key, label) in enumerate((("blocked", "Blocked"), ("forwarded", "Forwarded"),
                                          ("cache_hits", "Cached"))):
            metrics.columnconfigure(i, weight=1)
            box = ttk.Frame(metrics, padding=(12, 4))
            box.grid(row=0, column=i, sticky="ew")
            variable = tk.StringVar(value="—")
            self.metrics[key] = variable
            ttk.Label(box, textvariable=variable, style="Metric.TLabel").pack(anchor="w")
            ttk.Label(box, text=label).pack(anchor="w")
        self.details = tk.StringVar()
        ttk.Label(body, textvariable=self.details, wraplength=650, justify="left").pack(anchor="w", pady=10)

        actions = ttk.Frame(body)
        actions.pack(fill="x", pady=(0, 10))
        self.toggle_btn = ttk.Button(actions, text="Pause filtering", command=self.toggle)
        self.toggle_btn.pack(side="left", padx=(0, 6))
        self.pause_btn = ttk.Button(actions, text="Pause 2 min", command=self.pause)
        self.pause_btn.pack(side="left", padx=(0, 6))
        self.check_btn = ttk.Button(actions, text="Test DNS", command=self.check)
        self.check_btn.pack(side="left", padx=(0, 6))
        self.update_btn = ttk.Button(actions, text="Update list", command=self.update_list)
        self.update_btn.pack(side="left")

        setup = ttk.LabelFrame(body, text="Listener setup")
        setup.pack(fill="x")
        previous = self.prefs.get("last_setup") or {}
        self.transport = tk.StringVar(value="Tailscale" if previous.get("tailnet") else "Local Wi-Fi / LAN")
        self.transport_box = ttk.Combobox(setup, textvariable=self.transport, state="readonly",
                                          values=("Local Wi-Fi / LAN", "Tailscale"), width=23)
        self.transport_box.grid(row=0, column=0, sticky="w", padx=4, pady=4)
        self.managed = tk.BooleanVar(value=previous.get("managed", True))
        self.reconnect = tk.BooleanVar(value=previous.get("reconnect", True))
        self.managed_btn = ttk.Checkbutton(setup, text="Managed blocklist", variable=self.managed)
        self.managed_btn.grid(row=0, column=1, sticky="w", padx=4)
        self.reconnect_btn = ttk.Checkbutton(setup, text="Reconnect automatically", variable=self.reconnect)
        self.reconnect_btn.grid(row=0, column=2, sticky="w", padx=4)
        self.start_btn = ttk.Button(setup, text="Start listener", command=self.start)
        self.start_btn.grid(row=1, column=0, sticky="ew", padx=4, pady=7)
        self.stop_btn = ttk.Button(setup, text="Stop listener…", command=self.stop)
        self.stop_btn.grid(row=1, column=1, sticky="ew", padx=4, pady=7)
        ttk.Button(setup, text="Tailscale setup", command=self.tailnet_help).grid(row=1, column=2, sticky="ew", padx=4)
        self.tray_hint = tk.StringVar(value="Closing this window leaves DNS running.")
        ttk.Label(body, textvariable=self.tray_hint, wraplength=650).pack(anchor="w", pady=(8, 0))

        startup = ttk.LabelFrame(body, text="Windows sign-in")
        startup.pack(fill="x", pady=(10, 0))
        self.launch_at_login = tk.BooleanVar(value=False)
        self.start_at_login = tk.BooleanVar(value=self.prefs.get("start_listener_at_login", False))
        try:
            self.startup_value = startup_command(sys.executable, __file__, self.state)
            if os.name == "nt":
                self.launch_at_login.set(startup_enabled(self.startup_value))
        except (OSError, ValueError):
            self.startup_value = None
        self.launch_box = ttk.Checkbutton(startup, text="Launch dashboard at sign-in",
                                          variable=self.launch_at_login, command=self.change_startup)
        self.launch_box.pack(anchor="w")
        self.auto_box = ttk.Checkbutton(startup, text="Start last verified listener at sign-in",
                                        variable=self.start_at_login, command=self.change_autostart)
        self.auto_box.pack(anchor="w")
        if not self.startup_value or os.name != "nt":
            self.launch_box.state(["disabled"])
            self.auto_box.state(["disabled"])

        bots = ttk.LabelFrame(body, text="Puzzle bot integration")
        bots.pack(fill="x", pady=(10, 0))
        self.start_with_bots = tk.BooleanVar(value=bot_start_enabled(self.state))
        ttk.Checkbutton(bots, text="Start DNS with puzzle bots",
                        variable=self.start_with_bots, command=self.change_bot_start).pack(anchor="w")

        self.notice = tk.StringVar(value="")
        ttk.Label(body, textvariable=self.notice, wraplength=650).pack(anchor="w", pady=10)
        links = ttk.Frame(body)
        links.pack(fill="x", side="bottom")
        ttk.Button(links, text="View listener log", command=self.show_log).pack(side="left")
        ttk.Button(links, text="Close dashboard only", command=self.quit).pack(side="right")

    def install_tray(self):
        if os.name != "nt":
            return
        try:
            import pystray
            from PIL import Image, ImageDraw
            icon = Image.new("RGBA", (64, 64), "#0e253e")
            draw = ImageDraw.Draw(icon)
            draw.rounded_rectangle((4, 4, 60, 60), radius=13, fill="#136f63")
            draw.polygon([(32, 12), (49, 19), (47, 39), (32, 52), (17, 39), (15, 19)],
                         fill="#ffffff")
            draw.line([(22, 31), (29, 38), (42, 25)], fill="#136f63", width=5)
            def action(fn):
                return lambda *_: self.events.put(("action", fn, None))
            self.tray = pystray.Icon("PhoneNetwork", icon, "Phone Network",
                menu=pystray.Menu(
                    pystray.MenuItem("Open dashboard", action(self.show), default=True),
                    pystray.MenuItem("Toggle filtering", action(self.toggle)),
                    pystray.MenuItem("Pause 2 minutes", action(self.pause)),
                    pystray.MenuItem("Update list", action(self.update_list)),
                    pystray.MenuItem("Close dashboard only", action(self.quit))))
            self.tray.run_detached()
            self.tray_hint.set("Closing this window hides it in the system tray; DNS keeps running.")
        except Exception as exc:
            self.tray = None
            self.tray_hint.set(f"Tray unavailable ({type(exc).__name__}); dashboard remains usable.")

    def show(self):
        self.root.deiconify()
        self.root.lift()
        self.root.focus_force()

    def hide(self):
        if self.tray is not None:
            self.root.withdraw()
        else:
            self.quit()

    def quit(self):
        # No listener kill here, even if it is dashboard-owned.
        self.closed = True
        if self.tray is not None:
            self.tray.stop()
        self.root.destroy()

    def process_events(self):
        try:
            while True:
                kind, callback, data = self.events.get_nowait()
                if kind == "action":
                    callback()
                    if self.closed:
                        return
                elif kind == "ok":
                    self.busy = False
                    callback(data)
                else:
                    self.busy = False
                    self.notice.set(str(data))
                    self.show()
        except queue.Empty:
            pass
        self.root.after(150, self.process_events)

    def task(self, label, function, callback):
        if self.busy:
            self.notice.set("Another operation is still running.")
            return
        self.busy = True
        self.notice.set(label)
        def worker():
            try:
                self.events.put(("ok", callback, function()))
            except Exception as exc:
                self.events.put(("error", None, str(exc)))
        threading.Thread(target=worker, daemon=True).start()

    def poll(self):
        self.status = status = listener_status(self.state)
        running = status.get("running", False)
        starting = self.child is not None and self.child.poll() is None and not running
        if self.child is not None and self.child.poll() is not None:
            code = self.child.poll()
            self.child = None
            if code and not running:
                self.notice.set(f"Listener exited (code {code}). View listener log for details.")
                self.show()
                setup = self.prefs.get("last_setup") or {}
                if setup.get("reconnect") and self.retry_count < 2:
                    self.retry_count += 1
                    delay = 30 * self.retry_count
                    epoch = self.retry_epoch
                    self.notice.set(f"Listener exited; reverify same device/address in {delay}s "
                                    f"(retry {self.retry_count}/2). View log for details.")
                    self.root.after(delay * 1000, lambda: self.retry(epoch))
        if running:
            enabled = status.get("filter_enabled")
            self.summary.set("Filtering active" if enabled else "DNS running · filtering paused/off")
            phone = (status.get("counts_by_source") or {}).get("phone", {})
            pc = (status.get("counts_by_source") or {}).get("pc", {})
            for key, variable in self.metrics.items():
                variable.set(f"{phone.get(key, 0):,}")
            connection = status.get("connection") or {}
            note = {"pc_address_changed": "PC address changed. Restore phone DNS; restart on the new address.",
                    "discovery_unavailable": "Phone rediscovery unavailable; previous authorization retained.",
                    "verified": "Same paired phone reverified.",
                    "monitoring": "Waiting for periodic phone verification.",
                    "not_monitored": "IP monitoring disabled for this listener."}.get(
                        connection.get("state"), "Existing command-line listener.")
            if connection.get("new_bind"):
                note += f" New PC DNS: {connection['new_bind']}."
            managed = status.get("managed_list") or {}
            refresh = status.get("last_managed_refresh") or {}
            refresh_note = " · refresh failed; previous active rules retained" if refresh.get("ok") is False or refresh.get("applied") is False else ""
            transport = "Tailscale" if status.get("transport") == "tailnet" else "LAN"
            self.details.set(f"DNS {status.get('bind', '?')}:{status.get('port', '?')} · {transport}\n"
                f"{status.get('block_rules', 0):,} rules"
                + (f" · Light {managed.get('version', '')}" if managed else "")
                + f" · PC requests: {sum(pc.values()):,}{refresh_note}\n{note}")
            self.toggle_btn.configure(text="Turn filtering off" if enabled else "Turn filtering on")
        else:
            self.summary.set("Starting listener…" if starting else "DNS listener not running")
            self.details.set("Start on the trusted network. Restore previous phone DNS whenever the listener is offline.")
            for variable in self.metrics.values():
                variable.set("—")
        title = self.summary.get()
        if self.tray is not None and title != self.tray_title:
            self.tray.title = "Phone Network — " + title
            self.tray_title = title
        for button in (self.toggle_btn, self.pause_btn, self.check_btn):
            button.configure(state="normal" if running and not self.busy else "disabled")
        self.update_btn.configure(state="disabled" if self.busy else "normal")
        self.start_btn.configure(state="disabled" if running or starting or self.busy else "normal")
        self.stop_btn.configure(state="normal" if running and status.get("instance_id") and not self.busy else "disabled")
        self.transport_box.configure(state="disabled" if running or starting else "readonly")
        for button in (self.managed_btn, self.reconnect_btn):
            button.configure(state="disabled" if running or starting else "normal")
        self.root.after(1000, self.poll)

    def control(self, mode):
        try:
            set_mode(self.state, mode)
            self.notice.set("Filter setting saved. DNS remains available.")
        except (OSError, ValueError) as exc:
            self.notice.set(str(exc))
            self.show()

    def toggle(self):
        if self.busy:
            return
        live = listener_status(self.state)
        self.control("off" if live.get("filter_enabled") else "on")

    def pause(self):
        if not self.busy:
            self.control("pause")

    def check(self):
        current = listener_status(self.state)
        args = ["check", "--auto"]
        if not current.get("filter_enabled"):
            args.append("--connectivity-only")
        self.task("Testing UDP and TCP DNS…", lambda: run_cli(self.state, *args),
                  self.notice.set)

    def update_list(self):
        self.task("Downloading and validating the managed list…",
                  lambda: run_cli(self.state, "update-list"), self.notice.set)

    def start(self):
        if listener_status(self.state).get("running") or self.child is not None:
            return
        self.retry_epoch += 1
        self.retry_count = 0
        tailnet = self.transport.get() == "Tailscale"
        managed, reconnect = self.managed.get(), self.reconnect.get()
        self.task("Discovering already trusted devices…",
                  lambda: discover_candidates(tailnet),
                  lambda candidates: self.select(candidates, tailnet, managed, reconnect))

    def select(self, candidates, tailnet, managed, reconnect):
        choices = list({(c.identity, c.pc_ip, c.phone_ip): c for c in candidates}.values())
        if not choices:
            self.notice.set("No previously trusted device discovered.")
            return
        if len(choices) > 1:
            options = "\n".join(f"{i}: {c.name} ({c.phone_ip})" for i, c in enumerate(choices, 1))
            choice = simpledialog.askinteger("Select device", options, minvalue=1,
                                            maxvalue=len(choices), parent=self.root)
            if choice is None:
                self.notice.set("Device selection cancelled.")
                return
            candidate = choices[choice-1]
        else:
            candidate = choices[0]
        try:
            setup = saved_setup(candidate, tailnet, managed, reconnect)
            self.launch(setup)
        except (ValueError, OSError) as exc:
            self.notice.set(str(exc))

    def launch(self, setup):
        try:
            self.child = spawn_listener(self.state, setup)
            self.prefs["last_setup"] = setup
            self.save_prefs()
            self.notice.set("Reverifying selected device before binding DNS…")
        except (ValueError, OSError) as exc:
            self.notice.set(str(exc))
            self.show()

    def resume_saved(self):
        if self.prefs.get("last_setup") and not listener_status(self.state).get("running"):
            self.launch(self.prefs["last_setup"])

    def retry(self, epoch):
        if (epoch == self.retry_epoch and not self.busy and self.child is None
                and not listener_status(self.state).get("running")):
            self.resume_saved()

    def stop(self):
        if self.busy:
            return
        if not messagebox.askyesno("Stop DNS listener",
                "Restore the previous DNS on every dependent device (and any Tailscale DNS settings) first.\n\n"
                "Have you restored them? Stop the listener now?", parent=self.root):
            return
        try:
            confirmed_stop(self.state, confirmed=True)
            self.retry_epoch += 1
            self.notice.set("Shutdown requested.")
        except (OSError, ValueError) as exc:
            self.notice.set(str(exc))

    def save_prefs(self):
        atomic_json(self.settings_path, self.prefs)

    def change_startup(self):
        enabled = self.launch_at_login.get()
        if not self.startup_value:
            return
        if enabled and not messagebox.askyesno("Launch at sign-in", "Add this dashboard to your own Windows sign-in startup?",
                                               parent=self.root):
            self.launch_at_login.set(False)
            return
        try:
            set_startup(self.startup_value, enabled)
            if not enabled:
                self.start_at_login.set(False)
                self.prefs["start_listener_at_login"] = False
                self.save_prefs()
        except (OSError, ValueError) as exc:
            self.launch_at_login.set(not enabled)
            self.notice.set(str(exc))

    def change_autostart(self):
        enabled = self.start_at_login.get()
        if enabled and (not self.prefs.get("last_setup") or not self.launch_at_login.get()):
            self.start_at_login.set(False)
            self.notice.set("Start a verified listener once and enable dashboard sign-in first.")
            return
        if enabled and not messagebox.askyesno("Start DNS at sign-in",
            "Start only the last verified device and same PC address at Windows sign-in? "
            "If discovery fails, nothing will be opened.", parent=self.root):
            self.start_at_login.set(False)
            return
        try:
            self.prefs["start_listener_at_login"] = enabled
            self.save_prefs()
        except OSError as exc:
            self.start_at_login.set(not enabled)
            self.prefs["start_listener_at_login"] = not enabled
            self.notice.set(str(exc))

    def change_bot_start(self):
        enabled = self.start_with_bots.get()
        if enabled and not messagebox.askyesno("Share Phone Network with bots",
                "Let puzzle bots reuse or start the saved DNS listener and test it before play? "
                "This replaces any previous bot integration configuration. "
                "Phone DNS settings are not changed. Restore DNS before stopping the listener.",
                parent=self.root):
            self.start_with_bots.set(bot_start_enabled(self.state))
            return
        try:
            set_bot_start(self.state, enabled, self.prefs.get("last_setup"))
            self.notice.set("Puzzle bot integration enabled." if enabled else
                            "Puzzle bot integration disabled; listener unchanged.")
        except (OSError, ValueError) as exc:
            self.start_with_bots.set(bot_start_enabled(self.state))
            self.notice.set(str(exc))

    def tailnet_help(self):
        if messagebox.askyesno("Tailscale DNS",
            "Requires Tailscale connected on both devices, with the same account. "
            "First select Tailscale and start/test the listener. "
            "Configuring tailnet-wide DNS can affect other devices; use a dedicated test network.\n\n"
            "Open the official DNS configuration guide?", parent=self.root):
            webbrowser.open("https://tailscale.com/docs/reference/dns-in-tailscale")

    def show_log(self):
        dialog = tk.Toplevel(self.root)
        dialog.title("Listener log")
        view = tk.Text(dialog, width=85, height=18, wrap="word")
        view.pack(fill="both", expand=True)
        view.insert("1.0", log_tail(self.state))
        view.configure(state="disabled")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state-dir", type=Path, default=DEFAULT_STATE)
    parser.add_argument("--startup", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if os.name != "nt":
        parser.exit(1, "The system tray dashboard is intended for Windows.\n")
    root = tk.Tk()
    try:
        with exclusive_lock(args.state_dir / "dashboard.lock"):
            Dashboard(root, args.state_dir, at_startup=args.startup)
            root.mainloop()
    except (OSError, ValueError) as exc:
        root.withdraw()
        messagebox.showerror("Phone Network", str(exc))
        root.destroy()


if __name__ == "__main__":
    main()
