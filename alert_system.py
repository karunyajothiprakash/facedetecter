"""
alert_system.py — Alert & Notification Engine
===============================================


Handles all alert types:
  - Console colored alerts
  - Sound beep alerts
  - Desktop popup notifications
  - Log file (CSV) for audit trail
  - Summary report at session end
"""

import os
import csv
import time
import platform
import threading
import datetime

# ── Optional desktop notification libs (graceful fallback) ────────────────────
try:
    from plyer import notification as _plyer_notif
    PLYER_OK = True
except ImportError:
    PLYER_OK = False

# ── ANSI colors for console ───────────────────────────────────────────────────
GREEN  = "\033[92m"
RED    = "\033[91m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
BOLD   = "\033[1m"
RESET  = "\033[0m"

LOG_FILE = "mask_detection_log.csv"


class AlertSystem:
    """
    Central alert manager.  Call .check() after each frame / image is processed.
    """

    def __init__(self,
                 enable_sound:   bool = True,
                 enable_popup:   bool = True,
                 enable_log:     bool = True,
                 alert_cooldown: float = 3.0):
        """
        Args:
            enable_sound   : Beep on violation
            enable_popup   : Desktop notification on violation
            enable_log     : Write every event to CSV
            alert_cooldown : Seconds between repeated violation alerts
        """
        self.enable_sound    = enable_sound
        self.enable_popup    = enable_popup and PLYER_OK
        self.enable_log      = enable_log
        self.alert_cooldown  = alert_cooldown

        self._last_alert_ts  = 0.0          # cooldown tracker
        self._lock           = threading.Lock()

        # Session stats
        self.session_start   = time.time()
        self.total_faces     = 0
        self.violations      = 0            # no-mask detections
        self.compliant       = 0            # with-mask detections
        self.frames_checked  = 0

        # Prepare log file
        if self.enable_log:
            self._init_log()

        print(f"{CYAN}{BOLD}[AlertSystem] Initialised{RESET}")
        if not PLYER_OK and enable_popup:
            print(f"{YELLOW}[AlertSystem] 'plyer' not installed — desktop popups disabled.{RESET}")
            print(f"             Install with:  pip install plyer")

    # ── Public API ─────────────────────────────────────────────────────────────

    def check(self, results: list, source_label: str = ""):
        """
        Evaluate detection results and fire alerts as needed.

        Args:
            results      : list of (label, confidence) tuples for detected faces
            source_label : human-readable source tag, e.g. "Webcam", "image.jpg"
        """
        if not results:
            return

        with self._lock:
            self.frames_checked += 1
            no_mask_faces = []
            mask_faces    = []

            for label, conf in results:
                self.total_faces += 1
                if label == "without_mask":
                    no_mask_faces.append(conf)
                    self.violations += 1
                else:
                    mask_faces.append(conf)
                    self.compliant += 1

            timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            # Console output — always
            self._console_alert(no_mask_faces, mask_faces, source_label, timestamp)

            # Log to CSV
            if self.enable_log:
                self._log_event(timestamp, source_label, len(mask_faces),
                                len(no_mask_faces))

            # Sound + popup only on violation (with cooldown)
            if no_mask_faces:
                now = time.time()
                if now - self._last_alert_ts >= self.alert_cooldown:
                    self._last_alert_ts = now
                    if self.enable_sound:
                        threading.Thread(target=self._beep, daemon=True).start()
                    if self.enable_popup:
                        threading.Thread(
                            target=self._popup,
                            args=(len(no_mask_faces), source_label),
                            daemon=True,
                        ).start()

    def summary(self):
        """Print and return session summary."""
        elapsed = time.time() - self.session_start
        rate    = (self.compliant / max(self.total_faces, 1)) * 100

        print(f"\n{BOLD}{CYAN}{'═'*50}{RESET}")
        print(f"{BOLD}  SESSION SUMMARY{RESET}")
        print(f"{'═'*50}")
        print(f"  Duration        : {elapsed:.1f}s")
        print(f"  Frames checked  : {self.frames_checked}")
        print(f"  Total faces     : {self.total_faces}")
        print(f"  ✅ With mask    : {self.compliant}  ({rate:.1f}%)")
        print(f"  ❌ No mask      : {self.violations}  ({100-rate:.1f}%)")
        print(f"  Compliance rate : {rate:.1f}%")
        if self.enable_log:
            print(f"  Log saved       : {LOG_FILE}")
        print(f"{BOLD}{CYAN}{'═'*50}{RESET}\n")

        return {
            "duration_s":       round(elapsed, 1),
            "frames_checked":   self.frames_checked,
            "total_faces":      self.total_faces,
            "with_mask":        self.compliant,
            "without_mask":     self.violations,
            "compliance_pct":   round(rate, 1),
        }

    # ── Internal helpers ───────────────────────────────────────────────────────

    def _console_alert(self, no_mask, with_mask, source, ts):
        tag = f"[{source}]" if source else ""
        if no_mask:
            avg_conf = sum(no_mask) / len(no_mask)
            print(
                f"{RED}{BOLD}🚨 ALERT {tag} {ts} — "
                f"{len(no_mask)} face(s) WITHOUT mask "
                f"(avg conf: {avg_conf:.0%}){RESET}"
            )
        if with_mask:
            avg_conf = sum(with_mask) / len(with_mask)
            print(
                f"{GREEN}✅ OK    {tag} {ts} — "
                f"{len(with_mask)} face(s) WITH mask "
                f"(avg conf: {avg_conf:.0%}){RESET}"
            )

    def _beep(self):
        """Cross-platform terminal beep."""
        sys_name = platform.system()
        try:
            if sys_name == "Windows":
                import winsound
                for _ in range(3):
                    winsound.Beep(1000, 200)
                    time.sleep(0.1)
            else:
                # Linux / macOS — print ASCII bell or use 'beep' command
                print("\a\a\a", end="", flush=True)
        except Exception:
            pass

    def _popup(self, count: int, source: str):
        """Desktop notification via plyer."""
        try:
            _plyer_notif.notify(
                title   = "⚠️ Mask Violation Detected!",
                message = f"{count} person(s) not wearing a mask.\nSource: {source}",
                app_name= "Face Mask Detector",
                timeout = 5,
            )
        except Exception:
            pass

    def _init_log(self):
        """Create / append header to CSV log."""
        write_header = not os.path.exists(LOG_FILE)
        self._log_fh = open(LOG_FILE, "a", newline="")
        self._log_writer = csv.writer(self._log_fh)
        if write_header:
            self._log_writer.writerow(
                ["timestamp", "source", "with_mask", "without_mask", "total"]
            )
        print(f"{CYAN}[AlertSystem] Logging events → {LOG_FILE}{RESET}")

    def _log_event(self, ts, source, with_mask, without_mask):
        self._log_writer.writerow(
            [ts, source, with_mask, without_mask, with_mask + without_mask]
        )
        self._log_fh.flush()

    def __del__(self):
        try:
            self._log_fh.close()
        except Exception:
            pass
