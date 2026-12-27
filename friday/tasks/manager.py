"""Persistent SQLite-backed task and reminder manager with natural-language time parsing."""

from __future__ import annotations

import calendar
import logging
import re
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from friday.memory.store import DEFAULT_DB_PATH

logger = logging.getLogger(__name__)

TASK_PRIORITIES = ("low", "medium", "high", "urgent")
RECURRENCE_OPTIONS = ("none", "daily", "weekly", "monthly")
_WEEKDAYS = {
    "monday": 0, "mon": 0,
    "tuesday": 1, "tue": 1, "tues": 1,
    "wednesday": 2, "wed": 2,
    "thursday": 3, "thu": 3, "thurs": 3,
    "friday": 4, "fri": 4,
    "saturday": 5, "sat": 5,
    "sunday": 6, "sun": 6,
}


@dataclass(frozen=True)
class TaskRecord:
    id: int
    title: str
    description: str
    category: str
    priority: str
    due_at: str | None
    status: str
    recurrence: str
    created_at: str
    updated_at: str
    completed_at: str | None


@dataclass(frozen=True)
class ReminderRecord:
    id: int
    message: str
    remind_at: str
    recurrence: str
    task_id: int | None
    status: str
    last_triggered_at: str | None
    created_at: str


# "in 30 minutes", "in 30m", "2h", "1.5 hours", "3 days from now" (the "in" is optional for a bare duration)
_RELATIVE_PATTERN = re.compile(
    r"(?:\bin\s+|^\s*)(\d+(?:\.\d+)?)\s*"
    r"(minutes?|mins?|m|hours?|hrs?|h|days?|d|weeks?|w)\b"
)


def _local_now() -> datetime:
    return datetime.now().astimezone()


def _parse_time_component(text: str) -> tuple[int, int] | None:
    """Extract (hour_24, minute) from strings like '7 PM', '7:30pm', '19:00', '9 am'."""
    m = re.search(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\b", text, re.IGNORECASE)
    if not m:
        return None
    hour = int(m.group(1))
    minute = int(m.group(2) or 0)
    meridiem = (m.group(3) or "").lower()
    if meridiem == "pm" and hour < 12:
        hour += 12
    elif meridiem == "am" and hour == 12:
        hour = 0
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        return None
    return hour, minute


def parse_natural_datetime(raw: str, now: datetime | None = None) -> datetime | None:
    """Parse common natural-language date/time expressions into a timezone-aware UTC datetime."""
    if not raw or not raw.strip():
        return None
    text = raw.strip()
    lower = text.lower()
    ref = now.astimezone() if now is not None else _local_now()

    # 1. Exact ISO date or datetime
    try:
        iso_candidate = text.replace("Z", "+00:00")
        parsed = datetime.fromisoformat(iso_candidate)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=ref.tzinfo)
        return parsed.astimezone(timezone.utc)
    except ValueError:
        pass

    # 2. Relative: "in 30 minutes", "in 2 hours", "in 3 days"
    relative = re.sub(r"\bhalf an? hour\b", "30 minutes", lower)
    relative = re.sub(r"\ban?\s+(?=(?:min|hour|hr|day|week))", "1 ", relative)
    rel = _RELATIVE_PATTERN.search(relative)
    if rel:
        unit_seconds = {"m": 60, "h": 3600, "d": 86400, "w": 604800}[rel.group(2)[0]]
        try:
            return (ref + timedelta(seconds=float(rel.group(1)) * unit_seconds)).astimezone(timezone.utc)
        except OverflowError:
            return None

    # 3. Extract explicit time if present (default 09:00 for bare dates, 20:00 for tonight)
    time_part_match = re.search(r"(?:\bat\s+)?(\d{1,2}(?::\d{2})?\s*(?:am|pm)|\d{1,2}:\d{2})", lower)
    explicit_time = _parse_time_component(time_part_match.group(1)) if time_part_match else None

    if re.search(r"\b(tomorrow|tmrw|tmr)\b", lower):
        base = (ref + timedelta(days=1)).replace(second=0, microsecond=0)
        hr, mn = explicit_time if explicit_time else (9, 0)
        return base.replace(hour=hr, minute=mn).astimezone(timezone.utc)

    if "tonight" in lower:
        hr, mn = explicit_time if explicit_time else (20, 0)
        return ref.replace(hour=hr, minute=mn, second=0, microsecond=0).astimezone(timezone.utc)

    if "today" in lower:
        base = ref.replace(second=0, microsecond=0)
        hr, mn = explicit_time if explicit_time else (18, 0)
        return base.replace(hour=hr, minute=mn).astimezone(timezone.utc)

    # 4. Weekday name ("friday", "next monday at 9am")
    for name, target_wd in _WEEKDAYS.items():
        if re.search(rf"\b{name}\b", lower):
            days_ahead = (target_wd - ref.weekday()) % 7
            if days_ahead == 0 and ("next " in lower or (explicit_time and ref.replace(hour=explicit_time[0], minute=explicit_time[1], second=0, microsecond=0) <= ref)):
                days_ahead = 7
            base = (ref + timedelta(days=days_ahead)).replace(second=0, microsecond=0)
            hr, mn = explicit_time if explicit_time else (9, 0)
            return base.replace(hour=hr, minute=mn).astimezone(timezone.utc)

    # 5. Bare time ("at 7 PM" / "19:30") -> today if future else tomorrow
    if explicit_time is not None:
        hr, mn = explicit_time
        candidate = ref.replace(hour=hr, minute=mn, second=0, microsecond=0)
        if candidate <= ref:
            candidate += timedelta(days=1)
        return candidate.astimezone(timezone.utc)

    return None


def _next_occurrence(dt_utc: datetime, recurrence: str) -> datetime | None:
    rec = recurrence.lower()
    if rec == "daily":
        return dt_utc + timedelta(days=1)
    if rec == "weekly":
        return dt_utc + timedelta(weeks=1)
    if rec == "monthly":
        # Same day next month in local time, clamped to that month's length (31 Jan -> 28/29 Feb).
        local = dt_utc.astimezone()
        year, month = (local.year + 1, 1) if local.month == 12 else (local.year, local.month + 1)
        day = min(local.day, calendar.monthrange(year, month)[1])
        naive = datetime(year, month, day, local.hour, local.minute, local.second)
        return naive.astimezone(timezone.utc)
    return None


def format_local_time(iso_utc: str | None) -> str:
    if not iso_utc:
        return "no deadline"
    try:
        dt = datetime.fromisoformat(iso_utc.replace("Z", "+00:00")).astimezone()
        return dt.strftime("%Y-%m-%d %I:%M %p")
    except ValueError:
        return iso_utc


class TaskManager:
    """SQLite-backed task & reminder manager sharing FRIDAY's database for restart durability."""

    def __init__(self, db_path: Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            # WAL lets the UI read while the scheduler or a chat turn writes.
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tasks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    category TEXT NOT NULL DEFAULT 'general',
                    priority TEXT NOT NULL DEFAULT 'medium',
                    due_at TEXT,
                    status TEXT NOT NULL DEFAULT 'pending',
                    recurrence TEXT NOT NULL DEFAULT 'none',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    completed_at TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS reminders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    message TEXT NOT NULL,
                    remind_at TEXT NOT NULL,
                    recurrence TEXT NOT NULL DEFAULT 'none',
                    task_id INTEGER,
                    status TEXT NOT NULL DEFAULT 'active',
                    last_triggered_at TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_tasks_status_due ON tasks(status, due_at)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_reminders_status_at ON reminders(status, remind_at)")

    # --- Tasks ---

    def create_task(
        self,
        title: str,
        description: str = "",
        category: str = "general",
        priority: str = "medium",
        due: str | None = None,
        recurrence: str = "none",
    ) -> TaskRecord:
        clean_title = title.strip()
        if not clean_title:
            raise ValueError("Task title cannot be empty.")
        clean_prio = priority.strip().lower() if priority.strip().lower() in TASK_PRIORITIES else "medium"
        clean_rec = recurrence.strip().lower() if recurrence.strip().lower() in RECURRENCE_OPTIONS else "none"
        due_dt = parse_natural_datetime(due) if due and due.strip() else None
        if due and due.strip() and due_dt is None:
            raise ValueError(f"Could not understand due date '{due}'. Try 'tomorrow at 7pm', 'friday' or 'in 2 days'.")
        due_iso = due_dt.isoformat() if due_dt else None
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO tasks (title, description, category, priority, due_at, status, recurrence, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, 'pending', ?, ?, ?)
                """,
                (clean_title, description.strip(), category.strip().lower() or "general", clean_prio, due_iso, clean_rec, now, now),
            )
            row = conn.execute("SELECT * FROM tasks WHERE id = ?", (cur.lastrowid,)).fetchone()
        return self._row_to_task(row)

    def get_task(self, task_id: int) -> TaskRecord | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM tasks WHERE id = ?", (int(task_id),)).fetchone()
        return self._row_to_task(row) if row is not None else None

    def find_task(self, identifier: str | int) -> TaskRecord | None:
        if isinstance(identifier, int) or str(identifier).strip().isdigit():
            return self.get_task(int(identifier))
        needle = str(identifier).strip().lower()
        for task in self.list_tasks(status="pending", limit=100):
            if needle in task.title.lower():
                return task
        for task in self.list_tasks(status="all", limit=100):
            if needle in task.title.lower():
                return task
        return None

    def update_task(
        self,
        task_id: int,
        *,
        title: str | None = None,
        description: str | None = None,
        category: str | None = None,
        priority: str | None = None,
        due: str | None = None,
        recurrence: str | None = None,
    ) -> TaskRecord | None:
        existing = self.get_task(task_id)
        if existing is None:
            return None
        new_title = title.strip() if title and title.strip() else existing.title
        new_desc = description.strip() if description is not None else existing.description
        new_cat = category.strip().lower() if category and category.strip() else existing.category
        new_prio = priority.strip().lower() if priority and priority.strip().lower() in TASK_PRIORITIES else existing.priority
        new_rec = recurrence.strip().lower() if recurrence and recurrence.strip().lower() in RECURRENCE_OPTIONS else existing.recurrence
        new_due = existing.due_at
        if due is not None:
            if not due.strip():
                new_due = None
            else:
                parsed = parse_natural_datetime(due)
                if parsed is None:
                    raise ValueError(f"Could not understand date/time '{due}'.")
                new_due = parsed.isoformat()

        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE tasks
                SET title = ?, description = ?, category = ?, priority = ?, due_at = ?, recurrence = ?, updated_at = ?
                WHERE id = ?
                """,
                (new_title, new_desc, new_cat, new_prio, new_due, new_rec, now, int(task_id)),
            )
            row = conn.execute("SELECT * FROM tasks WHERE id = ?", (int(task_id),)).fetchone()
        return self._row_to_task(row) if row else None

    def complete_task(self, task_id: int) -> TaskRecord | None:
        existing = self.get_task(task_id)
        if existing is None:
            return None
        now_dt = datetime.now(timezone.utc)
        now = now_dt.isoformat()
        with self._connect() as conn:
            conn.execute(
                "UPDATE tasks SET status = 'completed', completed_at = ?, updated_at = ? WHERE id = ?",
                (now, now, int(task_id)),
            )
            row = conn.execute("SELECT * FROM tasks WHERE id = ?", (int(task_id),)).fetchone()
        # Spawn next task automatically for recurring tasks
        if existing.recurrence != "none":
            base_dt = datetime.fromisoformat(existing.due_at.replace("Z", "+00:00")) if existing.due_at else now_dt
            nxt = _next_occurrence(base_dt, existing.recurrence)
            if nxt is not None:
                self.create_task(
                    title=existing.title,
                    description=existing.description,
                    category=existing.category,
                    priority=existing.priority,
                    due=nxt.isoformat(),
                    recurrence=existing.recurrence,
                )
        return self._row_to_task(row) if row else None

    def delete_task(self, task_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM tasks WHERE id = ?", (int(task_id),))
            return cur.rowcount > 0

    def list_tasks(
        self,
        status: str = "pending",
        category: str | None = None,
        limit: int = 50,
    ) -> list[TaskRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if status and status != "all":
            clauses.append("status = ?")
            params.append(status.lower())
        if category:
            clauses.append("category = ?")
            params.append(category.strip().lower())
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = (
            f"SELECT * FROM tasks {where} "
            "ORDER BY CASE WHEN due_at IS NULL THEN 1 ELSE 0 END, due_at ASC, "
            "CASE priority WHEN 'urgent' THEN 0 WHEN 'high' THEN 1 WHEN 'medium' THEN 2 ELSE 3 END "
            "LIMIT ?"
        )
        params.append(max(1, min(int(limit), 200)))
        with self._connect() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
        return [self._row_to_task(r) for r in rows]

    def upcoming_deadlines(self, hours: int = 72) -> list[TaskRecord]:
        cutoff = (datetime.now(timezone.utc) + timedelta(hours=hours)).isoformat()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM tasks WHERE status = 'pending' AND due_at IS NOT NULL AND due_at <= ? ORDER BY due_at ASC",
                (cutoff,),
            ).fetchall()
        return [self._row_to_task(r) for r in rows]

    # --- Reminders ---

    def create_reminder(
        self,
        message: str,
        when: str,
        recurrence: str = "none",
        task_id: int | None = None,
    ) -> ReminderRecord:
        clean_msg = message.strip()
        if not clean_msg:
            raise ValueError("Reminder message cannot be empty.")
        due_dt = parse_natural_datetime(when)
        if due_dt is None:
            raise ValueError(f"Could not understand reminder time '{when}'. Try 'tomorrow at 7 PM' or 'in 30 minutes'.")
        clean_rec = recurrence.strip().lower() if recurrence.strip().lower() in RECURRENCE_OPTIONS else "none"
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO reminders (message, remind_at, recurrence, task_id, status, created_at)
                VALUES (?, ?, ?, ?, 'active', ?)
                """,
                (clean_msg, due_dt.isoformat(), clean_rec, task_id, now),
            )
            row = conn.execute("SELECT * FROM reminders WHERE id = ?", (cur.lastrowid,)).fetchone()
        return self._row_to_reminder(row)

    def list_reminders(self, status: str = "active", limit: int = 50) -> list[ReminderRecord]:
        with self._connect() as conn:
            if status == "all":
                rows = conn.execute(
                    "SELECT * FROM reminders ORDER BY remind_at ASC LIMIT ?",
                    (limit,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM reminders WHERE status = ? ORDER BY remind_at ASC LIMIT ?",
                    (status.lower(), limit),
                ).fetchall()
        return [self._row_to_reminder(r) for r in rows]

    def snooze_reminder(self, reminder_id: int, minutes: int = 30) -> ReminderRecord | None:
        new_time = (datetime.now(timezone.utc) + timedelta(minutes=max(1, int(minutes)))).isoformat()
        with self._connect() as conn:
            conn.execute(
                "UPDATE reminders SET remind_at = ?, status = 'active' WHERE id = ?",
                (new_time, int(reminder_id)),
            )
            row = conn.execute("SELECT * FROM reminders WHERE id = ?", (int(reminder_id),)).fetchone()
        return self._row_to_reminder(row) if row else None

    def dismiss_reminder(self, reminder_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute("UPDATE reminders SET status = 'dismissed' WHERE id = ?", (int(reminder_id),))
            return cur.rowcount > 0

    def delete_reminder(self, reminder_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM reminders WHERE id = ?", (int(reminder_id),))
            return cur.rowcount > 0

    def pop_due_reminders(self, now: datetime | None = None) -> list[ReminderRecord]:
        """Atomically mark due active reminders as triggered (or reschedule recurring ones)."""
        ref = now.astimezone(timezone.utc) if now is not None else datetime.now(timezone.utc)
        now_iso = ref.isoformat()
        triggered: list[ReminderRecord] = []
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM reminders WHERE status = 'active' AND remind_at <= ? ORDER BY remind_at ASC",
                (now_iso,),
            ).fetchall()
            for row in rows:
                rec = self._row_to_reminder(row)
                if rec.recurrence != "none":
                    base = datetime.fromisoformat(rec.remind_at.replace("Z", "+00:00"))
                    nxt = _next_occurrence(base, rec.recurrence)
                    if nxt is not None:
                        while nxt <= ref:
                            nxt = _next_occurrence(nxt, rec.recurrence) or (ref + timedelta(days=1))
                        conn.execute(
                            "UPDATE reminders SET remind_at = ?, last_triggered_at = ? WHERE id = ?",
                            (nxt.isoformat(), now_iso, rec.id),
                        )
                    else:
                        conn.execute(
                            "UPDATE reminders SET status = 'triggered', last_triggered_at = ? WHERE id = ?",
                            (now_iso, rec.id),
                        )
                else:
                    conn.execute(
                        "UPDATE reminders SET status = 'triggered', last_triggered_at = ? WHERE id = ?",
                        (now_iso, rec.id),
                    )
                triggered.append(rec)
        return triggered

    # --- Summaries ---

    def daily_summary(self) -> dict[str, Any]:
        pending = self.list_tasks(status="pending", limit=30)
        due_soon = self.upcoming_deadlines(hours=48)
        now_utc = datetime.now(timezone.utc)
        overdue = [
            t for t in pending
            if t.due_at and datetime.fromisoformat(t.due_at.replace("Z", "+00:00")) < now_utc
        ]
        reminders = self.list_reminders(status="active", limit=20)
        return {
            "pending_count": len(pending),
            "overdue_count": len(overdue),
            "due_soon_count": len(due_soon),
            "active_reminders_count": len(reminders),
            "pending": pending,
            "overdue": overdue,
            "due_soon": due_soon,
            "reminders": reminders,
        }

    def format_daily_summary_text(self) -> str:
        s = self.daily_summary()
        lines = [
            f"Tasks: {s['pending_count']} pending ({s['overdue_count']} overdue, {s['due_soon_count']} due within 48h) | Active reminders: {s['active_reminders_count']}"
        ]
        if s["overdue"]:
            lines.append("Overdue:")
            for t in s["overdue"][:5]:
                lines.append(f"  - [#{t.id} {t.priority}] {t.title} (was due {format_local_time(t.due_at)})")
        if s["due_soon"]:
            lines.append("Due soon:")
            for t in s["due_soon"][:5]:
                if t not in s["overdue"]:
                    lines.append(f"  - [#{t.id} {t.priority}] {t.title} (due {format_local_time(t.due_at)})")
        elif not s["pending"]:
            lines.append("No pending tasks.")
        else:
            lines.append("Top pending tasks:")
            for t in s["pending"][:5]:
                lines.append(f"  - [#{t.id} {t.priority}] {t.title} ({format_local_time(t.due_at)})")
        if s["reminders"]:
            lines.append("Upcoming reminders:")
            for r in s["reminders"][:5]:
                lines.append(f"  - [#{r.id}] {r.message} at {format_local_time(r.remind_at)}")
        return "\n".join(lines)

    def context_lines(self, limit: int = 8) -> list[str]:
        """Compact task/reminder lines suitable for LLM system prompt injection."""
        lines: list[str] = []
        for t in self.list_tasks(status="pending", limit=5):
            lines.append(f"- Task #{t.id} [{t.priority}] ({t.category}): {t.title} | due: {format_local_time(t.due_at)}")
        for r in self.list_reminders(status="active", limit=3):
            lines.append(f"- Reminder #{r.id}: {r.message} at {format_local_time(r.remind_at)}")
        return lines[:limit]

    @staticmethod
    def _row_to_task(row: sqlite3.Row) -> TaskRecord:
        return TaskRecord(
            id=int(row["id"]),
            title=str(row["title"]),
            description=str(row["description"]),
            category=str(row["category"]),
            priority=str(row["priority"]),
            due_at=str(row["due_at"]) if row["due_at"] else None,
            status=str(row["status"]),
            recurrence=str(row["recurrence"]),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
            completed_at=str(row["completed_at"]) if row["completed_at"] else None,
        )

    @staticmethod
    def _row_to_reminder(row: sqlite3.Row) -> ReminderRecord:
        return ReminderRecord(
            id=int(row["id"]),
            message=str(row["message"]),
            remind_at=str(row["remind_at"]),
            recurrence=str(row["recurrence"]),
            task_id=int(row["task_id"]) if row["task_id"] is not None else None,
            status=str(row["status"]),
            last_triggered_at=str(row["last_triggered_at"]) if row["last_triggered_at"] else None,
            created_at=str(row["created_at"]),
        )
