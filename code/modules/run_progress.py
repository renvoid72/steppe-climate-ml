"""Прогресс полного запуска и общий текстовый лог."""

import logging
import os
import sys
import warnings
from contextlib import ExitStack, contextmanager, nullcontext, redirect_stderr, redirect_stdout
from contextvars import ContextVar
from dataclasses import dataclass
from threading import Event, RLock, Thread
from time import perf_counter
from traceback import format_exception


_active_run = ContextVar('active_run', default=None)


def duration(seconds):
    hours, seconds = divmod(int(seconds), 3600)
    minutes, seconds = divmod(seconds, 60)
    return f'{hours:02d}:{minutes:02d}:{seconds:02d}'


class MirrorStream:
    def __init__(self, stream, run):
        self.stream = stream
        self.run = run

    def write(self, text):
        if text:
            with self.run.lock:
                self.run.clear_bar()
                self.stream.write(text)
                self.run.log.write(text)
                self.run.line_open = not text.endswith('\n')
        return len(text)

    def flush(self):
        with self.run.lock:
            self.stream.flush()
            self.run.log.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


class RunLogHandler(logging.Handler):
    def __init__(self, run, *, echo):
        super().__init__(logging.WARNING)
        self.run = run
        self.echo = echo

    def emit(self, record):
        self.run.note_warning()
        if self.echo:
            self.run.output(self.format(record))
        else:
            with self.run.lock:
                self.run.log.write(self.format(record) + '\n')


@dataclass
class GroupProgress:
    name: str
    started: float
    total: int | None
    units: str
    completed: int = 0
    detail: str = ''
    extra: str = ''

    def counter(self):
        total = 1 if self.total is None else self.total
        return f'{self.completed}/{total} {self.units}'


class RunProgress:
    def __init__(self, path, stages, *, interval=1):
        self.path = path
        self.stages = stages
        self.interval = interval
        self.lock = RLock()
        self.stop = Event()
        self.records = {}
        self.tuning = []
        self.warning_count = 0
        self.group = None
        self.bar_text = ''
        self.line_open = False
        self.last_draw = 0

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stack = ExitStack()
        self.log = self.stack.enter_context(self.path.open('w', encoding='utf-8', buffering=1))
        self.terminal = sys.stdout
        self.interactive = self.terminal.isatty() and os.environ.get('TERM') != 'dumb'
        self.console = self.stack.enter_context(redirect_stdout(MirrorStream(sys.stdout, self)))
        self.stack.enter_context(redirect_stderr(MirrorStream(sys.stderr, self)))
        token = _active_run.set(self)
        self.stack.callback(_active_run.reset, token)
        self.stack.enter_context(warnings.catch_warnings())
        warnings.showwarning = self.show_warning
        root = logging.getLogger()
        handler = RunLogHandler(self, echo=not root.handlers)
        handler.setFormatter(logging.Formatter('%(levelname)s · %(message)s'))
        root.addHandler(handler)
        self.stack.callback(root.removeHandler, handler)
        self.started = perf_counter()
        if self.interactive:
            self.thread = Thread(target=self.heartbeat, name='run-progress', daemon=True)
            self.thread.start()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.stop.set()
        if self.interactive:
            self.thread.join()
        try:
            if exc is not None:
                # Неудачный запуск тоже оставляет диагностику в логе.
                self.output(f'Запуск прерван · {type(exc).__name__} · {exc}')
            self.summary()
            if traceback is not None:
                self.log.write(''.join(format_exception(exc_type, exc, traceback)))
        finally:
            self.stack.close()

    def output(self, message):
        with self.lock:
            if self.line_open:
                self.console.write('\n')
            self.console.write(message + '\n')
            self.console.flush()

    def note_warning(self):
        with self.lock:
            self.warning_count += 1

    def show_warning(self, message, category, filename, lineno, file=None, line=None):
        self.note_warning()
        self.output(f'Предупреждение · {category.__name__} · {message}')

    def clear_bar(self):
        if self.bar_text:
            self.terminal.write('\r' + ' ' * len(self.bar_text) + '\r')
            self.terminal.flush()
            self.bar_text = ''

    def draw_bar(self, now, *, final=False):
        group = self.group
        if not self.interactive or group is None or self.line_open:
            return
        try:
            columns = os.get_terminal_size(self.terminal.fileno()).columns
        except (AttributeError, OSError, ValueError):
            columns = 80
        percent = group.completed * 100 // group.total if group.total else 0
        parts = [f'{percent:3d}%', group.counter(), duration(now - group.started)]
        if not final:
            parts.extend((group.detail, group.extra))
        base = ' · '.join(part for part in parts[:3] if part)
        width = min(24, max(0, columns - len(base) - 4))
        filled = width * percent // 100
        bar = '[' + '#' * filled + '-' * (width - filled) + '] '
        text = (bar + ' · '.join(part for part in parts if part))[:max(1, columns - 1)]
        if text != self.bar_text:
            self.terminal.write('\r' + text.ljust(min(len(self.bar_text), max(1, columns - 1))))
            self.bar_text = text
            self.terminal.flush()
        self.last_draw = now

    def heartbeat(self):
        while not self.stop.wait(self.interval):
            with self.lock:
                self.draw_bar(perf_counter())

    @contextmanager
    def stage(self, name):
        with self.lock:
            self.cached = 0
            self.note = ''
            self.stage_started = perf_counter()
            warning_start = self.warning_count
            self.output(f'\n{"═" * 10}  {self.stages.index(name) + 1}/{len(self.stages)}  {name}  {"═" * 10}')
        finished = False
        try:
            yield
            finished = True
        finally:
            with self.lock:
                elapsed = perf_counter() - self.stage_started
                self.records[name] = elapsed, finished, self.cached, self.warning_count - warning_start, self.note
                if finished:
                    parts = [name, duration(elapsed)]
                    if self.cached:
                        parts.append(f'из кэша {self.cached}')
                    if self.note:
                        parts.append(self.note)
                    self.output(' · '.join(parts))

    @contextmanager
    def job(self, name, total, units):
        with self.lock:
            group = self.group = GroupProgress(name, perf_counter(), total, units)
            self.output(f'Расчёт · {name}')
            self.draw_bar(group.started)
        finished = False
        try:
            yield
            finished = True
        finally:
            with self.lock:
                now = perf_counter()
                if finished and group.total is None:
                    group.completed = group.total = 1
                parts = [name, group.counter(), duration(now - group.started)]
                if not finished:
                    parts.append('прервано')
                elif not group.total or not group.completed:
                    parts.append('пропущено')
                elif group.completed < group.total:
                    parts.append('выполнено частично')
                else:
                    parts.insert(0, 'Готово')
                summary = ' · '.join(part for part in parts if part)
                if self.interactive and finished and group.completed and group.completed == group.total:
                    self.draw_bar(now, final=True)
                    if self.bar_text:
                        self.terminal.write('\n')
                        self.terminal.flush()
                        self.bar_text = ''
                        self.log.write(summary + '\n')
                    else:
                        self.output(summary)
                else:
                    self.output(summary)
                self.group = None

    def update(self, completed, detail, total, units, skipped):
        with self.lock:
            group = self.group
            if group is not None:
                if total is not None:
                    group.total, group.units = total, units
                if skipped:
                    group.total -= skipped
                if completed is not None:
                    group.completed = completed
                group.detail = detail
                group.extra = ''
                if self.interactive:
                    now = perf_counter()
                    if not self.bar_text or now - self.last_draw >= 0.1:
                        self.draw_bar(now)

    def update_extra(self, detail):
        with self.lock:
            if self.group is not None:
                self.group.extra = detail

    def summary(self):
        self.output('\n══════════  Итоги запуска  ══════════')
        for name, (elapsed, finished, cached, warning_count, note) in self.records.items():
            parts = [name, duration(elapsed)]
            if not finished:
                parts.append('прерван')
            if cached:
                parts.append(f'из кэша {cached}')
            if warning_count:
                parts.append(f'предупреждений {warning_count}')
            if note:
                parts.append(note)
            self.output(' · '.join(parts))
        if self.tuning:
            self.output('\nПодбор по источникам, показателям и моделям')
            for name, elapsed in self.tuning:
                self.output(f'{name} · {duration(elapsed)} ({elapsed:.1f} с)')
        self.output(f'Всего · {duration(perf_counter() - self.started)} · предупреждений {self.warning_count}')
        self.output(f'Результаты · {self.path.parent}')
        self.output(f'Лог · {self.path}')


def run_step(name):
    run = _active_run.get()
    return run.stage(name) if run is not None else nullcontext()


def progress_job(name, total=None, units='операций'):
    run = _active_run.get()
    return run.job(name, total, units) if run is not None else nullcontext()


def progress_update(completed=None, detail='', *, total=None, units='операций', skipped=0):
    run = _active_run.get()
    if run is not None:
        run.update(completed, detail, total, units, skipped)


def progress_extra(detail):
    run = _active_run.get()
    if run is not None:
        run.update_extra(detail)


def stage_cache(note=''):
    run = _active_run.get()
    if run is not None:
        run.cached += 1
        if note:
            run.note = note


def stage_note(note):
    run = _active_run.get()
    if run is not None:
        run.note = note


def report_tuning_time(name, seconds):
    run = _active_run.get()
    if run is not None:
        run.tuning.append((name, seconds))


def progress_warning(message):
    run = _active_run.get()
    if run is not None:
        run.note_warning()
        run.output(f'Предупреждение · {message}')
    else:
        print(message)


def full_run_active():
    return _active_run.get() is not None


def detail_print(*values, **kwargs):
    if not full_run_active():
        print(*values, **kwargs)
