"""Прогресс полного запуска и общий текстовый лог."""

import logging
import sys
import warnings
from contextlib import ExitStack, contextmanager, nullcontext, redirect_stderr, redirect_stdout
from contextvars import ContextVar
from threading import Event, RLock, Thread
from time import perf_counter
from traceback import format_exception


_active_run = ContextVar('active_run', default=None)


def duration(seconds):
    hours, seconds = divmod(int(seconds), 3600)
    minutes, seconds = divmod(seconds, 60)
    return f'{hours:02d}:{minutes:02d}:{seconds:02d}'


class MirrorStream:
    def __init__(self, stream, log, lock):
        self.stream = stream
        self.log = log
        self.lock = lock

    def write(self, text):
        with self.lock:
            self.stream.write(text)
            self.log.write(text)
        return len(text)

    def flush(self):
        with self.lock:
            self.stream.flush()
            self.log.flush()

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


class RunProgress:
    def __init__(self, path, stages, *, interval=60):
        self.path = path
        self.stages = stages
        self.interval = interval
        self.lock = RLock()
        self.stop = Event()
        self.records = {}
        self.tuning = []
        self.warning_count = 0
        self.current = None
        self.job_name = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stack = ExitStack()
        self.log = self.stack.enter_context(self.path.open('w', encoding='utf-8', buffering=1))
        self.console = self.stack.enter_context(redirect_stdout(MirrorStream(sys.stdout, self.log, self.lock)))
        self.stack.enter_context(redirect_stderr(MirrorStream(sys.stderr, self.log, self.lock)))
        token = _active_run.set(self)
        self.stack.callback(_active_run.reset, token)
        self.stack.enter_context(warnings.catch_warnings())
        warnings.showwarning = self.show_warning
        root = logging.getLogger()
        handler = RunLogHandler(self, echo=not root.handlers)
        handler.setFormatter(logging.Formatter('%(levelname)s · %(message)s'))
        root.addHandler(handler)
        self.stack.callback(root.removeHandler, handler)
        self.started = self.last_status = perf_counter()
        self.thread = Thread(target=self.heartbeat, name='run-progress', daemon=True)
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.stop.set()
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
        self.console.write(message + '\n')
        self.console.flush()

    def note_warning(self):
        with self.lock:
            self.warning_count += 1

    def show_warning(self, message, category, filename, lineno, file=None, line=None):
        self.note_warning()
        self.output(f'Предупреждение · {category.__name__} · {message}')

    def bar(self):
        sectors = []
        for stage in self.stages:
            fill = 40 if stage in self.records and self.records[stage][1] else 0
            if stage == self.current:
                fill = min(40, int(40 * (self.done + self.job_fraction) / self.total))
            cells, partial = divmod(fill, 8)
            edge = '▏▎▍▌▋▊▉'[partial - 1] if partial else ''
            sectors.append('█' * cells + edge + '░' * (5 - cells - len(edge)))
        return '[' + '┃'.join(sectors) + ']'

    def status(self, now, *, force=False):
        if self.current is None or (not force and now - self.last_status < self.interval):
            return
        parts = [self.current]
        if self.job_name:
            parts.append(self.job_name)
            if self.job_total:
                parts.append(f'{self.job_done}/{self.job_total} {self.units}'.strip())
            if self.detail:
                parts.append(self.detail)
            if self.extra:
                parts.append(self.extra)
            parts.append(duration(now - self.detail_started))
        else:
            parts.append(duration(now - self.stage_started))
        self.output(f'{self.bar()}  ' + ' · '.join(parts))
        self.last_status = now

    def heartbeat(self):
        while not self.stop.wait(min(self.interval, 1)):
            with self.lock:
                self.status(perf_counter())

    @contextmanager
    def stage(self, name, total):
        with self.lock:
            self.current = name
            self.total = max(total, 1)
            self.done = self.cached = self.job_done = self.job_total = 0
            self.job_fraction = 0
            self.note = ''
            self.stage_started = perf_counter()
            warning_start = self.warning_count
            self.output(f'\n{"═" * 10}  {self.stages.index(name) + 1}/{len(self.stages)}  {name}  {"═" * 10}')
            self.status(self.stage_started, force=True)
        finished = False
        try:
            yield
            finished = True
        finally:
            with self.lock:
                elapsed = perf_counter() - self.stage_started
                self.records[name] = elapsed, finished, self.cached, self.warning_count - warning_start, self.note
                self.current = None
                if finished:
                    suffix = f' · {self.note}' if self.note else ''
                    self.output(f'{self.bar()}  {name} · {duration(elapsed)}{suffix}')

    @contextmanager
    def job(self, name, total, units):
        with self.lock:
            self.job_name, self.job_total, self.units = name, total, units
            self.job_started, self.job_done, self.detail, self.extra = perf_counter(), 0, '', ''
            self.detail_started = self.job_started
            self.job_fraction = 0
            self.status(self.job_started)
        try:
            yield
            with self.lock:
                self.done += 1
        finally:
            with self.lock:
                self.job_name, self.job_done, self.job_total = None, 0, 0
                self.job_fraction = 0

    def update(self, completed, detail, total, units):
        with self.lock:
            now = perf_counter()
            if self.job_name is not None:
                if total is not None:
                    self.job_total, self.units = total, units
                    self.job_done = min(self.job_done, total)
                if completed is not None:
                    self.job_done = min(completed, self.job_total)
                self.job_fraction = max(self.job_fraction, self.job_done / max(1, self.job_total))
                if detail != self.detail:
                    self.detail_started = now
                self.detail = detail
                self.extra = ''
            self.status(now)

    def update_extra(self, detail):
        with self.lock:
            self.extra = detail
            self.status(perf_counter())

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


def run_step(name, total=1):
    run = _active_run.get()
    return run.stage(name, total) if run is not None else nullcontext()


def progress_job(name, total=0, units=''):
    run = _active_run.get()
    return run.job(name, total, units) if run is not None else nullcontext()


def progress_update(completed=None, detail='', *, total=None, units=''):
    run = _active_run.get()
    if run is not None:
        run.update(completed, detail, total, units)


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
