"""Сведения о расчёте и их привязка к прогнозному CSV."""

import json
from datetime import datetime, timezone
from hashlib import file_digest
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import pandas as pd

from .forecast_metrics import paired_predictions

PRECIPITATION_TARGET_SCALE = 'mm'


def sha256_file(path):
    with path.open('rb') as source:
        return file_digest(source, 'sha256').hexdigest()


def input_file_state(paths):
    states = [path.stat() for path in paths]
    return [(state.st_ino, state.st_size, state.st_mtime_ns) for state in states]


def training_split(release_date, train_dates, *, horizon_months=1):
    last_month = pd.Timestamp(train_dates.max()) + pd.offsets.MonthBegin(horizon_months - 1)
    return {
        'release_month': pd.Timestamp(release_date).strftime('%Y-%m'),
        'target_start_month': pd.Timestamp(train_dates.min()).strftime('%Y-%m'),
        'target_end_month': last_month.strftime('%Y-%m'),
        'examples': len(train_dates),
    }


def save_forecast_result(csv_path, rows, *, source, mode, target, evaluation_period, models, run_settings=None):
    start, end = evaluation_period
    evaluated_months = {}
    for model_name, predictions in rows.groupby('Model', sort=False):
        pairs = paired_predictions(predictions)
        evaluated_months[model_name] = sorted(pairs['Date'].dt.strftime('%Y-%m').unique())
    metadata = {
        'calculated_at': datetime.now(timezone.utc).isoformat(),
        'source': source,
        'forecast_mode': mode,
        'target': target,
        'evaluation': {
            'requested_start_month': start,
            'requested_end_month': end,
            'months_with_pairs_by_model': {name: evaluated_months.get(name, []) for name in models},
        },
        'models': models,
    }
    if target == 'Precip':
        metadata['target_scale'] = PRECIPITATION_TARGET_SCALE
    if run_settings is not None:
        metadata['run_settings'] = run_settings
    json_path = csv_path.with_suffix('.json')
    with TemporaryDirectory(dir=csv_path.parent) as directory:
        staging = Path(directory)
        csv = staging / csv_path.name
        sidecar = staging / json_path.name
        rows.to_csv(csv, index=False)
        metadata['csv_sha256'] = sha256_file(csv)
        sidecar.write_text(json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')

        # Два файла заменяются по очереди. Блокировка защищает от смешения двух записей,
        # а контрольная сумма позволяет распознать незавершённую запись при чтении.
        lock = csv_path.with_suffix('.lock')
        try:
            lock.mkdir()
        except FileExistsError as exc:
            raise ValueError(f'{csv_path}: другой запуск сохраняет прогноз.') from exc
        try:
            backup = staging / 'previous.json'
            if json_path.exists():
                copyfile(json_path, backup)
            sidecar.replace(json_path)
            try:
                csv.replace(csv_path)
            except OSError:
                if backup.exists():
                    backup.replace(json_path)
                else:
                    json_path.unlink()
                raise
        finally:
            lock.rmdir()


def check_forecast_metadata(csv_path, evaluation_period):
    json_path = csv_path.with_suffix('.json')
    try:
        metadata = json.loads(json_path.read_text(encoding='utf-8'))
        evaluation = metadata['evaluation']
        saved_period = (evaluation['requested_start_month'], evaluation['requested_end_month'])
        expected_hash = metadata['csv_sha256']
    except FileNotFoundError as exc:
        raise ValueError('отсутствует JSON со сведениями о расчёте') from exc
    except (ValueError, KeyError, TypeError) as exc:
        raise ValueError('не удалось прочитать JSON со сведениями о расчёте') from exc
    if saved_period != evaluation_period:
        raise ValueError('изменился запрошенный период оценки')
    if sha256_file(csv_path) != expected_hash:
        raise ValueError('контрольная сумма CSV не совпадает со сведениями о расчёте')
    return metadata


# Переход с #63 на замеры #64 не изменил расчёт прогноза. Пары ограничены
# точными хешами обеих ревизий для checkout с LF и CRLF. Любое дальнейшее
# изменение расчётных модулей снова требует пересчёта.
_TIMING_MIGRATION = {
    '4eee1f28c3383ec272bc7aa22470154081ff19abe2f36796d24eb4425c4c89b8':
        '91f78e373debe6c4f33e383dd89ba9cc5f89d5761ac1eea047e8b77cb5fe7665',
    '4e256391968a18975f2ac49c559870c5fe171a360f806571425b1391341e58a9':
        '9ddeb71af81c7abef695c3c8aef237f6d3f87b901507e25c2899071ae3ec4361',
}


# Переиспользование входов и масштабированных выборок (#67) сохраняет прогнозы.
# Совместимость ограничена проверенными переходами для LF и CRLF.
_INPUT_REUSE_MIGRATION = {
    'd73787c4f74ca9ba6dd23e50b48333b8c5d903254d4dd44f5dde53705594718f':
        '4eee1f28c3383ec272bc7aa22470154081ff19abe2f36796d24eb4425c4c89b8',
    '7fa5cce808457c417054af15a9cc7c1464f7767e65881d4e507992bc94acbf6f':
        '4e256391968a18975f2ac49c559870c5fe171a360f806571425b1391341e58a9',
    '732d15eed3dbe93f7f7b6beed940e6c63d32b76baf9e69f0e66a16b26b651a1c':
        'bc5a0c483aa1fa389c30e77ceb1f74df3ae58ef74069ac2dafaf0c20a8fa82e9',
    'c0cd2230d37500dd1bdf1bf2e615e4e76b4eab40da1c4ae6cce1397f5e69658f':
        'c90abeb4b85f578d580e02d1b8d0137c6abe2fb9ed0ad53972a55de50a9c1eba',
}


# Перенос сценария карты станций (#69) изменил хеш meteo_loader.py,
# сохранив чтение и агрегацию исходных данных. Пары учитывают LF и CRLF.
_STATION_MAP_MIGRATION = {
    '1e1281e30dbb777043f96d9ce123cb618c961d0a3758cc165532b8ae3ab4bc6b':
        'd73787c4f74ca9ba6dd23e50b48333b8c5d903254d4dd44f5dde53705594718f',
    'ea081c360f61b8c812865d1ac648dcf69f9740aaefba37a3de80d8f3afeda0e1':
        '7fa5cce808457c417054af15a9cc7c1464f7767e65881d4e507992bc94acbf6f',
    '54e5be3dabb53bf358388760d45fe57beb18e3f3f21db406c9cb7d91ce736d9e':
        '732d15eed3dbe93f7f7b6beed940e6c63d32b76baf9e69f0e66a16b26b651a1c',
    'd074ec5d850b14a5971cf50b57ffc759466fd09b07b154a04b74b92661f8bbfb':
        'c0cd2230d37500dd1bdf1bf2e615e4e76b4eab40da1c4ae6cce1397f5e69658f',
}


# Покрытие в текстовом отчёте LSTM (#77) не меняет обучение и прогноз.
_LSTM_COVERAGE_REPORT_MIGRATION = {
    'c676c92f5aab2e85b0308d483c9a2b66ecc3affe84a1f2d4fc2cf7158b71cfd3':
        '73bb707006ada9884c500618c78d8df08b6003d2ff8ffe06a4d396fe0fa8ebcb',
    '5d229a4069876b0cef2b7debbb1c316c8b1257d9cbae4aafac1ef28df0054bc6':
        '421bb7b8af294e08f9196e9702103c8d05588ddaf2a3ae8f5a7b380f3a543e2b',
}


# Прогресс и порядок выполнения независимых выпусков (#79) сохраняют прогнозы.
# Совместимость с проверенными версиями ограничена вариантами LF и CRLF.
_RUN_PROGRESS_MIGRATION = {
    '79d273795d389224fbee2b8d5359f5bd77a33a9333fddf6071127973eda3bf8c':
        '1e1281e30dbb777043f96d9ce123cb618c961d0a3758cc165532b8ae3ab4bc6b',
    '3f5f4146d262833159b033399d9f988a7209141751536f7206d62f21362bda16':
        'ea081c360f61b8c812865d1ac648dcf69f9740aaefba37a3de80d8f3afeda0e1',
    '5d908b805cc7b6684ebfaf6110835163e3cd9c10fb2d6a677633ceda2f5c077e':
        'c676c92f5aab2e85b0308d483c9a2b66ecc3affe84a1f2d4fc2cf7158b71cfd3',
    'df91e5744186c36f396178664bf92962e314e99fed5522a78c546ff7b6ddae08':
        '5d229a4069876b0cef2b7debbb1c316c8b1257d9cbae4aafac1ef28df0054bc6',
}


# Отдельный декабрьский выпуск и карты LSTM (#83) сохраняют прежние расчёты.
_LSTM_VISUALIZATION_MIGRATION = {
    '6ab237f323577bae559cf2c4f79f240debe28158f5cb6f6eb653be6322ecccf1':
        '5d908b805cc7b6684ebfaf6110835163e3cd9c10fb2d6a677633ceda2f5c077e',
    '1c3071847b1519c6e470a8913bae56b356d90cccd4e4ac9f0134e44d8ad085b6':
        'df91e5744186c36f396178664bf92962e314e99fed5522a78c546ff7b6ddae08',
}


# Обучение осадков в миллиметрах меняет их прогнозы. Для DTR можно читать
# результаты прежних ревизий. Как и в остальных переходах, учтены LF и CRLF.
_DTR_ONLY_AFTER_PRECIPITATION_SCALE_CHANGE = {
    '10d1313cd09d2d25fe61eb1c0628a2d776989e51e3d42c765f108fd8596da1ea':
        '79d273795d389224fbee2b8d5359f5bd77a33a9333fddf6071127973eda3bf8c',
    '72286b6dcbc5a0a9e31596ec507cda56f0879688b3eea1885a7b9c8fd2550a75':
        '3f5f4146d262833159b033399d9f988a7209141751536f7206d62f21362bda16',
    '6e19afb17e850ee5c88a8c952d395e3ce2352e9b2ec04fce795a24210aa5f3a6':
        '6ab237f323577bae559cf2c4f79f240debe28158f5cb6f6eb653be6322ecccf1',
    'd0e61c29d08631d05e947922c2d53ea30b8dc9a8a0b35deb7a0fc8ab47714be3':
        '1c3071847b1519c6e470a8913bae56b356d90cccd4e4ac9f0134e44d8ad085b6',
}


# Вывод отдельных шкал (#87) не меняет прогнозы. Пары учитывают LF и CRLF.
_GROUP_PROGRESS_MIGRATION = {
    'c47a644aa8d83e9bb2503e951208ec6db072a6cb3873102ce6f85100aa25f52c':
        '10d1313cd09d2d25fe61eb1c0628a2d776989e51e3d42c765f108fd8596da1ea',
    '89499197f1f3f878fd433edb5a37eedd9f271e1f9c558b61a99f7e5c7d6d1f9a':
        '72286b6dcbc5a0a9e31596ec507cda56f0879688b3eea1885a7b9c8fd2550a75',
    'ed40385ce18cebe1791f5462da409692762e74bd97e398b9ec6ca34505af93fb':
        '6e19afb17e850ee5c88a8c952d395e3ce2352e9b2ec04fce795a24210aa5f3a6',
    '7008bd1fd47d4a3267a297956375ba569e773794319235bff8b76732303b5009':
        'd0e61c29d08631d05e947922c2d53ea30b8dc9a8a0b35deb7a0fc8ab47714be3',
}


# Краткие метрики в консоли сохраняют совместимость с результатами #87.
_FORECAST_SUMMARY_MIGRATION = {
    '96a7a7ecc54588aa0730ff493662c87017773870461db74d84be18e269ee341f':
        'c47a644aa8d83e9bb2503e951208ec6db072a6cb3873102ce6f85100aa25f52c',
    '1ca831e3020df9c94ec86eaae130cf27ca05b25d0fc126dd7ab63301d7f52afe':
        '89499197f1f3f878fd433edb5a37eedd9f271e1f9c558b61a99f7e5c7d6d1f9a',
    'cea5fd4d806d703ada2015a0aef282798410b62d731214b53269412991bb31d3':
        'ed40385ce18cebe1791f5462da409692762e74bd97e398b9ec6ca34505af93fb',
    '36791b33dddd261ae478fb7498d7922cf42359424b53175cc4da480ae72cdeab':
        '7008bd1fd47d4a3267a297956375ba569e773794319235bff8b76732303b5009',
}


def compatible_code_hashes(current, *, target):
    hashes = [current]
    for migration in (_FORECAST_SUMMARY_MIGRATION, _GROUP_PROGRESS_MIGRATION):
        previous = migration.get(hashes[-1])
        if previous is not None:
            hashes.append(previous)
    if target == 'DTR' and hashes[-1] in _DTR_ONLY_AFTER_PRECIPITATION_SCALE_CHANGE:
        hashes.append(_DTR_ONLY_AFTER_PRECIPITATION_SCALE_CHANGE[hashes[-1]])
    for migration in (
        _LSTM_VISUALIZATION_MIGRATION, _RUN_PROGRESS_MIGRATION,
        _LSTM_COVERAGE_REPORT_MIGRATION, _STATION_MAP_MIGRATION,
        _INPUT_REUSE_MIGRATION, _TIMING_MIGRATION,
    ):
        previous = migration.get(hashes[-1])
        if previous is not None:
            hashes.append(previous)
    return tuple(hashes)


def same_forecast_settings(saved, current, code_key, *, target):
    if not isinstance(saved, dict):
        return False
    saved_hash = saved.get(code_key)
    return saved_hash in compatible_code_hashes(current[code_key], target=target) and saved == {**current, code_key: saved_hash}
