"""Подбор параметров помесячного и прямого годового прогноза."""

import argparse
import warnings
from functools import partial
from hashlib import file_digest
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.model_selection import ParameterGrid, ParameterSampler

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = 'modules'

from .annual_forecast import ANNUAL_FORECAST_MODE, annual_splits, annual_targets, prepare_annual_features
from .forecast_engine import (
    CRU_SOURCE_VERSION, MLP_NAME, REGRESSORS, build_regressor, clip_regression_predictions,
    fit_mlp_batch, forecast_input_files, load_forecast_data, parameter_digest, prepare_regression_inputs,
)
from .forecast_metadata import PRECIPITATION_TARGET_SCALE
from .mlp_diagnostics import MlpDiagnostics
from .model_parameters import (
    BEST_PARAMS, FORECAST_MODES, MODEL_PARAMS_FILENAME, MONTHLY_FORECAST_MODE,
    read_model_parameters, save_model_parameters,
)
from .monthly_features import monthly_splits, prepare_forecast_period, select_model_rows
from .project_settings import DEFAULT_MLP_WORKERS, MLP_WORKER_CHOICES, mlp_diagnostics_dir, results_dir
from .run_progress import detail_print, progress_job, progress_update, report_tuning_time

BASE_DIR = Path(__file__).resolve().parents[2]
TUNING_YEARS = {
    MONTHLY_FORECAST_MODE: (2022, 2023),
    ANNUAL_FORECAST_MODE: tuple(range(1980, 1990)),
}
MONTHLY_TUNING_LAST_MONTH = 11
N_ITER = 10
PARAM_GRIDS = {
    'Random Forest': {
        'n_estimators': [100, 150, 200],
        'max_depth': [7, 10, 15, 20],
        'min_samples_leaf': [5, 10, 15, 20],
        'max_features': ['sqrt', 1.0],
    },
    'K-Neighbors': {
        'n_neighbors': [15, 25, 40, 50],
        'weights': ['uniform', 'distance'],
    },
    'MLP Neural Network': {
        'hidden_layer_sizes': [(50,), (100,), (50, 25)],
        'alpha': [0.1, 1, 5],
        'activation': ['tanh'],
        'early_stopping': [True],
    },
}


def parameter_candidates(model_name, active_params):
    grid = PARAM_GRIDS[model_name]
    sampled = ParameterSampler(grid, n_iter=min(N_ITER, len(ParameterGrid(grid))), random_state=42)
    active_digest = parameter_digest(active_params)
    return [active_params, *(params for params in sampled if parameter_digest(params) != active_digest)]


def monthly_tuning_splits(history, forecasts, monthly, dates, target_var):
    train_rows = select_model_rows(history, target_var)
    facts = monthly.set_index(['Date', 'WMO'])[target_var]
    for date, train, test in monthly_splits(train_rows, forecasts, dates):
        actual = facts.reindex(pd.MultiIndex.from_frame(test[['Date', 'WMO']]))
        yield train, test, None, actual.to_numpy(), np.repeat(date.to_datetime64(), len(test))


def annual_tuning_splits(features, monthly, years, target_var):
    targets = annual_targets(monthly, features, target_var)
    for train, test in annual_splits(features, targets, years):
        forecast = features.loc[test]
        if forecast.empty:
            continue
        months = pd.date_range(forecast['Date'].iat[0], periods=targets.shape[1], freq='MS')
        yield features.loc[train], forecast, targets[train], targets[test], np.tile(months.to_numpy(), len(forecast))


def prepare_tuning_splits(monthly, mode, years, *, last_month=12):
    """Готовит признаки один раз для обоих показателей и всех кандидатов."""
    if mode not in FORECAST_MODES:
        raise ValueError(f'Неизвестный режим подбора: {mode}')
    monthly = monthly.loc[monthly['Year'] <= max(years)]
    if monthly.empty:
        raise ValueError(f'Нет данных для подбора до {max(years)} года.')

    if mode == ANNUAL_FORECAST_MODE:
        features = select_model_rows(prepare_annual_features(monthly, max(years)))
        return partial(annual_tuning_splits, features, monthly, years)

    last_date = pd.Timestamp(max(years), last_month, 1)
    dates = pd.DatetimeIndex([pd.Timestamp(year, month, 1) for year in years for month in range(1, 13)])
    dates = dates[dates <= last_date]
    monthly = monthly.loc[monthly['Date'] <= last_date]
    history, forecasts = prepare_forecast_period(monthly, dates)
    return partial(monthly_tuning_splits, history, select_model_rows(forecasts), monthly, dates)


def select_parameters(splits, target_var, model_name, candidates, *, diagnostics=None, mode=None,
                      dataset=None, mlp_workers=1):
    """Сравнивает региональные прогнозы кандидатов на общей выборке."""
    model_class = REGRESSORS[model_name]
    min_train_size = max(params.get('n_neighbors', 1) for params in candidates)
    results = []
    pending = []
    completed = 0

    def finish_mlp():
        nonlocal completed
        if not pending:
            return
        progress_update(completed, f'MLP · параллельных выпусков {len(pending)}')
        batches = fit_mlp_batch([work for work, _, _ in pending], mlp_workers)
        for (predictions, recorded, _, caught), (_, observed, forecasts) in zip(batches, pending, strict=True):
            if diagnostics is not None:
                diagnostics.fits.extend(recorded)
            for warning in caught:
                warnings.warn_explicit(*warning)
            forecasts.update({index: values.ravel()[observed] for index, values in enumerate(predictions)})
            results.append(pd.DataFrame(forecasts))
            completed += len(predictions)
            progress_update(completed, 'выпуски MLP готовы')
        pending.clear()

    for train, test, train_targets, facts, dates in splits:
        observed = np.isfinite(facts.ravel())
        if len(train) < min_train_size or not observed.any():
            progress_update(completed, 'выпуск пропущен', skipped=len(candidates))
            continue
        release = pd.Timestamp(dates[0])
        progress_update(completed, f'выпуск {release:%Y-%m}')
        prepared = prepare_regression_inputs(train, test, target_var, train_targets)
        forecasts = {'Date': dates[observed], 'Fact': facts.ravel()[observed]}
        if model_name == MLP_NAME and mlp_workers > 1:
            pending.append(((prepared, candidates, release, mode, dataset, target_var), observed, forecasts))
            if len(pending) == mlp_workers:
                finish_mlp()
            continue
        X_train, X_test, train_targets = prepared
        for index, params in enumerate(candidates):
            progress_update(completed, f'выпуск {release:%Y-%m} · кандидат {index + 1}/{len(candidates)}')
            model = build_regressor(model_class, model_name, params)
            if diagnostics is None:
                model.fit(X_train, train_targets)
            else:
                diagnostics.fit(model, X_train, train_targets, date=release, mode=mode, dataset=dataset, target=target_var)
            completed += 1
            progress_update(completed, f'выпуск {release:%Y-%m} · кандидат {index + 1}/{len(candidates)}')
            forecasts[index] = clip_regression_predictions(model.predict(X_test)).ravel()[observed]
        results.append(pd.DataFrame(forecasts))

    finish_mlp()
    progress_update(completed, total=completed, units='обучений')
    if not results:
        raise ValueError(f'{model_name}, {target_var}: нет общей выборки для оценки кандидатов.')
    paired = pd.concat(results, ignore_index=True)
    candidate_columns = list(range(len(candidates)))
    if not np.isfinite(paired[candidate_columns].to_numpy()).all():
        raise ValueError(f'{model_name}, {target_var}: получен нечисловой или бесконечный прогноз.')
    by_month = paired.groupby('Date').mean()
    mae = by_month[candidate_columns].sub(by_month['Fact'], axis=0).abs().mean()
    winner = mae.idxmin()
    result = {
        'parameters': candidates[winner],
        'selection': 'tuning',
        'metric': 'regional_monthly_mae',
        'score': float(mae[winner]),
        'n_months': len(by_month),
        'n_station_months': len(paired),
    }
    if target_var == 'Precip':
        result['target_scale'] = PRECIPITATION_TARGET_SCALE
    return result


def tuning_data_source(base_dir, dataset_name, *, snapshot=None):
    if dataset_name == 'CRU_CEDA':
        return {'version': CRU_SOURCE_VERSION}
    if snapshot is not None:
        return {'sha256': {Path(path).name: digest for path, digest in snapshot['files_sha256'].items()}}
    checksums = {}
    for path in forecast_input_files(base_dir, dataset_name):
        with path.open('rb') as source:
            checksums[path.name] = file_digest(source, 'sha256').hexdigest()
    return {'sha256': checksums}


def tune_dataset(monthly, dataset_name, source, mode, years, active_records, *, diagnostics_dir, mlp_workers=1):
    is_monthly = mode == MONTHLY_FORECAST_MODE
    last_month = MONTHLY_TUNING_LAST_MONTH if is_monthly else 12
    splits = prepare_tuning_splits(monthly, mode, years, last_month=last_month)
    metadata = {'years': list(years), 'data_source': source}
    if is_monthly:
        start = f'{min(years)}-01'
        end = f'{max(years)}-{last_month:02d}'
        metadata.update(start_month=start, end_month=end)
        period = f'{start}_{end}'
        detail_print(f'Подбор {mode} за {start} — {end}')
        release_count = len(years) * 12 - (12 - last_month)
    else:
        period = f'{years[0]}-{years[-1]}'
        detail_print(f'Подбор {mode} за {years[0]}–{years[-1]} гг.')
        release_count = len(years)

    results = {}
    group = 'Помесячный подбор' if is_monthly else 'Годовой подбор'
    for target_var, models in BEST_PARAMS[dataset_name].items():
        for model_name, baseline in models.items():
            label = f'{group} · {dataset_name} · {target_var} · {model_name}'
            detail_print(label, flush=True)
            # Прежний помесячный подбор мог учитывать зарезервированный декабрь.
            initial = baseline if is_monthly else active_records[target_var][model_name]['parameters']
            candidates = parameter_candidates(model_name, initial)
            diagnostics = MlpDiagnostics() if model_name == MLP_NAME else None
            with progress_job(label, release_count * len(candidates), 'обучений'):
                started = perf_counter()
                result = select_parameters(
                    splits(target_var), target_var, model_name, candidates, diagnostics=diagnostics,
                    mode=mode, dataset=dataset_name, mlp_workers=mlp_workers,
                )
                elapsed = perf_counter() - started
                report_tuning_time(label, elapsed)
                if diagnostics is not None:
                    diagnostics.save(diagnostics_dir / f'{mode}_{dataset_name}_{target_var}_{period}.json')
            result.update(metadata)
            results[mode, dataset_name, target_var, model_name] = result
            print(f"  Лучшая региональная MAE {result['score']:.4f} · параметры {result['parameters']}")
            detail_print(f"  месяцев={result['n_months']}, пар={result['n_station_months']}")
    return results


def main(argv=None, *, inputs=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('both', *FORECAST_MODES), default='both')
    parser.add_argument('--mlp-workers', type=int, choices=MLP_WORKER_CHOICES, default=DEFAULT_MLP_WORKERS)
    args = parser.parse_args(argv)
    modes = FORECAST_MODES if args.mode == 'both' else (args.mode,)
    path = results_dir(BASE_DIR) / MODEL_PARAMS_FILENAME
    diagnostics_dir = mlp_diagnostics_dir(BASE_DIR) / 'tuning'
    active_records = read_model_parameters(path)
    updates = {}
    for dataset_name in BEST_PARAMS:
        if inputs is None:
            monthly, snapshot = load_forecast_data(BASE_DIR, dataset_name), None
        else:
            monthly, snapshot = inputs.forecast_snapshot(dataset_name)
        if monthly.empty:
            parser.exit(1, f'Нет рабочих данных для {dataset_name}. Проверьте подготовку данных по README.\n')
        source = tuning_data_source(BASE_DIR, dataset_name, snapshot=snapshot)
        for mode in modes:
            years = TUNING_YEARS[mode]
            updates.update(tune_dataset(
                monthly, dataset_name, source, mode, years, active_records[mode][dataset_name],
                diagnostics_dir=diagnostics_dir, mlp_workers=args.mlp_workers,
            ))

    save_model_parameters(path, updates)
    print(f'Параметры сохранены в {path}')


if __name__ == '__main__':
    main()
