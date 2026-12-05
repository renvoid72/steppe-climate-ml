# -*- coding: utf-8 -*-
"""
================================================================================
 Скрипт глубокого обучения (Deep Learning / LSTM) для климатического прогнозирования
 Проект: Исследование климатических показателей степной зоны РФ (Версия 011)
 Модель: Long Short-Term Memory (LSTM Neural Network на PyTorch)
 Входное окно состоит из последовательных календарных месяцев одной станции.
================================================================================
"""

import sys
import argparse
import os
import time
from contextlib import nullcontext
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from modules.annual_forecast import (
    ANNUAL_FORECAST_MODE, annual_prediction_rows, annual_splits, annual_targets, print_monthly_errors,
)
from modules.cru_loader import load_monthly_cru
from modules.forecast_engine import (
    ForecastTimings, files_digest, load_forecast_input_snapshot, mark_prediction_source, prepare_monthly_forecast_data,
)
from modules.forecast_metadata import (
    check_forecast_metadata, input_file_state, same_forecast_settings, save_forecast_result, training_split,
)
from modules.forecast_metrics import (
    format_forecast_summary, paired_predictions, station_month_climatology,
)
from modules.model_parameters import MONTHLY_FORECAST_MODE
from modules.project_settings import (
    ANALYSIS_YEAR, VALIDATION_START_YEAR, VALIDATION_END_YEAR,
    cru_csv_path, forecast_filename, results_dir, validation_filename,
)
from modules.prepare_cru import ensure_cru_csv
from modules.reporting import DualLogger, ForecastSummary, report_print
from modules.run_progress import full_run_active, progress_extra, progress_job, progress_update, run_step, stage_cache
from modules.validation_results import ValidationResults

# --- СИСТЕМНЫЕ ПУТИ ---
PROJECT_DIR = Path(__file__).resolve().parent.parent
CODE_DIR = PROJECT_DIR / "code"
MODULES_DIR = CODE_DIR / "modules"

RESULTS_DIR = results_dir(PROJECT_DIR) / "lstm"
STD_CSV_DIR = RESULTS_DIR / "standard_forecast" / "csv_data"
VAL_CSV_DIR = RESULTS_DIR / "validation_results" / "csv_data"
REPORT_FILE = RESULTS_DIR / "forecast_report.txt"

FORECAST_COLUMNS = ['Date', 'WMO', 'Latitude', 'Longitude', 'Forecast', 'Fact', 'Model', 'Target_Var']
LSTM_MODEL_NAME = 'LSTM Neural Network'
LSTM_NETWORK = {'hidden_dim': 64, 'num_layers': 2, 'dropout': 0.2, 'head_dim': 32, 'head_dropout': 0.1}
LSTM_CODE_HASH = files_digest([Path(__file__), *(MODULES_DIR / name for name in (
    'forecast_engine.py', 'annual_forecast.py', 'monthly_features.py', 'meteo_loader.py', 'cru_loader.py',
))])
LSTM_SEED = 42
LSTM_BATCH_SIZE = 256
LSTM_MONTHLY_EPOCHS = 20
LSTM_ANNUAL_EPOCHS = 15
LSTM_OPTIMIZER = {'lr': 0.005, 'weight_decay': 1e-4}
LSTM_HUBER_DELTA = 1.0
LSTM_MAX_GRAD_NORM = 1.0

# Подключение путей для импорта
for p in [str(CODE_DIR), str(MODULES_DIR), str(PROJECT_DIR)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from modules.meteo_loader import SteppeClimateLoader, load_monthly_meteo, meteo_input_files


# ==============================================================================
# АРХИТЕКТУРА ГЛУБОКОЙ НЕЙРОСЕТИ (PyTorch LSTM)
# ==============================================================================
class ClimateLSTM(nn.Module):
    """
    Глубокая рекуррентная нейросеть LSTM для временных рядов климатических показателей.
    Состоит из 2 слоев LSTM с Dropout и полносвязной регрессионной головки (MLP Head).
    """
    def __init__(
        self, input_dim, hidden_dim=LSTM_NETWORK['hidden_dim'], num_layers=LSTM_NETWORK['num_layers'],
        dropout=LSTM_NETWORK['dropout'], output_dim=1,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        head_dim = LSTM_NETWORK['head_dim']
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, head_dim),
            nn.ReLU(),
            nn.Dropout(LSTM_NETWORK['head_dropout']),
            nn.Linear(head_dim, output_dim)
        )

    def forward(self, x):
        # x shape: (batch_size, seq_len, input_dim)
        lstm_out, _ = self.lstm(x)
        # Берем скрытое состояние последнего временного шага
        last_step = lstm_out[:, -1, :]
        out = self.fc(last_step)
        return out.squeeze(-1)


# ==============================================================================
# ОСНОВНОЙ ДВИЖОК ОБУЧЕНИЯ И ПРОГНОЗИРОВАНИЯ LSTM
# ==============================================================================
class LSTMFORECASTENGINE(ForecastSummary):
    def __init__(self, base_dir=PROJECT_DIR, lookback_window=12, *, inputs=None):
        self.base_dir = Path(base_dir)
        self.inputs = inputs
        self.lookback = lookback_window # 12 месяцев истории
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        super().__init__()

    def load_data(self, dataset_name):
        """Загрузка и базовая подготовка климатических данных."""
        if dataset_name == 'METEO_RU':
            file_path, coords_path = meteo_input_files(self.base_dir)
            
            if not file_path.exists() or not coords_path.exists():
                print(f"  ОШИБКА: Файлы данных не найдены в {self.base_dir}/meteo_ru")
                return pd.DataFrame()

            df_monthly = load_monthly_meteo(file_path, coords_path)
            
        elif dataset_name == 'CRU_CEDA':
            file_path = cru_csv_path(self.base_dir)
            if not file_path.exists():
                print(f"  ОШИБКА: Не найден файл {file_path}")
                return pd.DataFrame()
            df_monthly = load_monthly_cru(file_path)
        else:
            raise ValueError(f"Неизвестный dataset_name: {dataset_name}")

        df_monthly = prepare_monthly_forecast_data(df_monthly, dataset_name)
        df_monthly = df_monthly.sort_values(by=['WMO', 'Date']).reset_index(drop=True)
        return df_monthly

    def _load_input_snapshot(self, dataset_name):
        try:
            if self.inputs is not None:
                rows, source = self.inputs.forecast_snapshot(dataset_name)
                return rows.sort_values(['WMO', 'Date']).reset_index(drop=True), source
            return load_forecast_input_snapshot(self.base_dir, dataset_name, self.load_data)
        except FileNotFoundError as error:
            print(f'  ОШИБКА: Не найден файл {error.filename}')
            return pd.DataFrame(), None

    def _prepare_features_df(self, df):
        """Добавление гармонических сезонных признаков."""
        df = df.copy()
        df['Month_sin'] = np.sin(2 * np.pi * df['Date'].dt.month / 12)
        df['Month_cos'] = np.cos(2 * np.pi * df['Date'].dt.month / 12)
        return df

    def _build_sequences(self, df, target_var, *, annual=False):
        """Формирует входные окна. Для годового прогноза последнее значение — декабрь."""
        df = self._prepare_features_df(df.sort_values(['WMO', 'Date']))
        
        # Подготовка признаков: целевая + ко-переменная + календарь + координаты
        if target_var == 'DTR':
            t_col = 'DTR'
            aux_col = 'Precip'
            target_series = df[t_col].values
            aux_series = np.log1p(df[aux_col].values)
        else:
            t_col = 'Precip'
            aux_col = 'DTR'
            target_series = np.log1p(df[t_col].values)
            aux_series = df[aux_col].values

        features_raw = np.column_stack([
            target_series,
            aux_series,
            df['Month_sin'].values,
            df['Month_cos'].values,
            df['Latitude'].values,
            df['Longitude'].values
        ])

        dates_all = df['Date'].values
        months_all = (df['Date'].dt.year * 12 + df['Date'].dt.month).to_numpy()
        wmo_all = df['WMO'].to_numpy()
        lat_all = df['Latitude'].values
        lon_all = df['Longitude'].values

        X_list, y_list, date_list, wmo_list, lat_list, lon_list = [], [], [], [], [], []

        for w in np.unique(wmo_all):
            mask = (wmo_all == w)
            w_feats = features_raw[mask]
            w_dates = dates_all[mask]
            w_targets = df[target_var].values[mask]
            w_lats = lat_all[mask]
            w_lons = lon_all[mask]

            w_months = months_all[mask]
            if annual:
                # Последний месяц признаков — декабрь. Наличие будущего января не требуется.
                cutoffs = np.flatnonzero(w_months[self.lookback - 1:] % 12 == 0) + self.lookback
            else:
                if len(w_months) < self.lookback:
                    continue
                steps = np.lib.stride_tricks.sliding_window_view(np.diff(w_months) == 1, self.lookback - 1)
                cutoffs = np.flatnonzero(steps.all(axis=1)) + self.lookback

            for i in cutoffs:
                history = w_feats[i - self.lookback:i]
                if not np.isfinite(history).all():
                    continue
                if annual and not (np.diff(w_months[i - self.lookback:i]) == 1).all():
                    continue
                if not annual and i < len(w_months) and w_months[i] == w_months[i - 1] + 1:
                    date, coord_index = w_dates[i], i
                    target = w_targets[i] if np.isfinite(w_targets[i]) else np.nan
                else:
                    date = pd.Timestamp(w_dates[i - 1]) + pd.offsets.MonthBegin()
                    coord_index = i - 1
                    target = np.nan
                X_list.append(history)
                y_list.append(target)
                date_list.append(date)
                wmo_list.append(w)
                lat_list.append(w_lats[coord_index])
                lon_list.append(w_lons[coord_index])

        X_arr = np.array(X_list, dtype=np.float32).reshape(-1, self.lookback, features_raw.shape[1])
        y_arr = np.array(y_list, dtype=np.float32)
        date_arr = np.array(date_list, dtype=dates_all.dtype)
        wmo_arr = np.array(wmo_list, dtype=wmo_all.dtype)
        lat_arr = np.array(lat_list, dtype=np.float32)
        lon_arr = np.array(lon_list, dtype=np.float32)

        return X_arr, y_arr, date_arr, wmo_arr, lat_arr, lon_arr

    def _train_lstm_model(self, X_train, y_train, epochs=25, batch_size=LSTM_BATCH_SIZE):
        """Обучение LSTM сети на тензорах истории."""
        torch.manual_seed(LSTM_SEED)
        np.random.seed(LSTM_SEED)

        N, seq_len, n_feat = X_train.shape

        # Масштабирование признаков (StandardScaler по 2D развертке)
        scaler = StandardScaler()
        X_train_reshaped = X_train.reshape(-1, n_feat)
        scaler.fit(X_train_reshaped)
        X_train_scaled = scaler.transform(X_train_reshaped).reshape(N, seq_len, n_feat)

        # Стандартизация целей по обучающей выборке, отдельно для каждого горизонта.
        y_scaler = StandardScaler()
        y_matrix = y_train.reshape(N, -1)
        y_train_scaled = y_scaler.fit_transform(y_matrix).reshape(y_train.shape)

        # Создание DataLoader
        tensor_x = torch.tensor(X_train_scaled, dtype=torch.float32)
        tensor_y = torch.tensor(y_train_scaled, dtype=torch.float32)
        dataset = TensorDataset(tensor_x, tensor_y)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)

        # Модель
        model = ClimateLSTM(input_dim=n_feat, output_dim=y_matrix.shape[1]).to(self.device)
        criterion = nn.HuberLoss(delta=LSTM_HUBER_DELTA)
        optimizer = torch.optim.AdamW(model.parameters(), **LSTM_OPTIMIZER)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        model.train()
        for epoch in range(epochs):
            progress_extra(f'эпоха {epoch + 1}/{epochs}')
            for bx, by in loader:
                bx, by = bx.to(self.device), by.to(self.device)
                optimizer.zero_grad()
                out = model(bx)
                loss = criterion(out, by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=LSTM_MAX_GRAD_NORM)
                optimizer.step()
            scheduler.step()

        return model, scaler, y_scaler

    def _model_metadata(self, input_dim, output_dim, epochs, training):
        return {LSTM_MODEL_NAME: {
            'parameters': {
                'lookback_months': self.lookback,
                'network': {**LSTM_NETWORK, 'input_dim': input_dim, 'output_dim': output_dim},
                'epochs': epochs,
                'batch_size': LSTM_BATCH_SIZE,
                'optimizer': {'name': 'AdamW', **LSTM_OPTIMIZER},
                'scheduler': {'name': 'CosineAnnealingLR', 'T_max': epochs},
                'loss': {'name': 'HuberLoss', 'delta': LSTM_HUBER_DELTA},
                'max_grad_norm': LSTM_MAX_GRAD_NORM,
                'seed': LSTM_SEED,
            },
            'training': training,
        }}

    def _predict_lstm(self, model, scaler, y_scaler, X_test):
        """Инференс обученной LSTM модели на тестовых окнах."""
        model.eval()
        N, seq_len, n_feat = X_test.shape
        X_test_reshaped = X_test.reshape(-1, n_feat)
        X_test_scaled = scaler.transform(X_test_reshaped).reshape(N, seq_len, n_feat)

        tensor_x = torch.tensor(X_test_scaled, dtype=torch.float32).to(self.device)
        with torch.no_grad():
            raw_out = model(tensor_x).cpu().numpy()

        # Обратная денормализация
        preds = y_scaler.inverse_transform(raw_out.reshape(N, -1)).reshape(raw_out.shape)
        return np.maximum(0.0, preds)

    # ==========================================================================
    # 1. СТАНДАРТНЫЙ ПРОГНОЗ (1 ГОД ПОШАГОВО WALK-FORWARD)
    # ==========================================================================
    def _timestamp(self):
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        return time.perf_counter()

    def _run_settings(self, epochs):
        settings = {'code_hash': LSTM_CODE_HASH, 'torch': str(torch.__version__),
                    'device': str(self.device), 'lookback': self.lookback, 'epochs': epochs,
                    'cudnn_enabled': self.device.type == 'cuda' and torch.backends.cudnn.enabled}
        if self.device.type == 'cuda':
            settings['gpu'] = torch.cuda.get_device_name(self.device)
        return settings

    def _reuse(self, path, period, source, settings, mode, target, block, normals, force):
        if force:
            return False
        try:
            initial = input_file_state((path,))
            metadata = check_forecast_metadata(path, period)
            if (not same_forecast_settings(metadata.get('run_settings'), settings, 'code_hash', target=target)
                    or metadata['source'] != source
                    or metadata['forecast_mode'] != mode or metadata['target'] != target):
                raise ValueError('изменились условия расчёта')
            rows = pd.read_csv(path)
            if input_file_state((path,)) != initial:
                raise ValueError('CSV изменился при чтении')
        except (OSError, KeyError, ValueError) as error:
            print(f'[RUN] {path.name}: {error}')
            return False
        timing = metadata['models'].get(LSTM_MODEL_NAME, {}).get('timing')
        print(f'[SKIP] {path.name}')
        stage_cache()
        if mode == ANNUAL_FORECAST_MODE and not rows.empty:
            print_monthly_errors(paired_predictions(rows), emit=report_print)
        metrics = self.add_result(
            rows, normals, block, source['dataset'], target, LSTM_MODEL_NAME, timing,
            evaluation_period=period if mode == ANNUAL_FORECAST_MODE else None,
        )
        if full_run_active():
            print(format_forecast_summary(LSTM_MODEL_NAME, metrics))
        return True

    def run_standard_forecast(self, target_year, dataset_name, *, target_month=None, force=False):
        period = str(target_year) if target_month is None else f'{target_year}-{target_month:02d}'
        forecast_dates = pd.date_range(period, periods=12 if target_month is None else 1, freq='MS')
        evaluation_period = (forecast_dates[0].strftime('%Y-%m'), forecast_dates[-1].strftime('%Y-%m'))
        report_print("\n" + "="*80)
        report_print(f" БЛОК 1: ПРОГНОЗ НА МЕСЯЦ ({dataset_name} | Период оценки: {period})")
        report_print(" Переобучение ежемесячно")
        report_print("="*80)

        t_load_start = time.perf_counter()
        df_full, source = self._load_input_snapshot(dataset_name)
        t_load_end = time.perf_counter()
        report_print(f"  [Время загрузки данных и базовой предобработки: {t_load_end - t_load_start:.3f} сек]")

        if df_full.empty:
            return

        climatology = station_month_climatology(df_full, [target_year])
        epochs = LSTM_MONTHLY_EPOCHS
        STD_CSV_DIR.mkdir(parents=True, exist_ok=True)
        for target_var in ['DTR', 'Precip']:
            fname = forecast_filename(dataset_name, target_var, target_year, month=target_month)
            settings = self._run_settings(epochs)
            block = f'Стандартный прогноз ({period})'
            if self._reuse(STD_CSV_DIR / fname, evaluation_period, source, settings, MONTHLY_FORECAST_MODE,
                           target_var, block, climatology, force):
                continue
            label = f'Помесячный прогноз · {dataset_name} · {target_var} · LSTM · {period}'
            with progress_job(label, len(forecast_dates), 'обучений'):
                report_print(f"\n---> Параметр: {target_var} <---")
                report_print(f"\n  * Модель: {LSTM_MODEL_NAME}")

                # Формируем все временные окна
                X_all, y_all, dates_all, wmo_all, lats_all, lons_all = self._build_sequences(df_full, target_var)
                has_fact = np.isfinite(y_all)

                all_res_rows = []
                training = []
                total_fit_time = 0.0
                total_pred_time = 0.0

                for forecast_date in forecast_dates:
                    progress_update(detail=f'{forecast_date:%Y-%m}')

                    train_mask = (dates_all < forecast_date) & has_fact
                    test_mask = (dates_all == forecast_date)

                    if not np.any(train_mask) or not np.any(test_mask):
                        progress_update(detail=f'{forecast_date:%Y-%m} · пропуск', skipped=1)
                        continue

                    X_train, y_train = X_all[train_mask], y_all[train_mask]
                    X_test, y_test = X_all[test_mask], y_all[test_mask]
                    test_wmo = wmo_all[test_mask]
                    test_lat = lats_all[test_mask]
                    test_lon = lons_all[test_mask]

                    # 1. Обучение сети
                    t_fit_start = self._timestamp()
                    model, feat_scaler, y_scaler = self._train_lstm_model(X_train, y_train, epochs=epochs)
                    t_fit_end = self._timestamp()
                    fit_t = t_fit_end - t_fit_start
                    training.append(training_split(forecast_date, dates_all[train_mask]))
                    progress_update(len(training), f'{forecast_date:%Y-%m}')

                    # 2. Инференс прогноза
                    t_pred_start = self._timestamp()
                    # Сохраняем состав батча, по которому рассчитываются метрики.
                    scored = has_fact[test_mask]
                    preds = np.empty(len(y_test), dtype=np.float32)
                    for batch in (scored, ~scored):
                        if batch.any():
                            preds[batch] = self._predict_lstm(
                                model, feat_scaler, y_scaler, X_test[batch],
                            ).reshape(-1)
                    t_pred_end = self._timestamp()
                    pred_t = t_pred_end - t_pred_start

                    total_fit_time += fit_t
                    total_pred_time += pred_t

                    # Сохранение результатов шага
                    for i in range(len(preds)):
                        all_res_rows.append({
                            'Date': forecast_date.strftime('%Y-%m-%d'),
                            'WMO': test_wmo[i],
                            'Latitude': test_lat[i],
                            'Longitude': test_lon[i],
                            'Forecast': float(preds[i]),
                            'Fact': float(y_test[i]),
                            'Model': LSTM_MODEL_NAME,
                            'Target_Var': target_var
                        })

                df_out = pd.DataFrame(all_res_rows, columns=FORECAST_COLUMNS)
                # Сохранение CSV
                df_out = df_out.round({'Forecast': 4, 'Fact': 4})
                mark_prediction_source(df_out, dataset_name)
                models = self._model_metadata(X_all.shape[2], 1, epochs, training)
                timing = ForecastTimings(total_fit_time, total_pred_time).record(len(df_out))
                timing['device'] = str(self.device)
                models[LSTM_MODEL_NAME]['timing'] = timing
                save_forecast_result(
                    STD_CSV_DIR / fname, df_out, source=source, mode=MONTHLY_FORECAST_MODE, target=target_var,
                    evaluation_period=evaluation_period, models=models, run_settings=settings,
                )
                metrics = self.add_result(df_out, climatology, block, dataset_name, target_var, LSTM_MODEL_NAME, timing)
            print(f"  Сохранено · {fname}")
            if full_run_active():
                print(format_forecast_summary(LSTM_MODEL_NAME, metrics))


    # ==========================================================================
    # 2. ДОЛГОСРОЧНАЯ ВАЛИДАЦИЯ
    # ==========================================================================
    def run_validation(self, split_year, dataset_name, end_year=VALIDATION_END_YEAR, *, force=False):
        report_print("\n" + "="*80)
        report_print(f" БЛОК 2: ПРЯМОЙ ПРОГНОЗ НА 12 МЕСЯЦЕВ ({dataset_name} | Период оценки: {split_year}-{end_year})")
        report_print(" Переобучение ежегодно")
        report_print("="*80)

        t_load_start = time.perf_counter()
        df_full, source = self._load_input_snapshot(dataset_name)
        t_load_end = time.perf_counter()
        report_print(f"  [Время загрузки данных и базовой предобработки: {t_load_end - t_load_start:.3f} сек]")

        if df_full.empty:
            return

        data_max_year = df_full['Year'].max()
        final_year = min(end_year, data_max_year)
        test_years = list(range(split_year, final_year + 1))
        if not test_years:
            return

        climatology = station_month_climatology(df_full, test_years)
        evaluation_period = (f'{split_year}-01', f'{end_year}-12')
        epochs = LSTM_ANNUAL_EPOCHS
        history = df_full.loc[df_full['Year'] < final_year]
        VAL_CSV_DIR.mkdir(parents=True, exist_ok=True)
        for target_var in ['DTR', 'Precip']:
            fname = validation_filename(dataset_name, target_var, split_year, final_year)
            settings = self._run_settings(epochs)
            block = f'Валидация ({split_year}-{final_year})'
            if self._reuse(VAL_CSV_DIR / fname, evaluation_period, source, settings, ANNUAL_FORECAST_MODE,
                           target_var, block, climatology, force):
                continue
            label = f'Годовая валидация · {dataset_name} · {target_var} · LSTM · {split_year}–{final_year}'
            with progress_job(label, len(test_years), 'обучений'):
                report_print(f"\n---> Параметр: {target_var} <---")
                report_print(f"\n  * Модель: {LSTM_MODEL_NAME}")

                X_all, _, dates, wmo, lat, lon = self._build_sequences(history, target_var, annual=True)
                anchors = pd.DataFrame({'Date': dates, 'WMO': wmo, 'Latitude': lat, 'Longitude': lon})
                targets = annual_targets(df_full, anchors, target_var).astype(np.float32)

                results = []
                training = []
                total_fit_time = 0.0
                total_pred_time = 0.0

                for year, (train_mask, test_mask) in zip(test_years, annual_splits(anchors, targets, test_years), strict=True):
                    progress_update(detail=str(year))
                    if not np.any(train_mask) or not np.any(test_mask):
                        progress_update(detail=f'{year} · пропуск', skipped=1)
                        continue

                    t_fit_start = self._timestamp()
                    model, feat_scaler, y_scaler = self._train_lstm_model(
                        X_all[train_mask], targets[train_mask], epochs=epochs,
                    )
                    total_fit_time += self._timestamp() - t_fit_start
                    training.append(training_split(dates[test_mask][0], dates[train_mask], horizon_months=targets.shape[1]))
                    progress_update(len(training), str(year))

                    t_pred_start = self._timestamp()
                    preds = self._predict_lstm(model, feat_scaler, y_scaler, X_all[test_mask])
                    total_pred_time += self._timestamp() - t_pred_start
                    results.append(annual_prediction_rows(
                        anchors.loc[test_mask], preds, targets[test_mask], LSTM_MODEL_NAME, target_var,
                    ))

                df_out = pd.concat(results, ignore_index=True) if results else pd.DataFrame(columns=FORECAST_COLUMNS)
                # Сохранение CSV
                df_out = df_out.reindex(columns=FORECAST_COLUMNS).round({'Forecast': 4, 'Fact': 4})
                df_out['Forecast_Mode'] = ANNUAL_FORECAST_MODE
                mark_prediction_source(df_out, dataset_name)
                models = self._model_metadata(X_all.shape[2], targets.shape[1], epochs, training)
                timing = ForecastTimings(total_fit_time, total_pred_time).record(len(df_out))
                timing['device'] = str(self.device)
                models[LSTM_MODEL_NAME]['timing'] = timing
                save_forecast_result(
                    VAL_CSV_DIR / fname, df_out, source=source, mode=ANNUAL_FORECAST_MODE, target=target_var,
                    evaluation_period=evaluation_period, models=models, run_settings=settings,
                )
                if not df_out.empty:
                    print_monthly_errors(paired_predictions(df_out), emit=report_print)
                metrics = self.add_result(
                    df_out, climatology, block, dataset_name, target_var, LSTM_MODEL_NAME, timing,
                    evaluation_period=evaluation_period,
                )
            print(f"  Сохранено · {fname}")
            if full_run_active():
                print(format_forecast_summary(LSTM_MODEL_NAME, metrics))

        return final_year


def main(*, force=False, inputs=None, no_cudnn=False, geography=None):
    from modules.visualizer import render_forecast_outputs

    cuda_available = torch.cuda.is_available()
    if cuda_available:
        gpu_name = torch.cuda.get_device_name(0)
        device_info = f"CUDA (GPU: {gpu_name})"
    else:
        cpu_count = os.cpu_count()
        device_info = f"CPU ({cpu_count} ядер/потоков)"

    backend = torch.backends.cudnn.flags(enabled=False) if cuda_available and no_cudnn else nullcontext()
    with run_step('LSTM'), backend, DualLogger(REPORT_FILE):
        t_global_start = time.perf_counter()

        print(f"\n>>> [ИНФОРМАЦИЯ О СИСТЕМЕ] Вычисления выполняются на устройстве: {device_info} <<<\n")
        if cuda_available:
            print('cuDNN включён.' if torch.backends.cudnn.enabled else 'cuDNN отключён.')

        report_print("="*100)
        report_print("      ОТЧЕТ ПО ВРЕМЕНИ ОБУЧЕНИЯ, СКОРОСТИ ВЫЧИСЛЕНИЙ И ТОЧНОСТИ МОДЕЛЕЙ ПРОГНОЗИРОВАНИЯ (LSTM)")
        report_print("="*100)

        # 1. Проверка ETL (исходных данных)
        meteo_file, _ = meteo_input_files(PROJECT_DIR)
        if not meteo_file.exists():
            SteppeClimateLoader(PROJECT_DIR).run()

        ensure_cru_csv(PROJECT_DIR)

        # 2. Инициализация движка
        engine = LSTMFORECASTENGINE(base_dir=PROJECT_DIR, lookback_window=12, inputs=inputs)

        # 3. Стандартный прогноз на следующий месяц
        datasets = ('METEO_RU', 'CRU_CEDA')
        for dataset in datasets:
            engine.run_standard_forecast(target_year=ANALYSIS_YEAR, dataset_name=dataset, force=force)
            engine.run_standard_forecast(ANALYSIS_YEAR - 1, dataset, target_month=12, force=force)

        # 4. Долгосрочная валидация
        end_year_by_dataset = {
            dataset: engine.run_validation(VALIDATION_START_YEAR, dataset, end_year=VALIDATION_END_YEAR, force=force)
            for dataset in datasets
        }

        # 5. Итоговая сводка
        engine.print_final_summary()

        t_global_end = time.perf_counter()
        print(f"\n  [Время текущего запуска LSTM: {t_global_end - t_global_start:.3f} сек]")
        print(f">>> Прогнозы LSTM сохранены в {RESULTS_DIR} <<<")
        print(f">>> Отчет сохранен в файл: {REPORT_FILE} <<<\n")

    validation = ValidationResults(
        RESULTS_DIR, start_year=VALIDATION_START_YEAR, end_year=VALIDATION_END_YEAR,
        end_year_by_dataset=end_year_by_dataset,
    )
    with run_step('Карты и графики LSTM'):
        render_forecast_outputs(PROJECT_DIR, RESULTS_DIR, year=ANALYSIS_YEAR, geography=geography, validation=validation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Рассчитывает прогнозы LSTM и собирает отчёт, карты и графики.')
    parser.add_argument('--force', action='store_true', help='Пересчитать прогнозы и валидацию LSTM.')
    parser.add_argument('--no-cudnn', action='store_true', help='Использовать CUDA с отключённым cuDNN.')
    args = parser.parse_args()
    main(force=args.force, no_cudnn=args.no_cudnn)
