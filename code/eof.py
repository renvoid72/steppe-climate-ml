# -*- coding: utf-8 -*-
"""
Модуль математического разложения метеорологических полей методом ЕОФ (PCA).
Задачи:
1. Расчет ЕОФ (PCA) по четырём сезонам по исходным месячным наблюдениям за 1990–2024 гг.
2. Сохранение графиков и карт пространственных мод в сезонные подпапки.
3. Группировка объясненной дисперсии по сезонам в variance_summary.txt.
4. Расчет и экспорт исторических временных серий ЕОФ (PC-1, PC-2, PC-3)
   по 5 регионам на отдельные вкладки в Excel файлы:
   - CRU (с 1920 г.)
   - Метеостанции РФ (с 1960 г.)
"""

import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from modules.cru_loader import load_monthly_cru
from modules.meteo_loader import load_monthly_meteo, meteo_input_files
from modules.monthly_features import with_monthly_dates
from modules.project_settings import (
    ANALYSIS_YEAR, CRU_VERSION, VALIDATION_START_YEAR, cru_csv_path, results_dir,
)
from modules.run_progress import detail_print, progress_extra, progress_job, progress_update, progress_warning

# --- КОНСТАНТЫ ПУТЕЙ ---
PROJECT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = results_dir(PROJECT_DIR)
EOF_DIR = RESULTS_DIR / "eof_results"

# Добавляем путь к коду для импорта средств построения карт
sys.path.append(str(PROJECT_DIR / "code"))
try:
    from modules.visualizer import (
        MapGeography, MAP_GRID_STEP, interpolate_map, plot_interpolated_map, save_map_images,
    )
    HAS_VISUALIZER = True
except ImportError as e:
    HAS_VISUALIZER = False
    print(f"ВНИМАНИЕ: Не удалось импортировать средства построения карт: {e}")


def create_directories():
    """Создает структуру папок для ЕОФ-анализа (включая сезонные подпапки)."""
    print("1. Создание структуры папок...")
    folders = [EOF_DIR, EOF_DIR / "plots"]
    seasons = ['Winter', 'Spring', 'Summer', 'Autumn']
    for s in seasons:
        folders.append(EOF_DIR / "plots" / s)
        for ds in ['meteo_ru', 'cru_ceda']:
            for param in ['DTR', 'Precip']:
                folders.append(EOF_DIR / "maps_png" / s / ds / param)
                folders.append(EOF_DIR / "maps_tiff" / s / ds / param)
                
    for folder in folders:
        folder.mkdir(parents=True, exist_ok=True)
    print("   -> Папки успешно созданы.")


# --- ВСПОМОГАТЕЛЬНЫЕ МЕТОДЫ ДЛЯ ИСТОРИЧЕСКОГО АНАЛИЗА ---

def load_meteo_ru_monthly(*, inputs=None):
    """Загружает и агрегирует данные метеостанций РФ из all_steppe_data.txt."""
    if inputs is not None:
        return with_monthly_dates(inputs.raw('METEO_RU')[0])
    meteo_file, coords_file = meteo_input_files(PROJECT_DIR)
    if not meteo_file.exists() or not coords_file.exists():
        raise FileNotFoundError("Файлы данных METEO_RU не найдены в папке 'meteo_ru'.")

    return with_monthly_dates(load_monthly_meteo(meteo_file, coords_file))


def load_cru_ceda_monthly(*, inputs=None):
    """Загружает готовые сеточные данные CRU CEDA."""
    if inputs is not None:
        return with_monthly_dates(inputs.raw('CRU_CEDA')[0])
    cru_file = cru_csv_path(PROJECT_DIR)
    if not cru_file.exists():
        raise FileNotFoundError(f"Файл CRU TS {CRU_VERSION} не найден: {cru_file}. Запустите code/modules/prepare_cru.py.")
    return with_monthly_dates(load_monthly_cru(cru_file))


EOF_REGIONS = (
    ('Вся зона степей', None, None),
    ('Европейская часть', None, 60),
    ('Западная Сибирь', 60, 90),
    ('Восточная Сибирь', 90, 120),
    ('Дальний Восток', 120, None),
)


class EOFDataUnavailable(ValueError):
    """Данных среза недостаточно для расчёта ЕОФ."""


def regional_rows(rows, lon_min, lon_max):
    if lon_min is not None:
        rows = rows.loc[rows['Longitude'] >= lon_min]
    if lon_max is not None:
        rows = rows.loc[rows['Longitude'] < lon_max]
    return rows


def eof_calendar_matrix(rows, variable, start_year, end_year):
    """Формирует календарную матрицу «месяц — станция» по доступным фактам."""
    calendar = pd.date_range(f'{start_year}-01-01', f'{end_year}-12-01', freq='MS', name='Date')
    dates = pd.to_datetime(rows['Date']).dt.to_period('M').dt.to_timestamp()
    rows = rows.assign(Date=dates).loc[dates.isin(calendar), ['Date', 'WMO', variable]]
    values = rows.replace({variable: {np.inf: np.nan, -np.inf: np.nan}})
    # Одна ячейка соответствует станции и календарному месяцу.
    return values.groupby(['Date', 'WMO'])[variable].first().unstack('WMO').reindex(calendar)


def fit_eof(matrix, n_components=None):
    """Отбирает станции, вычисляет месячные аномалии и оценивает компоненты."""
    observed = matrix.dropna(how='all')
    if observed.empty:
        raise EOFDataUnavailable('Нет наблюдений для анализа.')
    missing_months = matrix.index.month.unique().difference(observed.index.month.unique())
    if len(missing_months):
        months = ', '.join(map(str, missing_months))
        raise EOFDataUnavailable(f'Нет наблюдений для календарных месяцев: {months}.')

    # Считаем долю пропусков от календаря среза, включая месяцы без единой записи.
    available = matrix.loc[:, matrix.notna().mean().ge(0.90)].dropna(how='all')
    normals = available.groupby(available.index.month).transform('mean')
    anomalies = available.fillna(normals).sub(normals).dropna(axis=1)
    # Не включаем в PCA даты, для которых у отобранных станций нет ни одного факта.
    anomalies = anomalies.loc[available[anomalies.columns].notna().any(axis=1)]
    n_months, n_stations = anomalies.shape
    if n_components is not None and min(n_months, n_stations) < n_components:
        raise EOFDataUnavailable(
            f'Недостаточно данных для {n_components} компонент (месяцев: {n_months}, станций: {n_stations}).'
        )
    if n_months < 2 or not anomalies.var(ddof=0).gt(0).any():
        raise EOFDataUnavailable('Недостаточно изменчивых наблюдений для оценки дисперсии.')

    pca = PCA(n_components=n_components)
    scores = pca.fit_transform(StandardScaler().fit_transform(anomalies))
    pc_names = [f'PC-{index}' for index in range(1, pca.n_components_ + 1)]
    pcs = pd.DataFrame(scores, index=anomalies.index, columns=pc_names)
    return pcs, pca, anomalies.columns


def calculate_regional_pcs(df_monthly, param, lon_min=None, lon_max=None, start_year=1920, end_year=ANALYSIS_YEAR):
    """Выполняет разложение PCA для конкретного региона, параметра и периода."""
    rows = regional_rows(df_monthly, lon_min, lon_max)
    matrix = eof_calendar_matrix(rows, param, start_year, end_year)
    try:
        pcs, _, _ = fit_eof(matrix, n_components=3)
    except EOFDataUnavailable as error:
        progress_warning(f'{param}. Пропуск: {error}')
        return None
    return pcs


def export_historical_eof_series(*, inputs=None):
    """Экспортирует исторические ряды компонент по регионам в Excel."""
    print("\n4. Расчет и экспорт исторических временных серий ЕОФ (PC)...")
    datasets = (
        ('CRU_CEDA', load_cru_ceda_monthly, 1920, ANALYSIS_YEAR),
        ('Meteo_RU', load_meteo_ru_monthly, 1960, ANALYSIS_YEAR),
    )
    progress_update(0, total=len(datasets), units='источников')
    completed = 0
    for dataset, load_monthly, start_year, end_year in datasets:
        progress_update(completed, dataset)
        print(f'   Обработка {dataset} ({start_year}-{end_year} гг.)...')
        try:
            monthly = load_monthly(inputs=inputs)
        except (OSError, ValueError) as error:
            print(f'   ! Ошибка при чтении {dataset}: {error}')
            progress_update(skipped=1)
            continue

        path = EOF_DIR / f'{dataset}_EOF_TimeSeries_{start_year}-{end_year}.xlsx'
        with pd.ExcelWriter(path, engine='openpyxl') as writer:
            for region, lon_min, lon_max in EOF_REGIONS:
                detail_print(f'      Регион: {region}...')
                progress_extra(region)
                all_columns = []
                tables = []
                for variable in ('DTR', 'Precip'):
                    pcs = calculate_regional_pcs(monthly, variable, lon_min, lon_max, start_year, end_year)
                    all_columns.extend(f'PC-{i}_{variable}' for i in range(1, 4))
                    if pcs is not None:
                        tables.append(pcs.add_suffix(f'_{variable}'))

                if tables:
                    merged = pd.concat(tables, axis=1).sort_index().reindex(columns=all_columns).reset_index()
                    merged['Date'] = merged['Date'].dt.strftime('%Y-%m-%d')
                else:
                    merged = pd.DataFrame({'Статус': ['Недостаточно данных для трёх компонент']})
                merged.to_excel(writer, sheet_name=region, index=False)
        completed += 1
        progress_update(completed)
        print(f'   -> Файл успешно сохранен: {path.name}')


def export_all_components_variance(df, out_path, period, variable):
    """Экспортирует объяснённую дисперсию всех компонент по регионам."""
    print(f'   Расчет полной таблицы объясненной дисперсии: {out_path.name}...')
    with pd.ExcelWriter(out_path, engine='openpyxl') as writer:
        for region, lon_min, lon_max in EOF_REGIONS:
            matrix = eof_calendar_matrix(
                regional_rows(df, lon_min, lon_max), variable, *period,
            )
            try:
                _, pca, _ = fit_eof(matrix)
            except EOFDataUnavailable as error:
                progress_warning(f'{region}. Пропуск: {error}')
                pd.DataFrame({'Статус': [str(error)]}).to_excel(writer, sheet_name=region, index=False)
                continue

            ev = pca.explained_variance_ratio_ * 100
            cumulative_ev = np.cumsum(ev)
            cumulative_ev[-1] = 100
            pd.DataFrame({
                'Компонента': [f'ЕОФ-{i+1}' for i in range(len(ev))],
                'Объясненная дисперсия (%)': np.round(ev, 4),
                'Накопленная дисперсия (%)': np.round(cumulative_ev, 4),
            }).to_excel(writer, sheet_name=region, index=False)

    print(f'   -> Успешно сохранен: {out_path.name}')


# --- ОСНОВНАЯ ЛОГИКА ---

def main(*, inputs=None, geography=None, validation=None,
         start_year=VALIDATION_START_YEAR, end_year=ANALYSIS_YEAR):
    """Анализирует исходные наблюдения; validation оставлен для совместимости вызовов.

    Период валидации моделей не ограничивает сезонные ЕОФ и исторические PC.
    start_year/end_year управляют только общим периодом сезонных ЕОФ и дисперсии.
    """
    if start_year > end_year:
        raise ValueError('Начало периода EOF должно быть не позже его конца.')
    detail_print(">>> СТАРТ ОБНОВЛЕННОГО МОДУЛЯ ЕОФ (PCA) С СЕЗОНАМИ И ЭКСПОРТОМ <<<\n")
    
    # Шаг 1. Создание папок
    create_directories()
    
    if HAS_VISUALIZER and geography is None:
        geography = MapGeography(PROJECT_DIR)
    period = (start_year, end_year)
    monthly_by_dataset = {}
    for dataset, loader in (('METEO_RU', load_meteo_ru_monthly), ('CRU_CEDA', load_cru_ceda_monthly)):
        try:
            monthly_by_dataset[dataset] = loader(inputs=inputs)
        except (OSError, ValueError) as error:
            progress_warning(f'Исходные наблюдения {dataset} пропущены: {error}')

    # Конфигурация для расчётов ЕОФ по сезонам
    datasets_config = [
        {
            'name': 'METEO_RU',
            'param': 'DTR',
            'variance_filename': 'Meteo_RU_DTR_EOF_Variance_All.xlsx',
            'title_ds': 'Метеостанции РФ',
            'title_param': 'DTR',
            'dir_name': 'meteo_ru'
        },
        {
            'name': 'METEO_RU',
            'param': 'Precip',
            'variance_filename': 'Meteo_RU_Precip_EOF_Variance_All.xlsx',
            'title_ds': 'Метеостанции РФ',
            'title_param': 'Осадки',
            'dir_name': 'meteo_ru'
        },
        {
            'name': 'CRU_CEDA',
            'param': 'DTR',
            'variance_filename': 'CRU_CEDA_DTR_EOF_Variance_All.xlsx',
            'title_ds': 'CRU CEDA',
            'title_param': 'DTR',
            'dir_name': 'cru_ceda'
        },
        {
            'name': 'CRU_CEDA',
            'param': 'Precip',
            'variance_filename': 'CRU_CEDA_Precip_EOF_Variance_All.xlsx',
            'title_ds': 'CRU CEDA',
            'title_param': 'Осадки',
            'dir_name': 'cru_ceda'
        }
    ]

    variance_results = []

    print("\n2. Анализ ЕОФ по сезонам...")
    for item in datasets_config:
        with progress_job(f"{item['name']} · {item['param']}", 5, 'расчётов'):
            dataset = item['name']
            if dataset not in monthly_by_dataset:
                continue
            period_label = f'{period[0]}-{period[1]}'
            detail_print(f"\n   Обработка {item['title_ds']} | {item['title_param']} ({period_label} гг.)...")
            df = monthly_by_dataset[dataset]

            coords_df = df[['WMO', 'Latitude', 'Longitude']].drop_duplicates(subset=['WMO'])
            wmo_to_coords = coords_df.set_index('WMO')[['Latitude', 'Longitude']].to_dict('index')
            matrix = eof_calendar_matrix(df, item['param'], *period)

            # Определение сезонов
            seasons_def = {
                'Winter': {'months': [12, 1, 2], 'name_ru': 'Зима'},
                'Spring': {'months': [3, 4, 5], 'name_ru': 'Весна'},
                'Summer': {'months': [6, 7, 8], 'name_ru': 'Лето'},
                'Autumn': {'months': [9, 10, 11], 'name_ru': 'Осень'}
            }

            # Расчет PCA отдельно по сезонам
            completed = 0
            for s_name, s_info in seasons_def.items():
                progress_update(completed, s_info['name_ru'])
                detail_print(f"      Разложение для сезона: {s_info['name_ru']}...")
                season_matrix = matrix.loc[matrix.index.month.isin(s_info['months'])]
                try:
                    pcs, pca, stations = fit_eof(season_matrix, n_components=3)
                except EOFDataUnavailable as error:
                    print(f"        Пропуск ({s_info['name_ru']}): {error}")
                    progress_update(skipped=1)
                    continue
                completed += 1
                loadings = pca.components_
                explained_var = pca.explained_variance_ratio_ * 100

                detail_print(f"        Объясненная дисперсия: ЕОФ-1: {explained_var[0]:.2f}%, ЕОФ-2: {explained_var[1]:.2f}%, ЕОФ-3: {explained_var[2]:.2f}%")
            
                # Сохранение дисперсии для отчета
                variance_results.append({
                    'season': s_info['name_ru'],
                    'ds': item['title_ds'],
                    'param': item['title_param'],
                    'period': period_label,
                    'ev1': explained_var[0],
                    'ev2': explained_var[1],
                    'ev3': explained_var[2]
                })
            
                # Отрисовка графиков временного хода (Principal Components)
                plt.figure(figsize=(14, 5))
                plt.plot(pcs.index, pcs['PC-1'], label=f'PC-1 ({explained_var[0]:.2f}%)', color='#1f77b4', linewidth=1.5, marker='o', markersize=3)
                plt.plot(pcs.index, pcs['PC-2'], label=f'PC-2 ({explained_var[1]:.2f}%)', color='#2ca02c', linewidth=1.5, marker='s', markersize=3)
                plt.plot(pcs.index, pcs['PC-3'], label=f'PC-3 ({explained_var[2]:.2f}%)', color='#d62728', linewidth=1.5, marker='^', markersize=3)
                plt.axhline(0, color='black', linestyle='--', linewidth=0.8, alpha=0.7)
            
                plt.title(f"Временной ход глав. компонент (PCs) | Сезон: {s_info['name_ru']}\n{item['title_ds']} | {item['title_param']} ({period_label} гг.)", fontsize=12, fontweight='bold')
                plt.xlabel("Годы", fontsize=10)
                plt.ylabel("Амплитуда", fontsize=10)
                plt.legend(loc='upper right', fontsize=10)
                plt.grid(True, linestyle=':', alpha=0.5)
                plt.tight_layout()
            
                plot_name = f"PC_timeseries_{item['name']}_{item['param']}.png"
                plt.savefig(EOF_DIR / "plots" / s_name / plot_name, dpi=200)
                plt.close()
            
                # Генерация карт пространственных мод
                if not HAS_VISUALIZER:
                    continue
                png_dir = EOF_DIR / "maps_png" / s_name / item['dir_name'] / item['param']
                tiff_dir = EOF_DIR / "maps_tiff" / s_name / item['dir_name'] / item['param']
            
                lats = np.array([wmo_to_coords[wmo]['Latitude'] for wmo in stations])
                lons = np.array([wmo_to_coords[wmo]['Longitude'] for wmo in stations])
            
                located = np.isfinite(lats) & np.isfinite(lons)
                if not located.any():
                    continue
                lat_min, lat_max = lats[located].min() - 0.5, lats[located].max() + 0.5
                lon_min, lon_max = lons[located].min() - 0.5, lons[located].max() + 0.5
                grid_lat, grid_lon = np.mgrid[lat_min:lat_max:MAP_GRID_STEP, lon_min:lon_max:MAP_GRID_STEP]
                points = np.column_stack((lats[located], lons[located]))
                clean_ds = item['title_ds'].replace(' ', '_')
                saved_maps = 0

                for m in range(3):
                    eof_num = m + 1
                    vals = loadings[m][located]
                    file_name_base = f"Пространственная_мода_ЕОФ-{eof_num}_{clean_ds}_{item['title_param']}_{s_name}"
                    da = geography.clip_map(interpolate_map(points, vals, grid_lat, grid_lon), file_name_base)
                    if da is None:
                        continue

                    max_abs = max(np.nanmax(np.abs(da.values), initial=0), np.nanmax(np.abs(vals), initial=0)) or 1.0
                    vmin, vmax = -max_abs, max_abs
                
                    # Отрисовка карты
                    fig, ax = plt.subplots(figsize=(18, 6))
                
                    if geography.world_map is not None:
                        geography.world_map.plot(ax=ax, color='#e0e0e0', edgecolor='white', linewidth=0.2, zorder=0)
                
                    im = plot_interpolated_map(ax, da, points, vals, cmap='coolwarm', vmin=vmin, vmax=vmax)
                    ax.grid(True, linestyle=':', alpha=0.4, color='black', linewidth=0.8, zorder=2)
                
                    cbar = plt.colorbar(im, ax=ax, fraction=0.015, pad=0.02, shrink=0.7)
                    cbar.set_label("Нагрузка ЕОФ (безразм.)", fontsize=10)
                
                    title = f"Пространственная мода ЕОФ-{eof_num} | Сезон: {s_info['name_ru']} | {item['title_ds']} | {item['title_param']} ({period_label} гг.)\nДоля объясненной дисперсии: {explained_var[m]:.2f}%"
                    ax.set_title(title, fontsize=12, fontweight='bold', pad=10)
                    ax.set_ylabel("Широта", fontsize=10)
                
                    ax.set_xlim(lon_min - 10, lon_max + 15)
                    ax.set_ylim(lat_min - 8, lat_max + 12)
                
                    plt.tight_layout()
                
                    png_path = png_dir / f"{file_name_base}.png"
                    tiff_path = tiff_dir / f"{file_name_base}.tif"
                
                    save_map_images(fig, png_path, tiff_path)
                    plt.close()
                    saved_maps += 1
                
                detail_print(f"        {s_info['name_ru']}. Сохранено карт: {saved_maps}")

            variance_path = EOF_DIR / item['variance_filename']
            if period != (VALIDATION_START_YEAR, ANALYSIS_YEAR):
                variance_path = variance_path.with_stem(f'{variance_path.stem}_{period_label}')
            progress_update(completed, 'дисперсия по регионам')
            export_all_components_variance(df, variance_path, period, item['param'])
            progress_update(completed + 1)

    # Шаг 3. Сохранение отчета по дисперсии
    print("\n3. Сохранение отчета по дисперсии...")
    variance_summary_path = EOF_DIR / "variance_summary.txt"
    with open(variance_summary_path, 'w', encoding='utf-8') as f:
        f.write("========================================================================\n")
        f.write("ДОЛИ ОБЪЯСНЕННОЙ ДИСПЕРСИИ ДЛЯ ПЕРВЫХ ТРЕХ МОД ЕОФ ПО СЕЗОНАМ\n")
        f.write("========================================================================\n\n")
        
        # Группируем по сезонам
        seasons_in_results = ['Зима', 'Весна', 'Лето', 'Осень']
        for s in seasons_in_results:
            f.write(f"========================================================================\n")
            f.write(f"СЕЗОН: {s}\n")
            f.write(f"========================================================================\n\n")
            
            s_res = [res for res in variance_results if res['season'] == s]
            for res in s_res:
                f.write(f"  ДАТАСЕТ: {res['ds']} | ПОКАЗАТЕЛЬ: {res['param']} | ПЕРИОД: {res['period']} гг.\n")
                f.write(f"  " + "-" * 50 + "\n")
                f.write(f"    ЕОФ-1: {res['ev1']:8.2f}%\n")
                f.write(f"    ЕОФ-2: {res['ev2']:8.2f}%\n")
                f.write(f"    ЕОФ-3: {res['ev3']:8.2f}%\n")
                f.write(f"    Суммарно (3 моды): {res['ev1']+res['ev2']+res['ev3']:8.2f}%\n\n")
            f.write("\n")
            
    print(f"   -> Отчет успешно сохранен в: {variance_summary_path.name}")

    # Шаг 4. Расчет и экспорт исторических временных серий ЕОФ
    with progress_job('Исторические временные ряды'):
        export_historical_eof_series(inputs=inputs)
    
    print(f"\n>>> РАБОТА ЗАВЕРШЕНА! Все результаты ЕОФ-анализа находятся в: {EOF_DIR} <<<")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='EOF исходных месячных наблюдений, независимо от валидации моделей.')
    parser.add_argument('--start-year', type=int, default=VALIDATION_START_YEAR,
                        help='Начало общего периода сезонных EOF и дисперсии (по умолчанию %(default)s).')
    parser.add_argument('--end-year', type=int, default=ANALYSIS_YEAR,
                        help='Конец общего периода; исторические PC всегда до ANALYSIS_YEAR (по умолчанию %(default)s).')
    args = parser.parse_args()
    main(start_year=args.start_year, end_year=args.end_year)
