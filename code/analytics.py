# -*- coding: utf-8 -*-
"""
Аналитический модуль постобработки данных курсовой работы.
Задачи:
1. Создание структуры директорий.
2. Чтение данных долгосрочной валидации за общий период.
3. Сохранение региональных таблиц и покрытия валидации в Excel.
4. Расчет статистических метрик точности моделей (R2, MAE, RMSE) по всей зоне степей.
5. Генерация атласа карт за общий расчётный год с динамической шкалой и кубической интерполяцией.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from modules.forecast_engine import prepare_monthly_forecast_data
from modules.forecast_metrics import (
    calculate_climatology_comparison, format_forecast_metrics, paired_predictions, regional_forecast_summary,
    station_month_climatology,
)
from modules.annual_forecast import FORECAST_MONTHS
from modules.cru_loader import load_monthly_cru
from modules.meteo_loader import load_monthly_meteo, meteo_input_files
from modules.project_settings import (
    ANALYSIS_YEAR, CRU_VERSION, cru_csv_path, results_dir,
)
from modules.run_progress import detail_print, progress_job, progress_update, progress_warning
from modules.validation_results import ValidationResults, format_validation_coverage, standalone_validation

# --- КОНСТАНТЫ ПУТЕЙ ---
PROJECT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = results_dir(PROJECT_DIR)
ANALYTICS_DIR = RESULTS_DIR / "analytics_reports"
FORECAST_MODELS = ('Random Forest', 'K-Neighbors', 'MLP Neural Network', 'LSTM Neural Network')
FORECAST_VALUE_COLUMNS = ['Fact', *FORECAST_MODELS]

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

# --- СЛОВАРИ ПЕРЕВОДА ДЛЯ КАРТ ---
RU_MONTHS = {
    1: "Январь", 2: "Февраль", 3: "Март", 4: "Апрель", 5: "Май", 6: "Июнь",
    7: "Июль", 8: "Август", 9: "Сентябрь", 10: "Октябрь", 11: "Ноябрь", 12: "Декабрь"
}

RU_DATASETS = {
    'METEO_RU': "Метео_РФ",
    'CRU_CEDA': "CRU_CEDA"
}

RU_VARS = {
    'DTR': "DTR",
    'Precip': "Осадки"
}

RU_MODELS_FILE = {
    'Fact': "Факт",
    'Random Forest': "Случайный_Лес",
    'K-Neighbors': "Ближайшие_Соседи",
    'MLP Neural Network': "Нейросеть",
    'LSTM Neural Network': 'LSTM'
}

RU_MODELS_TITLE = {
    'Fact': "Фактические данные",
    'Random Forest': "Модель Random Forest (RF)",
    'K-Neighbors': "Модель K-Neighbors (KNN)",
    'MLP Neural Network': "Модель MLP Neural Network",
    'LSTM Neural Network': 'Модель LSTM Neural Network'
}


def get_macroregion(lon):
    """Определяет макрорегион России на основе долготы."""
    if lon < 60:
        return 'Европейская часть'
    elif 60 <= lon < 90:
        return 'Западная Сибирь'
    elif 90 <= lon < 120:
        return 'Восточная Сибирь'
    else:
        return 'Дальний Восток'


def pivot_forecasts(forecasts):
    """Разворачивает результаты отдельных моделей по столбцам."""
    df = forecasts.copy()
    df['Date'] = pd.to_datetime(df['Date'])
    df['Year'] = df['Date'].dt.year
    df['Month'] = df['Date'].dt.month

    # CSVs serialize facts with different precision (LSTM uses four decimals).
    # Station identity must not depend on floating point fact/coordinate values.
    keys = ['Date', 'Year', 'Month', 'WMO']
    grouped = df.groupby(keys, dropna=False)
    metadata = grouped[['Latitude', 'Longitude', 'Fact']].first()
    for column in ('Latitude', 'Longitude', 'Fact'):
        bounds = grouped[column].agg(['min', 'max'])
        conflict = ~np.isclose(bounds['min'], bounds['max'], atol=0.0001, rtol=0, equal_nan=True)
        if conflict.any():
            raise ValueError(f'Несогласованные {column} для одной станции и месяца')
    # A model contributes only finite paired observations.
    finite_pairs = np.isfinite(df[['Fact', 'Forecast']]).all(axis=1)
    predictions = df.loc[finite_pairs].pivot_table(index=keys, columns='Model', values='Forecast')
    pivoted = metadata.join(predictions).reset_index()

    # Проверка на наличие всех четырёх моделей
    for model in FORECAST_MODELS:
        if model not in pivoted.columns:
            pivoted[model] = np.nan

    # Добавляем макрорегион
    pivoted['Region'] = pivoted['Longitude'].apply(get_macroregion)
    return pivoted


def aggregate_annual_forecasts(monthly, group_columns, target_var):
    """Считает годовые значения по полным 12-месячным рядам."""
    groups = monthly.groupby(group_columns)[FORECAST_VALUE_COLUMNS]
    aggregate = groups.mean() if target_var == 'DTR' else groups.sum(min_count=len(FORECAST_MONTHS))
    return aggregate.where(groups.count().eq(len(FORECAST_MONTHS))).dropna(subset=['Fact']).reset_index()


def generate_excel_reports(dataset_info, evaluation_period):
    """Сохраняет региональные таблицы и покрытие валидации по моделям."""
    print("3. Генерация Excel-отчетов по валидации...")
    
    regions_config = [
        ('Вся зона степей', None),
        ('Европейская часть', 'Европейская часть'),
        ('Западная Сибирь', 'Западная Сибирь'),
        ('Восточная Сибирь', 'Восточная Сибирь'),
        ('Дальний Восток', 'Дальний Восток')
    ]

    monthly_columns = ['Year', 'Month', *FORECAST_VALUE_COLUMNS, 'N_Stations']
    for index, info in enumerate(dataset_info.values()):
        progress_update(index, f"{info['dataset']} · {info['var']}", total=len(dataset_info), units='файлов')
        raw = info['raw'].replace([np.inf, -np.inf], np.nan).assign(Date=lambda rows: pd.to_datetime(rows['Date']))
        raw['Region'] = raw['Longitude'].apply(get_macroregion)
        present_models = set(raw['Model'].dropna())
        models = list(FORECAST_MODELS)
        missing_models = set(models) - present_models
        if missing_models:
            progress_warning(f"{info['dataset']} {info['var']}: нет моделей {', '.join(sorted(missing_models))}; общее сравнение будет пустым.")
        dates = pd.date_range(raw['Date'].min(), raw['Date'].max(), freq='MS') if not raw.empty else pd.DatetimeIndex([])
        var = info['var']
        dataset = info['dataset']
        
        start_year, end_year = info['period']
        file_name = f"{'Meteo_RU' if dataset == 'METEO_RU' else 'CRU_CEDA'}_{var}_{start_year}-{end_year}.xlsx"
        output_path = ANALYTICS_DIR / file_name
        
        detail_print(f"   Формирование отчета: {file_name}...")
        
        with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
            for sheet_name, region_name in regions_config:
                region_df = raw if region_name is None else raw.loc[raw['Region'] == region_name]
                monthly = regional_forecast_summary(region_df, models)
                if not region_df.empty:
                    monthly = monthly.reindex(dates)
                monthly['N_Stations'] = monthly['N_Stations'].fillna(0).astype(int)
                monthly_table = monthly.assign(
                    Year=monthly.index.year, Month=monthly.index.month,
                ).reindex(columns=monthly_columns)
                annual_table = aggregate_annual_forecasts(monthly_table, ['Year'], var)

                monthly_table.to_excel(writer, sheet_name=sheet_name, index=False)
                annual_table.to_excel(writer, sheet_name=sheet_name, startcol=len(monthly_columns) + 1, index=False)

            coverage_rows = []
            for model in FORECAST_MODELS:
                predictions = raw.loc[raw['Model'].eq(model)]
                dates = paired_predictions(predictions)['Date']
                coverage, missing = format_validation_coverage(dates, evaluation_period, include_missing=True).splitlines()
                coverage_rows.append((model, coverage, missing.removeprefix('Месяцы без пар: ')))
            coverage_table = pd.DataFrame(coverage_rows, columns=['Модель', 'Покрытие', 'Месяцы без пар'])
            coverage_table.to_excel(writer, sheet_name='Покрытие', index=False)
            for column, width in [('A', 24), ('B', 86), ('C', 48)]:
                writer.sheets['Покрытие'].column_dimensions[column].width = width

    progress_update(len(dataset_info), total=len(dataset_info), units='файлов')
    print("   -> Отчеты Excel успешно сохранены.")


def load_full_fact_data(*, inputs=None):
    """Загружает фактические данные METEO_RU и CRU до общего расчётного года включительно."""
    print("3.1. Загрузка полнопериодных фактических данных...")
    fact_datasets = {}

    # 1. Метеостанции РФ
    meteo_txt, coords_txt = meteo_input_files(PROJECT_DIR)
    if inputs is not None or (meteo_txt.exists() and coords_txt.exists()):
        print(f"   Загрузка фактических данных METEO_RU (1960-{ANALYSIS_YEAR} гг.)...")
        df_meteo_monthly = (load_monthly_meteo(meteo_txt, coords_txt) if inputs is None
                            else inputs.raw('METEO_RU')[0])
        df_meteo_monthly = df_meteo_monthly.loc[df_meteo_monthly['Year'] <= ANALYSIS_YEAR].copy()
        df_meteo_monthly['Region'] = df_meteo_monthly['Longitude'].apply(get_macroregion)
        fact_datasets['METEO_RU'] = df_meteo_monthly
    else:
        print("   ! ВНИМАНИЕ: Файлы данных Метео РФ не найдены.")

    # 2. CRU CEDA
    cru_csv = cru_csv_path(PROJECT_DIR)
    if inputs is not None or cru_csv.exists():
        print(f"   Загрузка фактических данных CRU TS {CRU_VERSION} (1901-{ANALYSIS_YEAR} гг.)...")
        df_cru = load_monthly_cru(cru_csv) if inputs is None else inputs.raw('CRU_CEDA')[0]
        df_cru = df_cru.loc[df_cru['Year'] <= ANALYSIS_YEAR].copy()
        df_cru['Region'] = df_cru['Longitude'].apply(get_macroregion)
        fact_datasets['CRU_CEDA'] = df_cru
    else:
        print("   ! ВНИМАНИЕ: Файл данных CRU CEDA не найден.")

    return fact_datasets


def generate_fact_only_excel_reports(fact_datasets):
    """Генерирует 4 Excel-отчета только с фактическими данными за полный исторический период."""
    print("3.2. Генерация Excel-отчетов с фактическими данными за весь период...")

    regions_config = [
        ('Вся зона степей', None),
        ('Европейская часть', 'Европейская часть'),
        ('Западная Сибирь', 'Западная Сибирь'),
        ('Восточная Сибирь', 'Восточная Сибирь'),
        ('Дальний Восток', 'Дальний Восток')
    ]

    for index, (dataset_key, df_fact) in enumerate(fact_datasets.items()):
        progress_update(index, dataset_key, total=len(fact_datasets), units='источников')
        prefix = 'Meteo_RU' if dataset_key == 'METEO_RU' else 'CRU_CEDA'
        min_year = int(df_fact['Year'].min())
        max_year = int(df_fact['Year'].max())

        for var in ['DTR', 'Precip']:
            file_name = f"{prefix}_{var}_Fact_{min_year}-{max_year}.xlsx"
            output_path = ANALYTICS_DIR / file_name
            detail_print(f"   Формирование отчета с фактом: {file_name}...")

            with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
                for sheet_name, region_name in regions_config:
                    if region_name is None:
                        region_df = df_fact
                    else:
                        region_df = df_fact[df_fact['Region'] == region_name]

                    if region_df.empty:
                        empty_monthly = pd.DataFrame(columns=['Year', 'Month', 'Fact'])
                        empty_annual = pd.DataFrame(columns=['Year', 'Fact', 'N_Months'])
                        empty_monthly.to_excel(writer, sheet_name=sheet_name, startcol=0, index=False)
                        empty_annual.to_excel(writer, sheet_name=sheet_name, startcol=7, index=False)
                        continue

                    # Левая таблица: Месячные значения факта (среднее по станциям региона)
                    monthly_avg = region_df.groupby(['Year', 'Month'])[var].mean().reset_index()
                    monthly_avg = monthly_avg.rename(columns={var: 'Fact'})
                    monthly_avg = monthly_avg.sort_values(['Year', 'Month']).reset_index(drop=True)
                    monthly_table = monthly_avg[['Year', 'Month', 'Fact']]

                    # Правая таблица: Годовые значения факта
                    groups = monthly_avg.groupby('Year')['Fact']
                    count = groups.count().reindex(range(min_year, max_year + 1), fill_value=0)
                    expected_months = len(FORECAST_MONTHS)
                    annual = groups.mean() if var == 'DTR' else groups.sum(min_count=expected_months)
                    annual_table = pd.DataFrame({
                        'Fact': annual.where(count.eq(expected_months)),
                        'N_Months': count,
                    }).rename_axis('Year').reset_index()

                    # Записываем обе таблицы бок о бок (пропуская столбец G - index 6)
                    monthly_table.to_excel(writer, sheet_name=sheet_name, startcol=0, index=False)
                    annual_table.to_excel(writer, sheet_name=sheet_name, startcol=7, index=False)

    progress_update(len(fact_datasets), total=len(fact_datasets), units='источников')
    print("   -> Отчеты Excel с фактическими данными за весь период успешно сохранены.")



def calculate_and_save_metrics(raw_datasets, fact_datasets, evaluation_period):
    """Рассчитывает метрики по периодам валидации и сохраняет их в metrics_summary.txt."""
    print("4. Расчет общих метрик точности моделей...")
    output_path = ANALYTICS_DIR / "metrics_summary.txt"
    climatologies = {}

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write("========================================================================\n")
        f.write("МЕТРИКИ ПРЯМОГО ПРОГНОЗА НА 12 МЕСЯЦЕВ (ежегодное переобучение)\n")
        f.write("========================================================================\n\n")

        for index, info in enumerate(raw_datasets.values()):
            progress_update(index, f"{info['dataset']} · {info['var']}", total=len(raw_datasets), units='таблиц')
            df_raw = info['raw']
            var = info['var']
            dataset = info['dataset']
            start_year, end_year = info['period']
            if dataset not in climatologies:
                monthly = fact_datasets.get(dataset)
                climatologies[dataset] = None if monthly is None or monthly.empty else station_month_climatology(
                    prepare_monthly_forecast_data(monthly, dataset), range(start_year, end_year + 1),
                )
            climatology = climatologies[dataset]
            
            f.write(f"ДАТАСЕТ: {dataset} | ПОКАЗАТЕЛЬ: {var} | ПЕРИОД CSV: {start_year}-{end_year} гг.\n")
            f.write("-" * 60 + "\n")
            if climatology is None:
                f.write("Для сравнения с климатологией нужны исходные месячные ряды.\n")
            
            rows = []
            for model in FORECAST_MODELS:
                predictions = df_raw.loc[df_raw['Model'] == model]
                dates = paired_predictions(predictions)['Date']
                coverage = format_validation_coverage(dates, evaluation_period, include_missing=True)
                f.write(f'{model}\n{coverage}\n')
                metrics = calculate_climatology_comparison(predictions, climatology, var)
                rows.extend({'Модель': model, **row} for row in metrics)
            f.write(format_forecast_metrics(rows) + "\n\n")
            f.write("=" * 70 + "\n\n")

    progress_update(len(raw_datasets), total=len(raw_datasets), units='таблиц')
    print(f"   -> Метрики точности сохранены в: {output_path.name}")


def generate_map_atlas(dataset_info, *, geography=None):
    """Строит атлас за последний год с общим месяцем у доступных рядов."""
    print("5. Запуск генерации атласа карт...")
    
    if not HAS_VISUALIZER:
        print("ОШИБКА: Визуализатор не найден. Пропуск карт.")
        return

    selection = select_atlas_year(dataset_info)
    if selection is None:
        progress_warning('Атлас пропущен. Нет полного общего года для обоих источников, двух показателей и всех четырёх моделей (включая LSTM).')
        return
    end_year, atlas_rows = selection
    print(f'   Год атласа — {end_year}. Полные общие ряды всех четырёх моделей.')

    if geography is None:
        geography = MapGeography(PROJECT_DIR)
    world_map = geography.world_map

    total_maps = 0

    for index, (info, pivoted_df) in enumerate(atlas_rows):
        var = info['var']
        dataset = info['dataset']
        
        dataset_folder = "meteo_ru" if dataset == 'METEO_RU' else "cru_ceda"
        atlas_path = Path(str(end_year)) / dataset_folder / var
        png_dir = ANALYTICS_DIR / 'maps_png' / atlas_path
        tiff_dir = ANALYTICS_DIR / 'maps_tiff' / atlas_path
        for folder in (png_dir, tiff_dir):
            folder.mkdir(parents=True, exist_ok=True)

        # Настройки палитры
        cmap = 'plasma' if var == 'DTR' else 'YlGnBu'
        var_label = 'Суточная амплитуда температуры, °C' if var == 'DTR' else 'Количество осадков, мм'
        ru_var_title = RU_VARS[var]

        df_target_year = pivoted_df[pivoted_df['Year'] == end_year].copy()

        # Определяем границы сетки по координатам всех станций этого датасета
        lat_min, lat_max = pivoted_df['Latitude'].min() - 0.5, pivoted_df['Latitude'].max() + 0.5
        lon_min, lon_max = pivoted_df['Longitude'].min() - 0.5, pivoted_df['Longitude'].max() + 0.5
        grid_lat, grid_lon = np.mgrid[lat_min:lat_max:MAP_GRID_STEP, lon_min:lon_max:MAP_GRID_STEP]

        # Генерируем 13 срезов: 12 месяцев + 1 годовой
        for month_idx in range(1, 14):
            part = str(month_idx) if month_idx < 13 else 'год'
            progress_update(index * 13 + month_idx - 1, f'{dataset} · {var} · {end_year} · {part}',
                            total=len(atlas_rows) * 13, units='срезов')
            is_annual = (month_idx == 13)
            
            # 1. Готовим данные среза для всех моделей и факта
            if is_annual:
                # Годовая агрегация для каждой станции
                df_slice = aggregate_annual_forecasts(df_target_year, ['WMO', 'Latitude', 'Longitude'], var)
                slice_name = "Год"
                title_time = f"Годовой срез {end_year} г."
            else:
                df_slice = df_target_year[df_target_year['Month'] == month_idx].copy()
                slice_name = RU_MONTHS[month_idx]
                title_time = f"{slice_name} {end_year} г."

            if df_slice.empty:
                continue

            points = df_slice[['Latitude', 'Longitude']].values

            # 2. Строим интерполированные гриды для Fact, RF, KNN, MLP, LSTM
            maps = {}
            ru_dataset_name = RU_DATASETS[dataset]
            
            for m in FORECAST_VALUE_COLUMNS:
                vals = df_slice[m].to_numpy()
                if not np.isfinite(vals).any():
                    continue
                da = interpolate_map(points, vals, grid_lat, grid_lon)
                if var == 'Precip':
                    da = da.clip(min=0)
                filename = f'{ru_dataset_name}_{ru_var_title}_{RU_MODELS_FILE[m]}_{slice_name}_{end_year}'
                da = geography.clip_map(da, filename)
                if da is not None:
                    maps[m] = (filename, da, vals)

            if not maps:
                continue
            # Общая шкала учитывает заливку и значения в исходных точках.
            values = np.concatenate([np.r_[da.values.ravel(), vals] for _, da, vals in maps.values()])
            finite = values[np.isfinite(values)]
            vmin, vmax = 0, 1
            if finite.size:
                # Округлим для аккуратности
                vmin = np.floor(finite.min() * 10) / 10
                vmax = np.ceil(finite.max() * 10) / 10
                # Для осадков гарантируем vmin >= 0
                if var == 'Precip':
                    vmin = max(0.0, vmin)

            # 4. Отрисовка и сохранение карт
            for m, (file_name_base, da, vals) in maps.items():
                model_title = RU_MODELS_TITLE[m]
                
                category = 'facts' if m == 'Fact' else 'forecasts'
                (png_dir / category).mkdir(parents=True, exist_ok=True)
                (tiff_dir / category).mkdir(parents=True, exist_ok=True)
                png_path = png_dir / category / f"{file_name_base}.png"
                tiff_path = tiff_dir / category / f"{file_name_base}.tif"

                title = f"{ru_var_title} ({model_title})\n{ru_dataset_name} | {title_time}"
                
                # Отрисовка
                fig, ax = plt.subplots(figsize=(18, 6))
                
                if world_map is not None:
                    world_map.plot(ax=ax, color='#e0e0e0', edgecolor='white', linewidth=0.2, zorder=0)
                
                im = plot_interpolated_map(ax, da, points, vals, cmap=cmap, vmin=vmin, vmax=vmax)
                ax.grid(True, linestyle=':', alpha=0.4, color='black', linewidth=0.8, zorder=2)
                
                # Добавляем легенду
                cbar = plt.colorbar(im, ax=ax, fraction=0.015, pad=0.02, shrink=0.7)
                cbar.set_label(var_label, fontsize=10)
                
                ax.set_title(title, fontsize=12, fontweight='bold', pad=10)
                ax.set_ylabel("Широта", fontsize=10)
                
                # Зумируем маску
                ax.set_xlim(lon_min - 10, lon_max + 15) 
                ax.set_ylim(lat_min - 8, lat_max + 12)
                
                plt.tight_layout()
                
                save_map_images(fig, png_path, tiff_path)
                plt.close()
                
                total_maps += 1
                
            detail_print(f"   [{dataset} {var}] {title_time}. Сохранено карт: {len(maps)}")

    progress_update(len(atlas_rows) * 13, total=len(atlas_rows) * 13, units='срезов')
    print(f"\n   -> Атлас сгенерирован! Создано {total_maps} карт в форматах PNG и TIFF.")


def load_lstm_validation(validation, dataset, var, period):
    """Reads the same requested validation period; never substitutes standard forecasts."""
    lstm = ValidationResults(validation.csv_dir.parent.parent / 'lstm', start_year=validation.start_year,
                             end_year=validation.end_year,
                             end_year_by_dataset=validation.end_year_by_dataset)
    path = lstm.path(dataset, var)
    try:
        rows = lstm.read(path, dataset)
        dates = pd.to_datetime(rows['Date'])
        rows = rows.assign(Date=dates).loc[dates.dt.year.between(*period)]
        rows = rows.loc[rows['Model'].eq('LSTM Neural Network')]
        if rows.empty:
            raise ValueError('нет строк LSTM за запрошенный период')
        return rows
    except (OSError, KeyError, ValueError) as error:
        progress_warning(f'LSTM {dataset} {var}: {path.name}: {error}. Сравнение четырёх моделей недоступно.')
        return None


def select_atlas_year(dataset_info):
    """Latest full year, retaining the same complete stations for every map per source/target."""
    expected = {(dataset, var) for dataset in RU_DATASETS for var in RU_VARS}
    by_key = {(info['dataset'], info['var']): info for info in dataset_info.values()}
    if not expected.issubset(by_key):
        return None
    eligible = {}
    common_years = None
    for key in sorted(expected):
        info = by_key[key]
        rows = info['pivoted']
        finite = np.isfinite(rows[['Latitude', 'Longitude', *FORECAST_VALUE_COLUMNS]]).all(axis=1)
        rows = rows.loc[finite & rows['Year'].between(*info['period'])].copy()
        keys = ['Year', 'WMO', 'Latitude', 'Longitude']
        counts = rows.groupby(keys)['Month'].transform('nunique')
        rows = rows.loc[counts.eq(len(FORECAST_MONTHS))]
        years = set(rows['Year'])
        common_years = years if common_years is None else common_years & years
        eligible[key] = rows
    if not common_years:
        return None
    year = max(common_years)
    return year, [(by_key[key], rows.loc[rows['Year'].eq(year)].copy())
                  for key, rows in eligible.items()]


def main(*, inputs=None, geography=None, validation=None):
    detail_print(">>> СТАРТ РАБОТЫ АНАЛИТИЧЕСКОГО МОДУЛЯ <<<\n")
    
    # Шаг 1. Папки
    ANALYTICS_DIR.mkdir(parents=True, exist_ok=True)
    
    # Шаг 2. Загрузка исходных CSV
    print("\n2. Загрузка исходных данных долгосрочной валидации...")
    if validation is None:
        validation = ValidationResults(RESULTS_DIR)
    dataset_info = {}
    for dataset in ('METEO_RU', 'CRU_CEDA'):
        period = validation.period(dataset)
        if period is None:
            print(f'   {dataset}: нет результата за запрошенный период валидации.')
            continue
        for var in RU_VARS:
            path = validation.path(dataset, var)
            try:
                detail_print(f'   Загрузка {path.name}...')
                df_raw = validation.read(path, dataset)
                dates = pd.to_datetime(df_raw['Date'])
                df_raw = df_raw.assign(Date=dates).loc[dates.dt.year.between(*period)]
                lstm_rows = load_lstm_validation(validation, dataset, var, period)
                if lstm_rows is not None:
                    df_raw = pd.concat([df_raw, lstm_rows], ignore_index=True)
                df_pivoted = pivot_forecasts(df_raw)
            except (OSError, KeyError, ValueError) as error:
                progress_warning(f'CSV {path.name} пропущен: {error}')
                continue
            dataset_info[dataset, var] = {
                'raw': df_raw, 'pivoted': df_pivoted, 'dataset': dataset, 'var': var, 'period': period,
            }
    
    # Шаг 3. Отчеты Excel за общий период валидации
    print()
    with progress_job('Excel · валидация'):
        generate_excel_reports(dataset_info, validation.evaluation_period)
    
    # Шаг 3.1 и 3.2. Отчеты Excel только с фактическими данными за весь доступный период
    print()
    fact_datasets = load_full_fact_data(inputs=inputs)
    if fact_datasets:
        with progress_job('Excel · исторические ряды'):
            generate_fact_only_excel_reports(fact_datasets)
    
    if dataset_info:
        print()
        with progress_job('Метрики'):
            calculate_and_save_metrics(dataset_info, fact_datasets, validation.evaluation_period)
        print()
        with progress_job('Атлас', 0, 'срезов'):
            generate_map_atlas(dataset_info, geography=geography)
    
    print(f"\n>>> РАБОТА ЗАВЕРШЕНА! Отчеты и атлас находятся в: {ANALYTICS_DIR} <<<")


if __name__ == "__main__":
    main(validation=standalone_validation(RESULTS_DIR, 'Таблицы, метрики и атлас валидации.'))
