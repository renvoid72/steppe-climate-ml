# -*- coding: utf-8 -*-
import logging

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.text import Text
from scipy.interpolate import LinearNDInterpolator, griddata
from scipy.spatial import Delaunay, QhullError
import xarray as xr
from itertools import product
from pathlib import Path

from .forecast_engine import read_prediction_csv
from .forecast_metrics import paired_predictions, pearson_correlation, regional_forecast_summary
from .project_settings import (
    ANALYSIS_YEAR, VALIDATION_START_YEAR, VALIDATION_END_YEAR, forecast_filename,
)
from .run_progress import detail_print, progress_extra, progress_job, progress_update
from .validation_results import ValidationResults, format_validation_coverage

DATASETS = ('METEO_RU', 'CRU_CEDA')
TARGETS = ('DTR', 'Precip')
GRAPH_CSV_COLUMNS = {'Date', 'WMO', 'Forecast', 'Fact', 'Model'}
MAP_GRID_STEP = 0.05
MONTHS_IN_SEASON = 3
MAX_FORECAST_TRIANGLE_EDGE_KM = 450
MIN_PEARSON_PAIRS = 3
INTERPOLATION_CAPTION = (
    'Заливка — кубическая интерполяция между исходными точками. '
    f"Шаг сетки отображения — {str(MAP_GRID_STEP).replace('.', ',')}°"
)

try:
    import geopandas as gpd
    from shapely.geometry import mapping
    import rioxarray  # Регистрирует accessor .rio.
    HAS_GEO = True
except ImportError:
    HAS_GEO = False

logger = logging.getLogger(__name__)

# --- СЛОВАРЬ ПЕРЕВОДА ---
RU_TITLES = {
    'DTR': 'Суточная амплитуда температуры (DTR)',
    'Precip': 'Осадки',
    'METEO_RU': 'Данные Метеостанций РФ',
    'CRU_CEDA': 'Данные CRU CEDA',
    'Random Forest': 'Случайный Лес (RF)',
    'K-Neighbors': 'Метод Ближайших Соседей (KNN)',
    'MLP Neural Network': 'Нейросеть (MLP)',
    'LSTM Neural Network': 'Нейросеть (LSTM)',
    'Winter': 'Зима', 'Spring': 'Весна', 
    'Summer': 'Лето', 'Autumn': 'Осень',
    'Correlation': 'Коэффициент Корреляции',
    'Accuracy': 'Оправдываемость прогноза (%)',
    'Fact': 'Фактические данные'
}

MODEL_COLORS = {
    'Random Forest': '#1f77b4',      
    'K-Neighbors': '#2ca02c',        
    'MLP Neural Network': '#d62728',
    'LSTM Neural Network': '#7b4397',
}


def interpolate_map(points, values, grid_lat, grid_lon, *, name=None):
    valid = np.isfinite(points).all(axis=1) & np.isfinite(values)
    grid = np.full(grid_lat.shape, np.nan)
    if valid.sum() >= 3:
        try:
            grid = griddata(points[valid], values[valid], (grid_lat, grid_lon), method='cubic')
        except QhullError:
            # Совпадающие или коллинеарные точки можно показать маркерами.
            pass
    return xr.DataArray(
        grid,
        coords={'latitude': grid_lat[:, 0], 'longitude': grid_lon[0, :]},
        dims=('latitude', 'longitude'),
        name=name,
    )


def interpolate_forecast_map(stations, metric, grid_lat, grid_lon):
    # Совпадающие координаты представляют одну опору сетки, но все станции сохраняются в NetCDF.
    values = stations.groupby(['Latitude', 'Longitude'], sort=False)[metric].mean()
    grid = np.full(grid_lat.shape, np.nan)

    if len(values) >= 3:
        locations = values.index.to_frame(index=False).to_numpy()
        lon_scale = np.cos(np.deg2rad(locations[:, 0].mean()))
        try:
            triangles = Delaunay(locations * [1, lon_scale])
        except QhullError:
            triangles = None

        if triangles is not None:
            lat, lon = np.deg2rad(locations[triangles.simplices]).transpose(2, 0, 1)
            next_lat = np.roll(lat, -1, axis=1)
            next_lon = np.roll(lon, -1, axis=1)
            haversine = (
                np.sin((next_lat - lat) / 2) ** 2
                + np.cos(lat) * np.cos(next_lat) * np.sin((next_lon - lon) / 2) ** 2
            )
            distances = 2 * 6371 * np.arcsin(np.sqrt(np.clip(haversine, 0, 1)))
            local = distances.max(axis=1) <= MAX_FORECAST_TRIANGLE_EDGE_KM
            query = np.column_stack((grid_lat.ravel(), grid_lon.ravel() * lon_scale))
            simplex = triangles.find_simplex(query)
            supported = (simplex >= 0) & local[np.maximum(simplex, 0)]
            if supported.any():
                interpolator = LinearNDInterpolator(triangles, values.to_numpy())
                grid.ravel()[supported] = interpolator(query[supported])

    return xr.DataArray(
        grid,
        coords={'latitude': grid_lat[:, 0], 'longitude': grid_lon[0, :]},
        dims=('latitude', 'longitude'),
        name=metric,
    )


def plot_interpolated_map(ax, da, points, values, *, cmap, vmin, vmax):
    im = da.plot(ax=ax, cmap=cmap, vmin=vmin, vmax=vmax, add_colorbar=False, zorder=1)
    valid = np.isfinite(points).all(axis=1) & np.isfinite(values)
    ax.scatter(
        points[valid, 1], points[valid, 0], c=values[valid], cmap=im.cmap, norm=im.norm,
        edgecolors='#333333', linewidths=0.5, s=16, zorder=3,
    )
    caption = 'Долгота'
    if np.isfinite(da.values).any():
        caption += f'\n{INTERPOLATION_CAPTION}'
    elif valid.any():
        caption += '\nЗначения показаны в исходных точках'
    ax.set_xlabel(caption, fontsize=10)
    return im


def save_map_images(figure, png_path, tiff_path):
    figure.savefig(png_path, dpi=200)
    figure.savefig(tiff_path, dpi=300, format='tiff', pil_kwargs={'compression': 'tiff_lzw'})


class MapGeography:
    """Границы стран и степная маска для построения карт."""

    def __init__(self, base_dir):
        self.mask = None
        self._mask_error = 'степная маска недоступна'
        self.world_map = None
        self._load_geo_data(Path(base_dir))

    def _load_geo_data(self, base_dir):
        if not HAS_GEO:
            self._mask_error = 'недоступны GeoPandas, Shapely или rioxarray'
            return
        
        shapefile = base_dir / "maps_countries" / "ne_10m_admin_0_countries.shp"
        if not shapefile.exists(): 
            shapefile = base_dir / "maps" / "ne_10m_admin_0_countries.shp"
        
        eco_file = base_dir / "maps_ecoregions" / "Ecoregions2017.shp"
        if not eco_file.exists():
            eco_file = base_dir / "maps" / "Ecoregions2017.shp"

        try:
            if not shapefile.is_file():
                raise FileNotFoundError(f'не найден слой стран {shapefile}')
            self.world_map = gpd.read_file(shapefile).to_crs('EPSG:4326')
            if not eco_file.is_file():
                raise FileNotFoundError(f'не найден слой экорегионов {eco_file}')
            russia = self.world_map[self.world_map['NAME'].isin(['Russia', 'Russian Federation'])]
            eco = gpd.read_file(eco_file)
            biome_col = 'BIOME_NUM' if 'BIOME_NUM' in eco.columns else 'BIOME'
            steppes = eco.loc[eco[biome_col] == 8].to_crs(russia.crs)
            mask_gdf = gpd.overlay(steppes, russia, how='intersection')
            if mask_gdf.empty:
                raise ValueError('слои степей и границ России не дали общей геометрии')
            self.mask = mask_gdf.geometry
        except Exception as error:
            self._mask_error = str(error)

    def clip_map(self, da, filename):
        if self.mask is None:
            logger.warning('Карта %s пропущена. Не удалось подготовить степную маску: %s', filename, self._mask_error)
            return None
        try:
            da = da.rio.write_crs('EPSG:4326')
            return da.rio.clip(self.mask.apply(mapping), self.mask.crs, drop=False)
        except Exception as error:
            logger.warning('Карта %s пропущена. Ошибка обрезки по степной маске: %s', filename, error)
            return None


class BaseVisualizer:
    def __init__(self, base_dir, results_dir, subfolder_name, *, geography=None):
        self.base_dir = Path(base_dir)
        self.results_dir = Path(results_dir)
        self.work_dir = self.results_dir / subfolder_name
        self.csv_dir = self.work_dir / "csv_data"

        self.out_plots = self.work_dir / "plots"
        self.out_maps_nc = self.work_dir / "maps"
        self.out_maps_png = self.work_dir / "maps_png"
        self.out_maps_tiff = self.work_dir / "maps_tiff"

        for folder in (self.out_plots, self.out_maps_nc, self.out_maps_png, self.out_maps_tiff):
            folder.mkdir(parents=True, exist_ok=True)

        detail_print(f"[{subfolder_name}] Инициализация визуализатора...")
        self.geography = MapGeography(self.base_dir) if geography is None else geography

    @staticmethod
    def _read_map_csv(path, dataset, reader):
        try:
            rows = reader(path, dataset)
            missing = GRAPH_CSV_COLUMNS.difference(rows.columns)
            if missing:
                raise ValueError(f'отсутствуют обязательные столбцы: {", ".join(sorted(missing))}')
            return rows.assign(Date=pd.to_datetime(rows['Date']))
        except FileNotFoundError:
            logger.warning('CSV %s пропущен: файл не найден.', path)
        except (OSError, TypeError, ValueError) as error:
            logger.warning('CSV %s пропущен: %s', path, error)
        return None

    @staticmethod
    def _has_map_coordinates(rows, path):
        missing = {'Latitude', 'Longitude'}.difference(rows.columns)
        if missing:
            logger.warning('Карты по CSV %s пропущены: отсутствуют столбцы %s.', path, ', '.join(sorted(missing)))
        return not missing

    def _calculate_metrics(self, df, target_var):
        station_columns = ['WMO', 'Latitude', 'Longitude']
        located = np.isfinite(df[['Latitude', 'Longitude']]).all(axis=1)
        metrics = []
        for station, group in df.loc[located].groupby(station_columns):
            pairs = paired_predictions(group)
            count = len(pairs)
            fact, forecast = pairs['Fact'], pairs['Forecast']
            correlation = pearson_correlation(fact, forecast)

            threshold = 3.0 if target_var == 'DTR' else np.maximum(5.0, 0.2 * fact)
            accuracy = (forecast.sub(fact).abs() <= threshold).mean() * 100
            metrics.append((*station, count, correlation, accuracy))

        return pd.DataFrame(metrics, columns=[*station_columns, 'N_Pairs', 'Correlation', 'Accuracy'])

    @staticmethod
    def _annotate_pair_counts(ax, metrics_df, incomplete):
        ax.apply_aspect()
        renderer = ax.figure.canvas.get_renderer()
        pixels_per_point = renderer.points_to_pixels(1)
        station_x, station_y = ax.transData.transform(metrics_df[['Longitude', 'Latitude']]).T
        offsets = sorted(product(range(-48, 49, 4), repeat=2), key=lambda offset: offset[0] ** 2 + offset[1] ** 2)
        used_boxes = []

        for station in metrics_df.loc[incomplete].itertuples(index=False):
            label = ax.annotate(
                str(station.N_Pairs), (station.Longitude, station.Latitude),
                textcoords='offset points', xytext=(0, 0), ha='center', va='center', fontsize=7, zorder=5,
                path_effects=[patheffects.withStroke(linewidth=1.6, foreground='white')],
                arrowprops={'arrowstyle': '-', 'color': '#333333', 'linewidth': 0.5, 'shrinkB': 3},
            )
            label.update_positions(renderer)
            center_box = Text.get_window_extent(label, renderer).padded(1.5 * pixels_per_point)
            chosen = None
            # Выбираем ближайшее свободное место, учитывая маркеры и уже размещённые подписи.
            for dx, dy in offsets:
                box = center_box.translated(dx * pixels_per_point, dy * pixels_per_point)
                if any(box.overlaps(used) for used in used_boxes):
                    continue
                if chosen is None:
                    chosen = (dx, dy), box
                marker_box = box.padded(3 * pixels_per_point)
                covers_marker = np.any(
                    (marker_box.xmin < station_x) & (station_x < marker_box.xmax)
                    & (marker_box.ymin < station_y) & (station_y < marker_box.ymax)
                )
                if not covers_marker:
                    chosen = (dx, dy), box
                    break
            offset, box = chosen if chosen is not None else ((0, 0), center_box)
            label.set_position(offset)
            label.arrow_patch.set_visible(max(map(abs, offset)) > 8)
            used_boxes.append(box)

    def _save_map_netcdf_and_png(
        self, metrics_df, metric_name, filename_base, dataset, var, model, extra_info="", *, seasonal=False,
    ):
        if metrics_df.empty:
            return

        lat_min, lat_max = metrics_df['Latitude'].min() - 0.5, metrics_df['Latitude'].max() + 0.5
        lon_min, lon_max = metrics_df['Longitude'].min() - 0.5, metrics_df['Longitude'].max() + 0.5
        grid_lat, grid_lon = np.mgrid[lat_min:lat_max:MAP_GRID_STEP, lon_min:lon_max:MAP_GRID_STEP]
        has_estimate = np.isfinite(metrics_df[metric_name])
        is_pearson = metric_name == 'Correlation'
        min_pairs = MIN_PEARSON_PAIRS if is_pearson else 1
        eligible = has_estimate & metrics_df['N_Pairs'].ge(min_pairs)
        scored = metrics_df.loc[eligible]
        few_pairs = metrics_df.loc[has_estimate & ~eligible]
        unscored = metrics_df.loc[~has_estimate]
        incomplete = metrics_df['N_Pairs'].lt(MONTHS_IN_SEASON)

        if is_pearson:
            cmap, vmin, vmax = 'coolwarm', -1, 1
        elif metric_name == 'Accuracy':
            cmap, vmin, vmax = 'RdYlGn', 0, 100
        else:
            cmap, vmin, vmax = 'viridis', None, None
        fig = None
        try:
            da = interpolate_forecast_map(scored, metric_name, grid_lat, grid_lon)
            if vmin is not None:
                da = da.clip(min=vmin, max=vmax)
            da = self.geography.clip_map(da, filename_base)
            if da is None:
                return
            da.attrs.update(
                interpolation='linear',
                grid_step_degrees=MAP_GRID_STEP,
                max_triangle_edge_km=MAX_FORECAST_TRIANGLE_EDGE_KM,
                min_pairs_for_interpolation=min_pairs,
            )
            map_data = da.to_dataset().assign_coords(
                station_id=('station', metrics_df['WMO'].to_numpy(dtype=str)),
                station_latitude=('station', metrics_df['Latitude'].to_numpy()),
                station_longitude=('station', metrics_df['Longitude'].to_numpy()),
            )
            map_data['station_value'] = ('station', metrics_df[metric_name].to_numpy())
            map_data['N_Pairs'] = ('station', metrics_df['N_Pairs'].to_numpy())
            map_data['station_interpolation_eligible'] = ('station', eligible.to_numpy(dtype='int8'))
            map_data.to_netcdf(self.out_maps_nc / f'{filename_base}.nc')

            fig = plt.figure(figsize=(16, 5.2))
            columns = fig.add_gridspec(
                1, 2, width_ratios=(4.5, 1.3), left=0.055, right=0.985, top=0.81, bottom=0.10, wspace=0.12,
            )
            ax = fig.add_subplot(columns[0])
            panel = fig.add_subplot(columns[1])
            panel.set_axis_off()

            world_map = self.geography.world_map
            if world_map is not None:
                world_map.plot(ax=ax, color='#e0e0e0', edgecolor='white', linewidth=0.2, zorder=0)
            has_fill = np.isfinite(da.values).any()
            if has_fill:
                im = da.plot(ax=ax, cmap=cmap, vmin=vmin, vmax=vmax, add_colorbar=False, zorder=1)
            else:
                im = ScalarMappable(norm=Normalize(vmin=vmin, vmax=vmax), cmap=cmap)
            handles = []
            if not scored.empty:
                ax.scatter(
                    scored['Longitude'], scored['Latitude'], c=scored[metric_name], cmap=im.cmap, norm=im.norm,
                    edgecolors='#333333', linewidths=0.5, s=16, zorder=3,
                )
                handles.append(Line2D(
                    [], [], linestyle='none', marker='o', markerfacecolor='#4475a5',
                    markeredgecolor='#333333', markeredgewidth=0.5, markersize=4, label='Оценка на станции',
                ))
            if not few_pairs.empty:
                handles.append(ax.scatter(
                    few_pairs['Longitude'], few_pairs['Latitude'], facecolors='none', edgecolors='#333333',
                    linewidths=0.9, s=20, label='Две пары, r = ±1', zorder=4,
                ))
            if not unscored.empty:
                handles.append(ax.scatter(
                    unscored['Longitude'], unscored['Latitude'], color='#595959', marker='X',
                    edgecolors='white', linewidths=0.5, s=26, label='Нет оценки', zorder=4,
                ))

            ax.grid(True, linestyle=':', alpha=0.4, color='black', linewidth=0.8, zorder=2)
            ax.set(xlabel='Долгота', ylabel='Широта',
                   xlim=(lon_min - 8, lon_max + 8), ylim=(lat_min - 5, lat_max + 5), anchor='C')
            ax.set_title(
                f'{RU_TITLES.get(metric_name, metric_name)}\n'
                f'{RU_TITLES.get(model, model)} | {RU_TITLES.get(var, var)}\n'
                f'{RU_TITLES.get(dataset, dataset)} {extra_info}',
                fontsize=11, linespacing=1.35, pad=9,
            )

            cax = panel.inset_axes([0.04, 0.80, 0.83, 0.04])
            scale_title = 'Коэффициент Пирсона r' if is_pearson else 'Оправдываемость, %'
            cax.set_title(scale_title, loc='left', fontsize=10, pad=8)
            ticks = [-1, -0.5, 0, 0.5, 1] if is_pearson else [0, 25, 50, 75, 100]
            fig.colorbar(im, cax=cax, orientation='horizontal', ticks=ticks).ax.tick_params(labelsize=9)
            panel.legend(handles=handles, loc='upper left', bbox_to_anchor=(0, 0.68), frameon=False, fontsize=10)

            counts = metrics_df['N_Pairs']
            count_range = f'{counts.min()}–{counts.max()}' if counts.min() != counts.max() else str(counts.min())
            notes = [f'Пар на станцию: {count_range}']
            if seasonal and incomplete.any():
                self._annotate_pair_counts(ax, metrics_df, incomplete)
                notes.append('Число у точки — пары')
            if has_fill:
                notes.extend([
                    'Линейная заливка в степной зоне',
                    f'Рёбра треугольников до {MAX_FORECAST_TRIANGLE_EDGE_KM} км',
                    f"Шаг сетки {str(MAP_GRID_STEP).replace('.', ',')}°",
                ])
            else:
                notes.append('Показаны только точки')
            if is_pearson:
                notes.append(f'Для заливки r нужно от {MIN_PEARSON_PAIRS} пар')
            panel.text(0.04, 0.48 - 0.038 * len(handles), '\n'.join(notes),
                       va='top', fontsize=9, linespacing=1.6)

            metric_folder = {'Correlation': 'correlation', 'Accuracy': 'accuracy'}[metric_name]
            png_dir = self.out_maps_png / metric_folder
            tiff_dir = self.out_maps_tiff / metric_folder
            png_dir.mkdir(parents=True, exist_ok=True)
            tiff_dir.mkdir(parents=True, exist_ok=True)
            save_map_images(
                fig, png_dir / f"{filename_base}.png", tiff_dir / f"{filename_base}.tif",
            )
            
        except Exception:
            logger.exception('Не удалось сохранить карту %s', filename_base)
        finally:
            if fig is not None:
                plt.close(fig)

    def _plot_full_graph(self, df, dataset, var, year_info, filename, *, evaluation_period=None):
        models = df['Model'].dropna().unique()
        dates = pd.date_range(df['Date'].min(), df['Date'].max(), freq='MS')
        monthly = regional_forecast_summary(df, models).reindex(dates)

        plt.figure(figsize=(12, 6))

        plt.plot(dates, monthly['Fact'], label=RU_TITLES['Fact'], color='black', linewidth=3, marker='o')
        for model in models:
            plt.plot(
                dates, monthly[model], label=RU_TITLES.get(model, model),
                linestyle='--', linewidth=2, color=MODEL_COLORS.get(model),
            )
        
        ru_var = RU_TITLES.get(var, var)
        ru_dataset = RU_TITLES.get(dataset, dataset)
        title = f"Прогноз: {ru_var}\n{ru_dataset} ({year_info})"
        if evaluation_period is not None:
            paired_dates = monthly.index[monthly['N_Stations'].fillna(0).gt(0)]
            title += '\n' + format_validation_coverage(paired_dates, evaluation_period)
            plt.xlim([pd.Timestamp(month) for month in evaluation_period])
        plt.title(title, fontsize=14)
        plt.ylabel(f"Значение ({'°C' if var=='DTR' else 'мм'})")
        plt.legend()
        plt.grid(True, alpha=0.5)
        plt.savefig(self.out_plots / f"{filename}.png", dpi=150)
        plt.close()

# Классы-наследники
class StandardForecastVisualizer(BaseVisualizer):
    def __init__(self, base_dir, results_dir, *, geography=None):
        super().__init__(base_dir, results_dir, "standard_forecast", geography=geography)

    def _plot_season_maps(self, rows, dataset, var, season, period, title):
        for model, forecasts in rows.groupby('Model', sort=False):
            progress_extra(model)
            metrics = self._calculate_metrics(forecasts, var)
            for metric in ('Correlation', 'Accuracy'):
                filename = f"{dataset}_{var}_{model}_{period}_{season}_{metric}"
                self._save_map_netcdf_and_png(
                    metrics, metric, filename, dataset, var, model, title, seasonal=True,
                )

    def _plot_winter(self, year_rows, dataset, var, year):
        previous_year = year - 1
        monthly_file = self.csv_dir / forecast_filename(dataset, var, previous_year, month=12)
        annual_file = self.csv_dir / forecast_filename(dataset, var, previous_year)
        december_file = monthly_file if monthly_file.is_file() else annual_file
        if not december_file.is_file():
            logger.warning('Нет CSV за декабрь %s (%s или %s), зима пропущена.', previous_year, monthly_file, annual_file)
            return

        previous_rows = self._read_map_csv(december_file, dataset, read_prediction_csv)
        if previous_rows is None:
            return
        winter_months = pd.period_range(f'{previous_year}-12', periods=3, freq='M')
        december_rows = previous_rows.loc[previous_rows['Date'].dt.to_period('M').eq(winter_months[0])]
        jan_feb_rows = year_rows.loc[year_rows['Date'].dt.to_period('M').isin(winter_months[1:])]
        winter = pd.concat([december_rows, jan_feb_rows], ignore_index=True)

        months_by_model = winter['Date'].dt.to_period('M').groupby(winter['Model']).nunique()
        complete_models = months_by_model.index[months_by_model.eq(len(winter_months))]
        year_models = pd.Index(year_rows['Model'].dropna().unique())
        for model in year_models.difference(complete_models, sort=False):
            logger.warning('%s / %s / %s: неполный набор зимних месяцев, зима пропущена.', dataset, var, model)
        winter = winter.loc[winter['Model'].isin(complete_models)]
        if winter.empty:
            return

        period = f'{previous_year}-{year}'
        title = f'Зима {previous_year}/{year % 100:02d} (декабрь {previous_year} — февраль {year})'
        self._plot_full_graph(winter, dataset, var, title, f'Graph_{dataset}_{var}_{period}_Winter')
        if self._has_map_coordinates(previous_rows, december_file):
            self._plot_season_maps(winter, dataset, var, 'Winter', period, f'\n{title}')

    def run(self, year=ANALYSIS_YEAR):
        detail_print("\n--- [Viz] Стандартный Прогноз (Сезонные карты) ---")
        seasons = {'Spring': [3, 4, 5], 'Summer': [6, 7, 8], 'Autumn': [9, 10, 11]}

        for dataset, var in product(DATASETS, TARGETS):
            with progress_job(f'{dataset} · {var} · сезоны', 4, 'сезонов'):
                path = self.csv_dir / forecast_filename(dataset, var, year)
                df = self._read_map_csv(path, dataset, read_prediction_csv)
                if df is None:
                    continue
                try:
                    df = df.loc[df['Date'].dt.year.eq(year)]
                    if df.empty:
                        logger.warning('CSV %s пропущен: нет строк за %s год.', path, year)
                        continue
                    detail_print(f"  Обработка: {path.name}...")
                    self._plot_full_graph(df, dataset, var, year, f"Graph_{dataset}_{var}_{year}")
                    if not self._has_map_coordinates(df, path):
                        continue

                    for index, (season, months) in enumerate(seasons.items()):
                        progress_update(index, RU_TITLES[season])
                        season_rows = df.loc[df['Date'].dt.month.isin(months)]
                        title = f"({RU_TITLES[season]} {year})"
                        self._plot_season_maps(season_rows, dataset, var, season, year, title)
                    progress_update(len(seasons), RU_TITLES["Winter"])
                    self._plot_winter(df, dataset, var, year)
                    progress_update(len(seasons) + 1)
                except Exception:
                    logger.exception('Ошибка построения графиков и карт по CSV %s', path)


class ValidationVisualizer(BaseVisualizer):
    def __init__(self, base_dir, results_dir, *, geography=None):
        super().__init__(base_dir, results_dir, "validation_results", geography=geography)

    def run(self, start_year=VALIDATION_START_YEAR, end_year=VALIDATION_END_YEAR, *,
            end_year_by_dataset=None, validation=None):
        detail_print("\n--- [Viz] Прямой прогноз на 12 месяцев (Карты за весь период оценки) ---")
        if validation is None:
            validation = ValidationResults(
                self.results_dir, start_year=start_year, end_year=end_year, end_year_by_dataset=end_year_by_dataset,
            )
        for dataset, var in product(DATASETS, TARGETS):
            with progress_job(f'{dataset} · {var} · валидация', 0, 'моделей'):
                period = validation.period(dataset)
                if period is None:
                    continue
                first_year, final_year = period
                path = validation.path(dataset, var)
                years_range = f'{first_year}-{final_year}'
                df = self._read_map_csv(path, dataset, validation.read)
                if df is None:
                    continue
                try:
                    df = df.loc[df['Date'].dt.year.between(first_year, final_year)]
                    if df.empty:
                        logger.warning('CSV %s пропущен: нет строк за период %s.', path, years_range)
                        continue
                    detail_print(f"  Обработка: {path.name}...")
                    self._plot_full_graph(
                        df, dataset, var, 'Прямой прогноз на 12 мес.', f"ValidGraph_{dataset}_{var}",
                        evaluation_period=validation.evaluation_period,
                    )
                    if not self._has_map_coordinates(df, path):
                        continue

                    located = df.dropna(subset=['WMO'])
                    located = located.loc[np.isfinite(located[['Latitude', 'Longitude']]).all(axis=1)]
                    models = df['Model'].unique()
                    for index, model in enumerate(models):
                        progress_update(index, model, total=len(models), units='моделей')
                        df_mod = df[df['Model'] == model]
                        metrics = self._calculate_metrics(df_mod, var)
                        dates = paired_predictions(located.loc[located['Model'].eq(model)])['Date']
                        coverage = format_validation_coverage(dates, validation.evaluation_period)
                        for met in ['Correlation', 'Accuracy']:
                            fname = f"ValidMap_{dataset}_{var}_{model}_{met}"
                            self._save_map_netcdf_and_png(metrics, met, fname, dataset, var, model, f'\n{coverage}')
                        progress_update(index + 1)
                except Exception:
                    logger.exception('Ошибка построения графиков и карт по CSV %s', path)


def render_forecast_outputs(base_dir, results_dir, *, year=ANALYSIS_YEAR, geography=None, validation=None):
    if geography is None:
        geography = MapGeography(base_dir)
    forecast = StandardForecastVisualizer(base_dir, results_dir, geography=geography)
    forecast.run(year=year)
    validator = ValidationVisualizer(base_dir, results_dir, geography=geography)
    validator.run(validation=validation)
