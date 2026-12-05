# -*- coding: utf-8 -*-
"""
Модуль сбора данных (ETL).
Версия: 2.6 (Fix: Гарантированное заполнение WMO ID)

ИЗМЕНЕНИЯ:
- Изменен способ создания DataFrame: теперь используется словарь (dict).
  Это гарантирует, что ID станции (WMO) пропишется в КАЖДОЙ строке
  и не потеряется при сохранении.
"""
import logging
import sys
import time
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = 'modules'

from .run_progress import detail_print, progress_update

logger = logging.getLogger(__name__)

SOURCE_FLAGS = ['tmin_flag', 'tavg_flag', 'tmax_flag', 'prcp_flag']


MAX_DTR_MISSING_DAYS = 5
MAX_DTR_MISSING_RUN = 3


def meteo_input_files(base_dir):
    meteo_dir = base_dir / 'meteo_ru'
    return meteo_dir / 'all_steppe_data.txt', meteo_dir / 'stations_coords.txt'


def load_monthly_meteo(data_path, coords_path):
    """Читает суточные данные METEO_RU и агрегирует их по станции и месяцу."""
    columns = ['WMO', 'Year', 'Month', 'Day', 'Quality', 'Tmin', 'Tavg', 'Tmax', 'Precip']
    daily = pd.read_csv(data_path, sep=r'\s+', names=columns, na_values=[-999.9])
    calendar_columns = ['Year', 'Month', 'Day']
    dates = pd.to_datetime(daily[calendar_columns])
    if dates.isna().any() or daily.duplicated(['WMO', *calendar_columns]).any():
        raise ValueError('В суточных данных METEO_RU нужны уникальные даты для каждой станции')
    daily['DaysInMonth'] = dates.dt.days_in_month
    daily['DTR'] = daily['Tmax'] - daily['Tmin']

    coords = pd.read_csv(coords_path, sep=r'\s+')
    daily['Latitude'] = daily['WMO'].map(dict(zip(coords['WMO'], coords['Lat'])))
    daily['Longitude'] = daily['WMO'].map(dict(zip(coords['WMO'], coords['Lon'])))

    month_keys = ['WMO', 'Year', 'Month', 'Latitude', 'Longitude']
    monthly = daily.groupby(month_keys).agg(
        DTR=('DTR', 'mean'),
        Precip=('Precip', 'sum'),
        DTRDays=('DTR', 'count'),
        PrecipDays=('Precip', 'count'),
        DaysInMonth=('DaysInMonth', 'first'),
    )
    days_in_month = monthly['DaysInMonth']
    monthly['Precip'] = monthly['Precip'].where(monthly['PrecipDays'].eq(days_in_month))

    available_dtr = daily.loc[daily['DTR'].notna(), [*month_keys, 'Day']].sort_values(
        [*month_keys, 'Day']
    )
    # Разрыв перед первым известным днём считается от начала календарного месяца.
    day_steps = available_dtr.groupby(month_keys, sort=False)['Day'].diff()
    available_dtr['GapBefore'] = day_steps.fillna(available_dtr['Day']) - 1
    gaps = available_dtr.groupby(month_keys, sort=False).agg(
        MaxGapBefore=('GapBefore', 'max'), LastDay=('Day', 'max')
    ).reindex(monthly.index)
    dtr_complete = (
        (days_in_month - monthly['DTRDays']).le(MAX_DTR_MISSING_DAYS)
        & gaps['MaxGapBefore'].le(MAX_DTR_MISSING_RUN)
        & (days_in_month - gaps['LastDay']).le(MAX_DTR_MISSING_RUN)
    )
    monthly['DTR'] = monthly['DTR'].where(dtr_complete)
    return monthly[['DTR', 'Precip']].reset_index()


def summarize_daily_sources(daily):
    """Считает происхождение доступных суточных значений по годам."""
    temperatures = daily[['Tmin', 'Tmax']]
    has_dtr = (temperatures.notna() & temperatures.ne(-999.9)).all(axis=1)
    indicators = [
        ('DTR', has_dtr, ['tmin_flag', 'tmax_flag']),
        ('Precip', daily['Precip'].notna(), ['prcp_flag']),
    ]

    summaries = []
    for variable, available, columns in indicators:
        flags = daily[columns].astype('string')
        modeled = available & flags.apply(
            lambda flag: flag.str.contains('G', regex=False, na=False)
        ).any(axis=1)
        observed = available & flags.apply(
            lambda flag: flag.str.fullmatch('[A-F]+', na=False)
        ).all(axis=1)
        counts = pd.DataFrame({
            'Year': daily['Year'],
            'Available': available,
            'Observed': observed,
            'Modeled': modeled,
            'Unknown': available & ~(modeled | observed),
        }).groupby('Year', as_index=False).sum()
        counts.insert(1, 'Variable', variable)
        counts['ModeledSharePct'] = 100 * counts['Modeled'] / counts['Available']
        summaries.append(counts)
    return pd.concat(summaries, ignore_index=True).sort_values(['Year', 'Variable'])


class SteppeClimateLoader:
    def __init__(self, base_dir):
        self.base_dir = Path(base_dir)
        
        # --- НАСТРОЙКИ ПУТЕЙ ---
        self.path_eco = self.base_dir / "maps_ecoregions" / "Ecoregions2017.shp"
        if not self.path_eco.exists():
            self.path_eco = self.base_dir / "maps" / "Ecoregions2017.shp"

        self.path_countries = self.base_dir / "maps_countries" / "ne_10m_admin_0_countries.shp"
        if not self.path_countries.exists():
             self.path_countries = self.base_dir / "maps" / "ne_10m_admin_0_countries.shp"
             
        self.file_data, self.file_coords = meteo_input_files(self.base_dir)
        self.out_dir = self.file_data.parent
        self.out_dir.mkdir(parents=True, exist_ok=True)
        
        self.file_sources = self.out_dir / "daily_sources.csv"
        self.file_source_summary = self.out_dir / "daily_source_summary.csv"
        self.file_map_png = self.out_dir / "stations_final_map.png"
        self.file_map_tiff = self.out_dir / "stations_final_map.tif"

        self.start = datetime(1960, 1, 1)
        self.end = datetime(2024, 12, 31)

        self.steppe_mask = None
        self.target_stations = None
        self.final_data = pd.DataFrame()
        self.final_meta = pd.DataFrame()

    def step_1_create_mask(self):
        print("\n[ШАГ 1] Гео-анализ: Создание маски степей...")
        
        for path in (self.path_eco, self.path_countries):
            if not path.is_file():
                raise FileNotFoundError(f'Не найден ГИС-слой: {path}')

        import geopandas as gpd

        print("  - Загрузка карт...")
        eco_gdf = gpd.read_file(self.path_eco)
        countries = gpd.read_file(self.path_countries)
        
        biome_col = 'BIOME_NUM' if 'BIOME_NUM' in eco_gdf.columns else 'BIOME'
        steppes = eco_gdf[eco_gdf[biome_col] == 8]
        russia = countries[countries['NAME'] == 'Russia']
        
        print("  - Обрезка степей по границам РФ...")
        if steppes.crs != russia.crs:
            steppes = steppes.to_crs(russia.crs)
            
        self.steppe_mask = gpd.overlay(steppes, russia, how='intersection')
        print("  -> Маска готова.")

    def step_2_find_stations(self):
        import geopandas as gpd
        from meteostat import Stations
        from shapely.geometry import Point

        print("\n[ШАГ 2] Поиск метеостанций...")
        stations = Stations()
        stations = stations.region('RU')
        stations = stations.inventory('daily', (pd.to_datetime('1980-01-01'), pd.to_datetime('2010-01-01')))
        df_stations = stations.fetch()
        
        geometry = [Point(xy) for xy in zip(df_stations['longitude'], df_stations['latitude'])]
        gdf_stations = gpd.GeoDataFrame(df_stations, geometry=geometry, crs=self.steppe_mask.crs)
        
        print("  - Фильтрация станций по маске степей...")
        stations_in_steppe = gpd.sjoin(gdf_stations, self.steppe_mask, how="inner", predicate="intersects")
        
        stations_in_steppe = stations_in_steppe[~stations_in_steppe.index.duplicated(keep='first')]
        self.target_stations = stations_in_steppe[stations_in_steppe.index.str.len() == 5]
        
        print(f"  -> Найдено {len(self.target_stations)} станций в целевой зоне.")

    def step_3_download_data(self):
        from meteostat import Daily

        print("\n[ШАГ 3] Скачивание и обработка данных...")
        
        all_dfs = []
        valid_meta = []
        
        total = len(self.target_stations)
        count = 0
        MAX_RETRIES = 3
        
        for wmo_id, row in self.target_stations.iterrows():
            count += 1
            progress_update(count - 1, f"{row['name']} ({wmo_id})", total=total, units='станций')
            detail_print(f"  [{count}/{total}] {row['name']} ({wmo_id})...", end=" ", flush=True)
            
            df = pd.DataFrame()
            download_success = False

            for attempt in range(MAX_RETRIES):
                try:
                    data = Daily(wmo_id, self.start, self.end, model=True, flags=True)
                    df = data.fetch()
                    download_success = True
                    break 
                except Exception as error:
                    if attempt < MAX_RETRIES - 1:
                        time.sleep(1)
                    else:
                        logger.warning('METEO_RU, станция %s: сбой скачивания после %s попыток: %s',
                                       wmo_id, MAX_RETRIES, error)
            
            if not download_success:
                detail_print(" -> ПРОПУСК")
                continue

            try:
                if df.empty or len(df) < 3650:
                    detail_print("Мало данных -> Skip")
                    continue
                
                has_dtr = df['tmin'].notna() & df['tmax'].notna()
                usable_days = df['tavg'].notna() | df['prcp'].notna() | has_dtr
                df = df.loc[usable_days].reset_index()
                
                # ===> ИСПРАВЛЕНИЕ: Создаем через словарь <===
                # Это гарантирует, что WMO растянется на все строки
                data_dict = {
                    'WMO': int(wmo_id),
                    'Year': df['time'].dt.year,
                    'Month': df['time'].dt.month,
                    'Day': df['time'].dt.day,
                    'Quality': 0,
                    'Tmin': df['tmin'].fillna(-999.9),
                    'Tavg': df['tavg'].fillna(-999.9),
                    'Tmax': df['tmax'].fillna(-999.9),
                    'Precip': df['prcp'],
                    **{flag: df[flag] for flag in SOURCE_FLAGS},
                }
                
                clean = pd.DataFrame(data_dict)
                
                # Округление
                cols_round = ['Tmin', 'Tavg', 'Tmax', 'Precip']
                clean[cols_round] = clean[cols_round].round(1)
                
                # Типы данных (для надежности)
                clean = clean.astype({'WMO': int, 'Year': int, 'Month': int, 'Day': int, 'Quality': int})

                if not clean.empty:
                    all_dfs.append(clean)
                    valid_meta.append({
                        'WMO': int(wmo_id),
                        'Name': row['name'],
                        'Lat': round(row['latitude'], 4),
                        'Lon': round(row['longitude'], 4)
                    })
                    detail_print("ОК")
                else:
                    detail_print("Пусто после очистки -> Skip")

            except Exception as error:
                logger.warning('METEO_RU, станция %s: ошибка обработки, станция пропущена: %s', wmo_id, error)
                
        progress_update(total, total=total, units='станций')
        self.final_data = pd.concat(all_dfs, ignore_index=True) if all_dfs else pd.DataFrame()
        self.final_meta = pd.DataFrame(valid_meta)

    def step_4_save(self):
        print("\n[ШАГ 4] Сохранение...")
        
        if self.final_data.empty:
            raise ValueError('Нет данных для сохранения.')

        date_columns = ['Year', 'Month', 'Day']
        keys = ['WMO', *date_columns]
        cols_order = [*keys, 'Quality', 'Tmin', 'Tavg', 'Tmax', 'Precip']
        self.final_data = self.final_data.sort_values(keys)
        if self.final_data.duplicated(keys).any():
            raise ValueError('Для выгрузки нужны уникальные суточные строки по станции и дате')

        sources = self.final_data[['WMO', *SOURCE_FLAGS]].copy()
        sources.insert(1, 'Date', pd.to_datetime(self.final_data[date_columns]))
        summary = summarize_daily_sources(self.final_data)
        with TemporaryDirectory(dir=self.out_dir) as scratch:
            staging = Path(scratch)
            self.final_data[cols_order].to_csv(
                staging / self.file_data.name, sep=' ', index=False, header=False, na_rep='-999.9'
            )
            self.final_meta.to_csv(staging / self.file_coords.name, sep=' ', index=False)
            sources.to_csv(staging / self.file_sources.name, index=False, date_format='%Y-%m-%d')
            summary.to_csv(staging / self.file_source_summary.name, index=False)

            # Старая сводка и флаги относятся к предыдущему TXT.
            self.file_source_summary.unlink(missing_ok=True)
            self.file_sources.unlink(missing_ok=True)
            for path in (self.file_data, self.file_coords, self.file_sources, self.file_source_summary):
                (staging / path.name).replace(path)
        
        # ПРОВЕРКА: Выводим первые 5 строк в консоль, чтобы ты увидел, что WMO на месте
        detail_print("\n--- ПРОВЕРКА (Первые 5 строк) ---")
        detail_print(self.final_data.head()[cols_order].to_string(index=False, header=False))
        detail_print("---------------------------------\n")
        
        print(f"  -> Данные сохранены: {self.file_data}")
        print(f"  -> Координаты сохранены: {self.file_coords}")
        print(f"  -> Флаги источников: {self.file_sources}")
        print(f"  -> Годовая сводка источников: {self.file_source_summary}")
        totals = summary.groupby('Variable')[['Modeled', 'Available', 'Unknown']].sum()
        for variable, row in totals.iterrows():
            if row.Available:
                share = 100 * row.Modeled / row.Available
                print(f"  -> {variable}: по флагу G {row.Modeled}/{row.Available} ({share:.2f}%), "
                      f"источник неизвестен для {row.Unknown}")
        print(f"  -> Всего записей: {len(self.final_data)}")
        print(f"  -> Всего станций: {len(self.final_meta)}")

    def step_5_visualize(self):
        print("\n[ШАГ 5] Генерация карты с РЕАЛЬНЫМ рельефом (ETOPO1)...")
        if self.final_meta.empty: return

        import geopandas as gpd
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        try:
            import rioxarray  # Регистрирует accessor .rio.
            from matplotlib.colors import LightSource, LinearSegmentedColormap
            HAS_RASTER = True
        except ImportError as error:
            HAS_RASTER = False
            logger.warning('Карта станций METEO_RU будет построена без рельефа: %s', error)

        # Путь к ETOPO1
        relief_path = self.base_dir / "maps_relief" / "ETOPO1_Ice_g_geotiff.tif"
        
        gdf_final = gpd.GeoDataFrame(
            self.final_meta, 
            geometry=gpd.points_from_xy(self.final_meta.Lon, self.final_meta.Lat),
            crs="EPSG:4326"
        )

        fig, ax = plt.subplots(figsize=(20, 8))

        # 1. РЕЛЬЕФ (ETOPO1)
        if HAS_RASTER and relief_path.exists():
            try:
                print("  - Загрузка и обработка ETOPO1...")
                # Открываем
                rds = rioxarray.open_rasterio(relief_path, chunks=True, masked=True)
                rds.rio.write_crs("EPSG:4326", inplace=True)
                
                # Обрезаем СРАЗУ по bounding box
                minx, miny, maxx, maxy = self.steppe_mask.total_bounds
                rds_small = rds.rio.clip_box(minx=minx-5, miny=miny-5, maxx=maxx+5, maxy=maxy+5)
                
                # Теперь обрезаем точно по маске степей
                rds_clipped = rds_small.rio.clip(self.steppe_mask.geometry, self.steppe_mask.crs, drop=True)
                
                # Превращаем в numpy массив высот
                elev = rds_clipped.isel(band=0).values
                
                # --- ИСПРАВЛЕНИЕ: СВЕТЛАЯ "СТЕПНАЯ" ПАЛИТРА ---
                # Цвета: Светло-зеленый -> Пшеничный -> Песочный -> Коричневый -> Белый
                # Это сделает карту намного светлее и читаемее.
                colors = [
                    "#A8D08D",  # Светлый травяной (вместо темно-зеленого)
                    "#D8E6AD",  # Бледно-салатовый
                    "#F5F5DC",  # Бежевый (Beige)
                    "#EEDC82",  # Пшеничный/Песочный
                    "#D2B48C",  # Загар (Tan)
                    "#8D6E63",  # Светло-коричневый (Горы)
                    "#FFFFFF"   # Снег (Вершины)
                ]
                
                # Создаем карту цветов
                cmap_land = LinearSegmentedColormap.from_list("steppe_nature", colors)

                # --- 3D ЭФФЕКТ ---
                ls = LightSource(azdeg=315, altdeg=45)
                
                # Настраиваем диапазоны высот
                vmin, vmax = -50, 3500 
                
                # Заменяем NaN на 0 временно
                elev_filled = np.nan_to_num(elev, nan=vmin)
                
                # Создаем затененное изображение
                rgb = ls.shade(elev_filled, cmap=cmap_land, vmin=vmin, vmax=vmax, vert_exag=100, blend_mode='soft')
                
                # Если shade вернул RGBA, отрезаем альфу
                if rgb.ndim == 3 and rgb.shape[2] == 4:
                    rgb = rgb[:, :, :3]
                
                # Маска прозрачности (где нет данных)
                mask = np.isnan(elev)
                alpha = np.where(mask, 0, 1) # 0 - прозрачно
                
                # Собираем итоговый RGBA
                rgba = np.dstack((rgb, alpha))
                
                # Рисуем
                extent = [
                    rds_clipped.x.min().item(), rds_clipped.x.max().item(),
                    rds_clipped.y.min().item(), rds_clipped.y.max().item()
                ]
                
                ax.imshow(rgba, extent=extent, zorder=1)
                
                # === ЛЕГЕНДА ===
                sm = plt.cm.ScalarMappable(cmap=cmap_land, norm=plt.Normalize(vmin=0, vmax=vmax))
                sm.set_array([])
                cbar = plt.colorbar(sm, ax=ax, fraction=0.015, pad=0.02)
                cbar.set_label('Высота над уровнем моря, м', fontsize=12)
                
            except Exception as error:
                logger.warning('Карта станций METEO_RU будет построена без рельефа %s: %s', relief_path, error)
                self.steppe_mask.plot(ax=ax, color='wheat', alpha=0.5, zorder=1) # wheat светлее orange
        else:
            if not relief_path.exists():
                logger.warning('Файл рельефа ETOPO1 не найден: %s', relief_path)
            self.steppe_mask.plot(ax=ax, color='wheat', alpha=0.5, zorder=1)

        # 3. ГРАНИЦЫ СТЕПЕЙ (Коричневый контур)
        self.steppe_mask.plot(ax=ax, color='none', edgecolor='#8B4513', linewidth=0.6, zorder=2)
        
        # 4. СТАНЦИИ
        # ИСПРАВЛЕНИЕ: Добавляем edgecolor='white', чтобы черные точки были видны на любом фоне
        gdf_final.plot(
            ax=ax, 
            color='black',       # Сами точки черные
            edgecolor='white',   # Белая обводка для контраста
            linewidth=0.8,       # Толщина обводки
            markersize=25,       # Чуть крупнее
            label='Метеостанции', 
            zorder=3
        )

        minx, miny, maxx, maxy = self.steppe_mask.total_bounds
        ax.set_xlim(minx - 2, maxx + 2)
        ax.set_ylim(miny - 1, maxy + 1)

        plt.title(f"Итоговый набор данных: {len(gdf_final)} станций (1960-2024)", fontsize=20, fontweight='bold')
        plt.xlabel("Долгота", fontsize=12)
        plt.ylabel("Широта", fontsize=12)
        plt.legend(loc='upper right', fontsize=12)
        
        ax.grid(True, linestyle=':', alpha=0.4, color='black')

        # Сохраняем PNG (для быстрого просмотра)
        plt.savefig(self.file_map_png, dpi=300, bbox_inches='tight')
        
        # Сохраняем TIFF 
        plt.savefig(
            self.file_map_tiff, 
            dpi=300, 
            bbox_inches='tight', 
            format='tiff', 
            pil_kwargs={'compression': 'tiff_lzw'}
        )
        plt.close()
        print(f"  -> Карты сохранены: .png и .tif")

    def render_saved_station_map(self):
        """Пересобирает карту по сохранённым координатам и ГИС-слоям."""
        if not self.file_coords.is_file():
            print(f'Файл координат не найден: {self.file_coords}. Сначала подготовьте данные METEO_RU.')
            return

        self.final_meta = pd.read_csv(self.file_coords, sep=r'\s+')
        print(f'  -> Загружено {len(self.final_meta)} станций из файла.')
        self.step_1_create_mask()
        self.step_5_visualize()

    def run(self):
        print("=== ЗАПУСК СИСТЕМЫ СБОРА ДАННЫХ (ETL) ===")
        start_time = time.time()
        for stage, step in (
            ('подготовка степной маски', self.step_1_create_mask),
            ('поиск станций', self.step_2_find_stations),
            ('скачивание и обработка наблюдений', self.step_3_download_data),
            ('сохранение наблюдений', self.step_4_save),
        ):
            try:
                progress_update(detail=stage)
                step()
            except Exception as error:
                logger.error('Критический сбой METEO_RU, %s: %s', stage, error)
                raise

        try:
            self.step_5_visualize()
        except Exception:
            logger.exception('Не удалось завершить построение карты станций METEO_RU (%s, %s)',
                             self.file_map_png, self.file_map_tiff)
        print(f"\n=== ГОТОВО (Время: {time.time() - start_time:.1f} сек) ===")

if __name__ == "__main__":
    PROJECT_DIR = Path(__file__).resolve().parent.parent.parent
    loader = SteppeClimateLoader(PROJECT_DIR)
    loader.run()
