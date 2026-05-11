import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sqlalchemy import create_engine
from sqlalchemy.exc import OperationalError

# Налаштування підключення
DB_USER = "student"
DB_PASSWORD = "student"
DB_HOST = "localhost"
DB_PORT = 3306
DB_NAME = "meteo"

PLOTS_DIR = Path("plots")
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def section(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def load_observations(retries: int = 12, delay: float = 2.5) -> pd.DataFrame:
    """Підключитися до MySQL і завантажити таблицю observations."""
    url = (
        f"mysql+mysqlconnector://{DB_USER}:{DB_PASSWORD}"
        f"@{DB_HOST}:{DB_PORT}/{DB_NAME}"
    )
    engine = create_engine(url)
    for attempt in range(1, retries + 1):
        try:
            df = pd.read_sql("SELECT * FROM observations", engine)
            print(f"Підключено до MySQL з {attempt}-ї спроби. Рядків: {len(df)}")
            return df
        except OperationalError:
            if attempt == retries:
                raise
            print(f"  MySQL ще не готова (спроба {attempt}/{retries})...")
            time.sleep(delay)
    raise RuntimeError("Unreachable")


# ====================================================================
# БЛОК 1. NumPy
# ====================================================================

def block_1_numpy(df_raw: pd.DataFrame) -> None:
    section("БЛОК 1. NumPy")

    # Перетворюємо колонки в numpy arrays для роботи
    temp = df_raw['temperature_c'].values
    hum = df_raw['humidity_pct'].values
    wind = df_raw['wind_speed_ms'].values

    # 1) Побудувати np.array apparent temperature
    apparent = temp - (100 - hum) / 5
    print(f"1) T_app: len={len(apparent)}, min={np.nanmin(apparent):.2f}, max={np.nanmax(apparent):.2f}")

    # 2) Замінити викидні значення (np.where)
    temperature_clean = np.where((temp > 60) | (temp < -60), np.nan, temp)
    wind_clean = np.where(wind > 100, np.nan, wind)

    t_outliers = np.isnan(temperature_clean).sum() - np.isnan(temp).sum()
    w_outliers = np.isnan(wind_clean).sum() - np.isnan(wind).sum()
    print(f"2) Викидів температури замінено: {t_outliers}")
    print(f"   Викидів вітру замінено:       {w_outliers}")

    # 3) Порахувати статистики ВРУЧНУ (np.nan...)
    mean_t = np.nanmean(temperature_clean)
    median_t = np.nanmedian(temperature_clean)
    std_t = np.nanstd(temperature_clean)
    print(f"3) mean={mean_t:.3f}  median={median_t:.3f}  std={std_t:.3f}")

    # 4) Маска: "морозні" та "жаркі"
    n_frost = np.sum(temperature_clean < 0)
    n_hot = np.sum(temperature_clean > 30)
    print(f"4) морозних: {n_frost}    жарких: {n_hot}")

    # 5) argmax / argmin температури
    idx_max = np.nanargmax(temperature_clean)
    idx_min = np.nanargmin(temperature_clean)

    obs_max = df_raw.iloc[idx_max]
    obs_min = df_raw.iloc[idx_min]
    print(f"5) Max T: {obs_max['temperature_c']}°C (ID: {obs_max['obs_id']}, {obs_max['datetime']})")
    print(f"   Min T: {obs_min['temperature_c']}°C (ID: {obs_min['obs_id']}, {obs_min['datetime']})")


# ====================================================================
# БЛОК 2. Pandas — очищення
# ====================================================================

def block_2_cleaning(df_raw: pd.DataFrame) -> pd.DataFrame:
    section("БЛОК 2. Pandas — очищення")

    rows_before = len(df_raw)
    df = df_raw.copy()

    # 2) Перевести у datetime та зробити індексом
    df['datetime'] = pd.to_datetime(df['datetime'])
    df = df.set_index('datetime').sort_index()

    # 3) Видалити повні дублі рядків
    n_dups = df.duplicated().sum()
    df = df.drop_duplicates()
    print(f"2) drop_duplicates: видалено {n_dups}")

    # 4) Заповнити NaN у humidity_pct медіаною по місяцю в межах міста
    df['month'] = df.index.month
    df['humidity_pct'] = df['humidity_pct'].fillna(
        df.groupby(['city', 'month'])['humidity_pct'].transform('median')
    )
    print(f"3) Заповнено NaN humidity_pct")

    # 5) Прибрати фізичні викиди
    # Температура [-60, 60], вітер [0, 60] (або NaN)
    mask = (df['temperature_c'].between(-60, 60)) & \
           ((df['wind_speed_ms'].isna()) | (df['wind_speed_ms'].between(0, 60)))
    df_clean = df[mask].copy()

    n_outliers = len(df) - len(df_clean)
    print(f"4) Видалено фізичних викидів: {n_outliers}")
    print(f"\n   Звіт: {rows_before} → {len(df_clean)} рядків")

    return df_clean


# ====================================================================
# БЛОК 3. Pandas — аналітика
# ====================================================================

def block_3_analytics(df: pd.DataFrame) -> dict:
    section("БЛОК 3. Pandas — аналітика")

    # 1) Середня температура по містах
    by_city_temp = df.groupby('city')['temperature_c'].mean().sort_values(ascending=False)
    print("1) Середня T по містах:")
    print(by_city_temp.round(2).to_string())

    # 2) Сумарні опади по містах
    by_city_precip = df.groupby('city')['precipitation_mm'].sum().sort_values(ascending=False)
    print("\n2) Сумарні опади по містах:")
    print(by_city_precip.round(1).to_string())

    # 3) Місячна середня температура
    monthly_mean = df.resample('ME')['temperature_c'].mean()
    print(f"\n3) Місячна середня T ({len(monthly_mean)} точок):")
    print(monthly_mean.round(2).to_string())

    # 4) Pivot: місто × місяць
    pivot = df.pivot_table(index='city', columns='month', values='temperature_c', aggfunc='mean')
    print("\n4) Pivot місто × місяць:")
    print(pivot.round(1).to_string())

    # 5) Кількість днів з опадами > 5 мм
    # Спочатку денна сума для кожного міста
    daily_precip = df.groupby(['city', df.index.date])['precipitation_mm'].sum()
    rainy_days = daily_precip[daily_precip > 5].groupby('city').count()
    print("\n5) Дні з опадами > 5 мм:")
    print(rainy_days.to_string())

    # 6) Знайти аномальний місяць
    # Обчислюємо норму (середнє для кожного календарного місяця 1-12)
    monthly_stats = df.groupby([df.index.year, df.index.month])['temperature_c'].mean().unstack()
    norm = monthly_stats.mean()  # серія з 12 значень
    deviations = monthly_stats.sub(norm, axis=1).stack()

    anomaly_month = deviations.abs().idxmax()  # повертає (рік, місяць)
    anomaly_dev = deviations.loc[anomaly_month]
    print(f"\n6) Аномальний місяць: {anomaly_month}  відхилення = {anomaly_dev:+.2f}°C")

    return {
        "by_city_temp": by_city_temp,
        "by_city_precip": by_city_precip,
        "monthly_mean": monthly_mean,
        "pivot": pivot,
    }


# ====================================================================
# БЛОК 4. Matplotlib
# ====================================================================

def block_4_plots(df: pd.DataFrame, analytics: dict) -> None:
    section("БЛОК 4. Matplotlib")

    # Графік 1: Місячна динаміка по 3 обраних містах
    fig, ax = plt.subplots(figsize=(11, 5))
    cities_to_plot = analytics['by_city_temp'].index[:3]  # Беремо 3 найтепліші
    for city in cities_to_plot:
        city_data = df[df['city'] == city].resample('ME')['temperature_c'].mean()
        ax.plot(city_data.index, city_data.values, label=city, marker='o', markersize=4)

    ax.set_title("Місячна динаміка температури (Топ-3 міста)")
    ax.set_ylabel("Температура, °C")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.savefig(PLOTS_DIR / "01_monthly_temperature_lines.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    # Графік 2: bar — сумарні опади по містах
    fig, ax = plt.subplots(figsize=(8, 5))
    analytics['by_city_precip'].plot(kind='bar', ax=ax, color='skyblue')
    ax.set_title("Сумарні опади за весь період")
    ax.set_ylabel("Опади, мм")
    plt.xticks(rotation=45)
    fig.savefig(PLOTS_DIR / "02_precipitation_by_city.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    # Графік 3: hist — розподіл температур
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(df['temperature_c'], bins=30, color='coral', alpha=0.7, edgecolor='black')
    mean_val = df['temperature_c'].mean()
    median_val = df['temperature_c'].median()
    ax.axvline(mean_val, color='red', linestyle='--', label=f'Mean: {mean_val:.1f}')
    ax.axvline(median_val, color='green', linestyle='-', label=f'Median: {median_val:.1f}')
    ax.set_title("Розподіл температур (Histogram)")
    ax.legend()
    fig.savefig(PLOTS_DIR / "03_temperature_histogram.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    # Графік 4: heatmap pivot місто × місяць
    fig, ax = plt.subplots(figsize=(11, 5))
    im = ax.imshow(analytics['pivot'], cmap='YlOrRd', aspect='auto')
    plt.colorbar(im, label='Температура, °C')

    ax.set_yticks(np.arange(len(analytics['pivot'].index)))
    ax.set_yticklabels(analytics['pivot'].index)
    ax.set_xticks(np.arange(12))
    ax.set_xticklabels([f"M{i + 1}" for i in range(12)])
    ax.set_title("Теплова карта температур (Місто / Місяць)")

    fig.savefig(PLOTS_DIR / "04_city_month_heatmap.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    print(f"4 графіки збережені в {PLOTS_DIR}/")


def main() -> None:
    try:
        df_raw = load_observations()
        print(f"Завантажено: shape={df_raw.shape}")

        block_1_numpy(df_raw)
        df_clean = block_2_cleaning(df_raw)
        analytics = block_3_analytics(df_clean)
        block_4_plots(df_clean, analytics)

        print("\nВиконання завершено успішно!")
    except Exception as e:
        print(f"\nПомилка: {e}")


if __name__ == "__main__":
    main()
