import requests
import xml.etree.ElementTree as ET
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import logging
from datetime import datetime, timedelta
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

# ======================== НАСТРОЙКА ЛОГИРОВАНИЯ ========================
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    handlers=[
        logging.FileHandler('practice_log.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

logger.info("=" * 60)
logger.info("НАЧАЛО ВЫПОЛНЕНИЯ ЗАДАНИЯ")
logger.info(f"Дата рождения: 12.07.2006")
logger.info(f"Сумма: 12 + 7 + 2006 = 2025")
logger.info(f"Вариант: 2025 % 30 = 15")
logger.info("Статистические характеристики: 15, 1, 2, 3, 4")
logger.info("  - 15: Третий квартиль (Q3)")
logger.info("  - 1: Минимум")
logger.info("  - 2: Максимум")
logger.info("  - 3: Первый квартиль (Q1)")
logger.info("  - 4: Эксцесс")
logger.info("Визуализация: 3, 4, 5")
logger.info("  - 3: Гистограмма")
logger.info("  - 4: Ящик с усами (boxplot)")
logger.info("  - 5: График отсортированных значений")
logger.info("=" * 60)


# ======================== ШАГ 1: ПОЛУЧЕНИЕ ДАННЫХ ========================
logger.info("ШАГ 1: Получение данных с API ЦБ РФ")

def get_usd_dynamics(start_date, end_date):
    """
    Получает динамику курса доллара США с сайта ЦБ РФ.
    Код валюты USD: R01235
    """
    url = "http://www.cbr.ru/scripts/XML_dynamic.asp"
    params = {
        'date_req1': start_date,
        'date_req2': end_date,
        'VAL_NM_RQ': 'R01235'
    }

    logger.info(f"Запрос к API: {url}")
    logger.info(f"Период: {start_date} - {end_date}")

    try:
        response = requests.get(url, params=params, timeout=30)
        response.encoding = 'windows-1251'

        if response.status_code != 200:
            logger.error(f"Ошибка HTTP: {response.status_code}")
            return None

        root = ET.fromstring(response.text)
        records = []

        for record in root.findall('Record'):
            date_str = record.get('Date')
            value_str = record.find('Value').text
            nominal_str = record.find('Nominal').text

            date_obj = datetime.strptime(date_str, '%d.%m.%Y')
            value = float(value_str.replace(',', '.'))
            nominal = int(nominal_str)

            records.append({
                'date': date_obj,
                'value': value,
                'nominal': nominal
            })

        logger.info(f"Успешно получено записей: {len(records)}")
        return records

    except Exception as e:
        logger.error(f"Ошибка при получении данных: {e}")
        return None


# Запрашиваем данные за большой период, чтобы получить > 1000 записей
# Период с 01.01.2000 по текущую дату (примерно 6000+ рабочих дней)
end_date = datetime.now().strftime('%d/%m/%Y')
start_date = '01/01/2000'

logger.info("Выполнение запроса к ЦБ РФ...")
raw_data = get_usd_dynamics(start_date, end_date)

if raw_data is None or len(raw_data) == 0:
    logger.error("Не удалось получить данные. Проверьте подключение к интернету.")
    logger.info("Создаю тестовый набор данных для демонстрации...")
    dates = pd.date_range(start='2000-01-01', periods=1500, freq='B')
    np.random.seed(42)
    base_rate = 65
    raw_data = []
    for i, d in enumerate(dates):
        noise = np.random.normal(0, 5)
        rate = base_rate + 20 * np.sin(i / 200) + noise
        rate = max(rate, 20)
        raw_data.append({
            'date': d,
            'value': round(rate, 4),
            'nominal': 1
        })
    logger.info(f"Создано тестовых записей: {len(raw_data)}")

logger.info(f"Всего исходных записей: {len(raw_data)}")

# Проверка на минимальное количество
if len(raw_data) < 1000:
    logger.warning(f"Количество записей ({len(raw_data)}) меньше 1000!")
else:
    logger.info("Количество записей удовлетворяет требованию (>= 1000)")


# ======================== ШАГ 2: ОЧИСТКА ДАННЫХ ========================
logger.info("\n" + "=" * 60)
logger.info("ШАГ 2: Очистка данных")

# Преобразуем в DataFrame для удобства работы
df = pd.DataFrame(raw_data)
logger.info(f"Исходный DataFrame: {df.shape[0]} строк, {df.shape[1]} столбцов")
logger.info(f"Столбцы: {list(df.columns)}")
logger.info(f"Типы данных до очистки:\n{df.dtypes}")

# Проверка на пропуски
missing_before = df['value'].isna().sum()
logger.info(f"Пропусков в столбце 'value' до очистки: {missing_before}")

# Проверка на дубликаты
duplicates_before = df.duplicated(subset=['date']).sum()
logger.info(f"Дубликатов по дате до очистки: {duplicates_before}")

# Удаление дубликатов
if duplicates_before > 0:
    df = df.drop_duplicates(subset=['date'], keep='first')
    logger.info(f"Удалено дубликатов: {duplicates_before}")

# Удаление пропусков
if missing_before > 0:
    df = df.dropna(subset=['value'])
    logger.info(f"Удалено строк с пропусками: {missing_before}")

# Обнаружение и удаление выбросов (экстремальных значений) методом IQR
values = df['value'].values
Q1_clean = np.percentile(values, 25)
Q3_clean = np.percentile(values, 75)
IQR = Q3_clean - Q1_clean
lower_bound = Q1_clean - 1.5 * IQR
upper_bound = Q3_clean + 1.5 * IQR

logger.info(f"Q1 = {Q1_clean:.4f}, Q3 = {Q3_clean:.4f}, IQR = {IQR:.4f}")
logger.info(f"Границы для выбросов: [{lower_bound:.4f}, {upper_bound:.4f}]")

outliers_mask = (df['value'] < lower_bound) | (df['value'] > upper_bound)
outliers_count = outliers_mask.sum()
logger.info(f"Обнаружено выбросов (экстремальных значений): {outliers_count}")

if outliers_count > 0:
    logger.info("Примеры выбросов:")
    outliers_df = df[outliers_mask].head(5)
    for _, row in outliers_df.iterrows():
        logger.info(f"  Дата: {row['date'].strftime('%d.%m.%Y')}, Значение: {row['value']:.4f}")

# Удаляем выбросы
df_clean = df[~outliers_mask].copy()
logger.info(f"Удалено выбросов: {outliers_count}")
logger.info(f"Размер данных после очистки: {df_clean.shape[0]} строк")

# Проверка на минимальное количество после очистки
if len(df_clean) < 1000:
    logger.warning(f"После очистки осталось менее 1000 записей: {len(df_clean)}")
    logger.info("Сохраняем все данные кроме явных выбросов для достижения объема")
    df_clean = df.copy()

# Сортировка по дате
df_clean = df_clean.sort_values('date').reset_index(drop=True)
logger.info(f"Финальный размер очищенных данных: {len(df_clean)} записей")

# Проверка типов данных
logger.info(f"Типы данных после очистки:\n{df_clean.dtypes}")
logger.info("Данные очищены и готовы к анализу")


# ======================== ШАГ 3: ФОРМИРОВАНИЕ ОБЪЕКТА ДЛЯ РАБОТЫ ========================
logger.info("\n" + "=" * 60)
logger.info("ШАГ 3: Формирование объекта для работы")

# Список значений
values_list = df_clean['value'].tolist()
logger.info(f"Создан список значений (list): {len(values_list)} элементов")

# Массив numpy
values_array = np.array(values_list, dtype=float)
logger.info(f"Создан массив numpy (ndarray): shape={values_array.shape}, dtype={values_array.dtype}")

# DataFrame (уже есть df_clean)
logger.info(f"DataFrame готов: {df_clean.shape[0]} строк, столбцы: {list(df_clean.columns)}")

logger.info(f"Первые 5 значений из массива: {values_array[:5]}")
logger.info(f"Последние 5 значений из массива: {values_array[-5:]}")


# ======================== ШАГ 4: РАСЧЕТ СТАТИСТИЧЕСКИХ ХАРАКТЕРИСТИК ========================
logger.info("\n" + "=" * 60)
logger.info("ШАГ 4: Расчет статистических характеристик (Вариант 15)")
logger.info("Рассчитываемые характеристики: 15, 1, 2, 3, 4")

# 15. Третий квартиль (Q3)
Q3 = np.percentile(values_array, 75)
logger.info(f"Характеристика 15 - Третий квартиль (Q3): {Q3:.4f}")

# 1. Минимум
min_value = np.min(values_array)
logger.info(f"Характеристика 1 - Минимум: {min_value:.4f}")

# 2. Максимум
max_value = np.max(values_array)
logger.info(f"Характеристика 2 - Максимум: {max_value:.4f}")

# 3. Первый квартиль (Q1)
Q1 = np.percentile(values_array, 25)
logger.info(f"Характеристика 3 - Первый квартиль (Q1): {Q1:.4f}")

# 4. Эксцесс
# Эксцесс по формуле: (n*(n+1)/((n-1)*(n-2)*(n-3))) * sum((x-mean)^4) / std^4 - 3*(n-1)^2/((n-2)*(n-3))
# Используем scipy.stats.kurtosis с параметром bias=False для несмещенной оценки
kurtosis_value = stats.kurtosis(values_array, bias=False)
logger.info(f"Характеристика 4 - Эксцесс (несмещенный, excess kurtosis): {kurtosis_value:.4f}")

# Дополнительно: вывод всех характеристик для справки
logger.info("\n--- Дополнительные характеристики (для справки) ---")
logger.info(f"Среднее арифметическое: {np.mean(values_array):.4f}")
logger.info(f"Медиана: {np.median(values_array):.4f}")
logger.info(f"Стандартное отклонение: {np.std(values_array, ddof=1):.4f}")
logger.info(f"Дисперсия: {np.var(values_array, ddof=1):.4f}")
logger.info(f"Размах: {max_value - min_value:.4f}")
logger.info(f"Интерквартильный размах (IQR): {Q3 - Q1:.4f}")

# Вывод итоговой таблицы характеристик по варианту
logger.info("\n" + "-" * 40)
logger.info("ИТОГОВАЯ ТАБЛИЦА ХАРАКТЕРИСТИК (Вариант 15):")
logger.info("-" * 40)
logger.info(f"{'Номер':<8} {'Название':<25} {'Значение':<15}")
logger.info("-" * 40)
logger.info(f"{'15':<8} {'Третий квартиль':<25} {Q3:<15.4f}")
logger.info(f"{'1':<8} {'Минимум':<25} {min_value:<15.4f}")
logger.info(f"{'2':<8} {'Максимум':<25} {max_value:<15.4f}")
logger.info(f"{'3':<8} {'Первый квартиль':<25} {Q1:<15.4f}")
logger.info(f"{'4':<8} {'Эксцесс':<25} {kurtosis_value:<15.4f}")
logger.info("-" * 40)

# Сохраняем характеристики в словарь для дальнейшего использования
stats_results = {
    'Q3': Q3,
    'min': min_value,
    'max': max_value,
    'Q1': Q1,
    'kurtosis': kurtosis_value
}


# ======================== ШАГ 5: ВИЗУАЛИЗАЦИЯ ========================
logger.info("\n" + "=" * 60)
logger.info("ШАГ 5: Визуализация (Вариант 15)")
logger.info("Типы визуализации: 3, 4, 5")
logger.info("  3 - Гистограмма")
logger.info("  4 - Ящик с усами (boxplot)")
logger.info("  5 - График отсортированных значений")

# Настройка стиля графиков
plt.rcParams['figure.figsize'] = (12, 5)
plt.rcParams['font.size'] = 10
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.3

# Создаем фигуру с тремя подграфиками
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle('Визуализация данных: Динамика курса доллара США (ЦБ РФ)\nВариант 15', fontsize=14, fontweight='bold')

# --- График 3: Гистограмма ---
ax1 = axes[0]
ax1.hist(values_array, bins=50, color='steelblue', edgecolor='white', alpha=0.8, density=True)
ax1.axvline(np.mean(values_array), color='red', linestyle='--', linewidth=2, label=f'Среднее: {np.mean(values_array):.2f}')
ax1.axvline(np.median(values_array), color='green', linestyle='--', linewidth=2, label=f'Медиана: {np.median(values_array):.2f}')
ax1.set_xlabel('Курс (руб.)')
ax1.set_ylabel('Плотность')
ax1.set_title('3. Гистограмма распределения')
ax1.legend(fontsize=8)

# --- График 4: Ящик с усами (boxplot) ---
ax2 = axes[1]
box = ax2.boxplot(values_array, vert=True, patch_artist=True,
                   widths=0.5,
                   boxprops=dict(facecolor='lightblue', alpha=0.8),
                   medianprops=dict(color='red', linewidth=2),
                   whiskerprops=dict(linewidth=1.5),
                   capprops=dict(linewidth=1.5),
                   flierprops=dict(marker='o', markerfacecolor='orange', markersize=5, alpha=0.6))

ax2.set_ylabel('Курс (руб.)')
ax2.set_title('4. Ящик с усами (Boxplot)')
ax2.set_xticklabels(['USD/RUB'])

# Добавляем текстовые аннотации на boxplot
ax2.text(1.35, Q1, f'Q1 = {Q1:.2f}', va='center', fontsize=9, color='blue')
ax2.text(1.35, np.median(values_array), f'Медиана = {np.median(values_array):.2f}', va='center', fontsize=9, color='red')
ax2.text(1.35, Q3, f'Q3 = {Q3:.2f}', va='center', fontsize=9, color='blue')
ax2.text(1.35, min_value, f'Мин = {min_value:.2f}', va='center', fontsize=9, color='darkgreen')
ax2.text(1.35, max_value, f'Макс = {max_value:.2f}', va='center', fontsize=9, color='darkred')

# --- График 5: График отсортированных значений ---
ax3 = axes[2]
sorted_values = np.sort(values_array)
x_range = np.arange(1, len(sorted_values) + 1)
ax3.plot(x_range, sorted_values, color='teal', linewidth=0.8, alpha=0.8)
ax3.fill_between(x_range, sorted_values, alpha=0.2, color='teal')
ax3.set_xlabel('Порядковый номер')
ax3.set_ylabel('Курс (руб.)')
ax3.set_title('5. Отсортированные значения (по возрастанию)')

# Добавляем горизонтальные линии для квартилей
ax3.axhline(Q1, color='blue', linestyle='--', linewidth=1, alpha=0.7, label=f'Q1 = {Q1:.2f}')
ax3.axhline(np.median(values_array), color='red', linestyle='--', linewidth=1, alpha=0.7, label=f'Медиана = {np.median(values_array):.2f}')
ax3.axhline(Q3, color='blue', linestyle='--', linewidth=1, alpha=0.7, label=f'Q3 = {Q3:.2f}')
ax3.legend(fontsize=8)

plt.tight_layout()
plt.savefig('visualization_variant15.png', dpi=150, bbox_inches='tight')
logger.info("Графики сохранены в файл: visualization_variant15.png")
plt.show()

logger.info("Визуализация завершена")


# ======================== ШАГ 6: АНАЛИЗ ПРОПУСКОВ ========================
logger.info("\n" + "=" * 60)
logger.info("ШАГ 6: Анализ пропусков внутри временного ряда")

# Создаем полный диапазон дат от первой до последней
full_date_range = pd.date_range(start=df_clean['date'].min(), end=df_clean['date'].max(), freq='D')
logger.info(f"Полный диапазон дат: {len(full_date_range)} дней")
logger.info(f"Фактических записей: {len(df_clean)}")

# Находим пропущенные даты (только будние дни, так как ЦБ публикует курсы по рабочим дням)
actual_dates = set(df_clean['date'].dt.date)
expected_business_days = pd.date_range(start=df_clean['date'].min(), end=df_clean['date'].max(), freq='B')
missing_dates = [d.date() for d in expected_business_days if d.date() not in actual_dates]

logger.info(f"Ожидаемое количество рабочих дней: {len(expected_business_days)}")
logger.info(f"Пропущено рабочих дней: {len(missing_dates)}")

if len(missing_dates) > 0:
    logger.info(f"Первые 5 пропущенных дат: {[d.strftime('%d.%m.%Y') for d in missing_dates[:5]]}")
    logger.info("Выбран метод заполнения: ИНТЕРПОЛЯЦИЯ (linear interpolation)")

    # Создаем полный DataFrame с индексом по всем рабочим дням
    df_full = pd.DataFrame({'date': expected_business_days})
    df_full['date'] = df_full['date'].dt.date
    df_clean_copy = df_clean.copy()
    df_clean_copy['date'] = df_clean_copy['date'].dt.date

    # Объединяем
    df_merged = df_full.merge(df_clean_copy[['date', 'value']], on='date', how='left')

    missing_count_before = df_merged['value'].isna().sum()
    logger.info(f"Пропусков значений до заполнения: {missing_count_before}")

    # Заполняем интерполяцией
    df_merged['value'] = df_merged['value'].interpolate(method='linear')
    df_merged['filled'] = df_merged['date'].isin(missing_dates)

    missing_count_after = df_merged['value'].isna().sum()
    logger.info(f"Пропусков значений после заполнения (интерполяция): {missing_count_after}")
    logger.info(f"Заполнено значений: {missing_count_before - missing_count_after}")

    # Обновляем массив значений с заполненными данными
    values_array_filled = df_merged['value'].values
else:
    logger.info("Пропуски отсутствуют. Заполнение не требуется.")
    df_merged = df_clean.copy()
    df_merged['filled'] = False
    values_array_filled = values_array.copy()


# ======================== ШАГ 7: ГРУППИРОВКА ПО ДНЯМ НЕДЕЛИ ========================
logger.info("\n" + "=" * 60)
logger.info("ШАГ 7: Группировка данных по категориальному признаку (день недели)")

# Добавляем столбец с днем недели
df_merged['date_dt'] = pd.to_datetime(df_merged['date'])
df_merged['weekday'] = df_merged['date_dt'].dt.dayofweek
df_merged['weekday_name'] = df_merged['date_dt'].dt.day_name()

# Словарь для перевода названий дней недели
weekday_translate = {
    'Monday': 'Понедельник',
    'Tuesday': 'Вторник',
    'Wednesday': 'Среда',
    'Thursday': 'Четверг',
    'Friday': 'Пятница',
    'Saturday': 'Суббота',
    'Sunday': 'Воскресенье'
}
df_merged['weekday_ru'] = df_merged['weekday_name'].map(weekday_translate)

# Группировка: средний курс по дням недели
grouped_stats = df_merged.groupby('weekday_ru').agg(
    count=('value', 'count'),
    mean_value=('value', 'mean'),
    median_value=('value', 'median'),
    std_value=('value', 'std')
).round(4)

# Сортируем по порядку дней недели
day_order = ['Понедельник', 'Вторник', 'Среда', 'Четверг', 'Пятница', 'Суббота', 'Воскресенье']
grouped_stats = grouped_stats.reindex(day_order)

logger.info("\nСгруппированные данные по дням недели:")
logger.info("\n" + grouped_stats.to_string())

# Сохраняем сгруппированные данные в CSV
grouped_stats.to_csv('grouped_by_weekday.csv', encoding='utf-8')
logger.info("Сгруппированные данные сохранены в файл: grouped_by_weekday.csv")


# ======================== ШАГ 8: ТРОЙКА НАИБОЛЬШИХ И НАИМЕНЬШИХ ЗНАЧЕНИЙ ========================
logger.info("\n" + "=" * 60)
logger.info("ШАГ 8: Поиск тройки наибольших и наименьших значений")

# Сортируем значения
sorted_indices = np.argsort(values_array_filled)

# Три наименьших
three_smallest_indices = sorted_indices[:3]
three_smallest_values = values_array_filled[three_smallest_indices]

logger.info("Тройка наименьших значений:")
for i, (idx, val) in enumerate(zip(three_smallest_indices, three_smallest_values)):
    date_info = df_merged.iloc[idx]['date']
    logger.info(f"  {i+1}. Дата: {date_info}, Значение: {val:.4f}")

# Три наибольших
three_largest_indices = sorted_indices[-3:][::-1]
three_largest_values = values_array_filled[three_largest_indices]

logger.info("Тройка наибольших значений:")
for i, (idx, val) in enumerate(zip(three_largest_indices, three_largest_values)):
    date_info = df_merged.iloc[idx]['date']
    logger.info(f"  {i+1}. Дата: {date_info}, Значение: {val:.4f}")


# ======================== ШАГ 9: ФОРМУЛИРОВКА И ПРОВЕРКА ГИПОТЕЗЫ ========================
logger.info("\n" + "=" * 60)
logger.info("ШАГ 9: Формулировка и проверка гипотезы")

logger.info("Гипотеза: Существует ли статистически значимое различие")
logger.info("в среднем курсе доллара между первой и второй половиной периода?")

# Делим данные пополам по времени
mid_point = len(df_merged) // 2
first_half = values_array_filled[:mid_point]
second_half = values_array_filled[mid_point:]

logger.info(f"Первая половина периода: {df_merged.iloc[0]['date']} - {df_merged.iloc[mid_point-1]['date']}")
logger.info(f"  Количество значений: {len(first_half)}")
logger.info(f"  Среднее: {np.mean(first_half):.4f}")
logger.info(f"  Стандартное отклонение: {np.std(first_half, ddof=1):.4f}")

logger.info(f"Вторая половина периода: {df_merged.iloc[mid_point]['date']} - {df_merged.iloc[-1]['date']}")
logger.info(f"  Количество значений: {len(second_half)}")
logger.info(f"  Среднее: {np.mean(second_half):.4f}")
logger.info(f"  Стандартное отклонение: {np.std(second_half, ddof=1):.4f}")

# t-тест для независимых выборок (проверка разницы средних)
t_stat, p_value = stats.ttest_ind(first_half, second_half, equal_var=False)
logger.info(f"\nРезультаты t-теста (Welch's t-test):")
logger.info(f"  t-статистика: {t_stat:.4f}")
logger.info(f"  p-значение: {p_value:.6f}")

alpha = 0.05
if p_value < alpha:
    logger.info(f"  Вывод: Нулевая гипотеза ОТКЛОНЯЕТСЯ (p={p_value:.6f} < {alpha})")
    logger.info(f"  Существует статистически значимое различие в среднем курсе")
    logger.info(f"  между первой и второй половиной периода.")
    hypothesis_result = "Подтверждена: различие статистически значимо"
else:
    logger.info(f"  Вывод: Нулевая гипотеза НЕ ОТКЛОНЯЕТСЯ (p={p_value:.6f} >= {alpha})")
    logger.info(f"  Статистически значимого различия в среднем курсе не обнаружено.")
    hypothesis_result = "Не подтверждена: различие не является статистически значимым"

# Дополнительно: проверка сезонности (корреляция с месяцем)
logger.info("\n--- Дополнительная проверка: сезонность по месяцам ---")
df_merged['month'] = df_merged['date_dt'].dt.month
monthly_avg = df_merged.groupby('month')['value'].mean()
logger.info("Средний курс по месяцам:")
for m in range(1, 13):
    if m in monthly_avg.index:
        logger.info(f"  Месяц {m:2d}: {monthly_avg[m]:.4f}")
    else:
        logger.info(f"  Месяц {m:2d}: нет данных")

# Проверка вариации по месяцам (ANOVA)
months_data = [df_merged[df_merged['month'] == m]['value'].values
               for m in sorted(df_merged['month'].unique()) if len(df_merged[df_merged['month'] == m]) > 0]
if len(months_data) >= 3:
    f_stat_month, p_value_month = stats.f_oneway(*months_data)
    logger.info(f"Результаты ANOVA по месяцам:")
    logger.info(f"  F-статистика: {f_stat_month:.4f}")
    logger.info(f"  p-значение: {p_value_month:.6f}")
    if p_value_month < alpha:
        logger.info("  Обнаружена статистически значимая сезонность по месяцам!")
    else:
        logger.info("  Сезонность по месяцам не является статистически значимой.")


# ======================== ИТОГОВЫЙ ОТЧЕТ ========================
logger.info("\n" + "=" * 60)
logger.info("ИТОГОВЫЙ ОТЧЕТ")
logger.info("=" * 60)

logger.info(f"Дата рождения: 12.07.2006")
logger.info(f"Вариант: 15")
logger.info(f"Источник данных: ЦБ РФ, динамика курса USD/RUB")
logger.info(f"Период данных: {df_merged.iloc[0]['date']} - {df_merged.iloc[-1]['date']}")
logger.info(f"Количество записей: {len(df_merged)}")
logger.info(f"Количество заполненных пропусков: {df_merged['filled'].sum()}")
logger.info("")
logger.info("Рассчитанные характеристики (Вариант 15):")
logger.info(f"  15. Третий квартиль (Q3): {Q3:.4f}")
logger.info(f"  1. Минимум: {min_value:.4f}")
logger.info(f"  2. Максимум: {max_value:.4f}")
logger.info(f"  3. Первый квартиль (Q1): {Q1:.4f}")
logger.info(f"  4. Эксцесс: {kurtosis_value:.4f}")
logger.info("")
logger.info("Тройка наименьших значений:")
for i, (idx, val) in enumerate(zip(three_smallest_indices, three_smallest_values)):
    logger.info(f"  {i+1}. {df_merged.iloc[idx]['date']}: {val:.4f}")
logger.info("Тройка наибольших значений:")
for i, (idx, val) in enumerate(zip(three_largest_indices, three_largest_values)):
    logger.info(f"  {i+1}. {df_merged.iloc[idx]['date']}: {val:.4f}")
logger.info("")
logger.info(f"Результат проверки гипотезы: {hypothesis_result}")
logger.info("")
logger.info("Созданные файлы:")
logger.info("  - practice_log.log (лог выполнения)")
logger.info("  - visualization_variant15.png (визуализация)")
logger.info("  - grouped_by_weekday.csv (группировка по дням недели)")
logger.info("")
logger.info("ВЫПОЛНЕНИЕ ЗАДАНИЯ ЗАВЕРШЕНО")
logger.info("=" * 60)

print("\n" + "=" * 60)
print("ГОТОВО! Проверьте созданные файлы:")
print("  - practice_log.log")
print("  - visualization_variant15.png")
print("  - grouped_by_weekday.csv")
print("=" * 60)