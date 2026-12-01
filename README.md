# QuantFalcon

Библиотека количественных исследований на Python по книге Маркоса Лопеса де Прадо *Advances in Financial Machine Learning*. Табличный API использует Polars, численные операции используют NumPy, SciPy и Numba. Источник производных реализаций — [QuantOwl, ревизия `37a17de`](https://github.com/landtml/quantowl/tree/37a17de8f519e7c2dae3d609a3e078c4c83de22e). [Оригинальное издание Wiley](https://www.wiley.com/en-us/Advances+in+Financial+Machine+Learning-p-9781119482086)

## Установка

```bash
python -m pip install -e ".[research,plot,test]"
python -m pytest -q
```

Команда `python -m pip install .` устанавливает базовые вычислительные модули. Группа `research` добавляет классификатор scikit-learn, `plot` добавляет Plotly, `test` устанавливает зависимости тестов. Поддерживается Python 3.10 и новее при наличии совместимых сборок зависимостей.

## Быстрый старт

```python
from quantfalcon.bars import dollar_bars
from quantfalcon.binance import scan_spot_trades
from quantfalcon.cusum import cusum_filter

trades = scan_spot_trades("BTCUSDT-aggTrades-2025-01-01.csv").sort("timestamp", "trade_id")
bars = dollar_bars(trades.select("timestamp", "price", "volume").collect(), threshold=1_000_000)
events = cusum_filter(bars.with_columns(log_close=bars["close"].log()), 0.003, value_col="log_close")
```

Порог стоимостных баров для пары с USDT выражен в USDT. Для сравнительных исследований оценивайте порог на заранее выделенной истории. Сквозной пример вычисляет его по калибровочному интервалу.

## Что входит в библиотеку

- Событийные бары, CUSUM, тройной барьер, метаразметка, уникальность и последовательный бутстрэп. Главы 2–4.
- Дробное дифференцирование, ансамбли, purged K-fold, важность признаков и подбор гиперпараметров. Главы 5–9.
- Размер позиции, PBO, CPCV, симуляция правил выхода на дискретном процессе Орнштейна–Уленбека, измерение результатов и риска. Главы 10–15.
- HRP, структурные сдвиги, энтропия, микроструктура и многопроцессная обработка. Главы 16–20. Trend scanning, ONC и реестр испытаний дополняют эти методы.

Polars лениво читает сделки с заданной схемой. Numba компилирует последовательные ядра событийных баров и параллельные ядра независимых задач, включая разметку событий и симуляцию правил выхода. Параметр `jobs` задаёт число потоков классификатора в сквозном примере. При параллельном запуске нескольких экспериментов согласуйте `POLARS_MAX_THREADS`, `NUMBA_NUM_THREADS` и `jobs` с числом доступных ядер. Первый вызов JIT включает компиляцию. [Polars Lazy API](https://docs.pola.rs/user-guide/lazy/using/) · [Numba parallel loops](https://numba.readthedocs.io/en/stable/user/parallel.html)

## Документация

- [Справочник API](docs/API.md) — контракты функций и классов, примеры и привязка к источникам.
- [Исследование Binance Spot](docs/BINANCE.md) — пошаговый пример по главам AFML, от публичных архивов и калибровки до отложенной проверки. Комбинация `--importance --plots` сохраняет таблицы и графики MDI, MDA и SFI по главе 8.
- [MIT QuantOwl](LICENSE-QuantOwl) и [уведомление CPCV](NOTICE_purgedcv_LICENSE.txt) — лицензии компонентов, перенесённых из QuantOwl.
