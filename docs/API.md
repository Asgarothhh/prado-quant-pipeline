# Справочник QuantFalcon

Импортируйте функции из модулей `quantfalcon.<модуль>`. Табличные методы используют Polars `DataFrame` и `Series`. У `Series` нет временного индекса, поэтому массивы и ряды без столбца времени сопоставляются по позиции. Выравнивайте входы перед вызовом. Для методов со столбцом `timestamp` используйте согласованные часовые пояса, предпочтительно UTC. Если контракт требует уникальную шкалу, одинаковые метки времени нужно разрешить до вызова. Параметры `timestamp_col` и `time_col` в сигнатурах поддерживают другое имя столбца.

В сигнатурах ниже `*` обозначает начало именованных аргументов. Доходности, вероятности, объёмы и размеры позиций имеют разные единицы. В примерах используются доли для доходностей, базовая валюта для объёма и валюта котировки для денежного оборота.

Сокращение AFML обозначает книгу Маркоса Лопеса де Прадо *Advances in Financial Machine Learning*, Wiley, 2018. Русское издание *Машинное обучение. Алгоритмы для бизнеса* находится в `docs/`. Номера глав и разделов ниже относятся к AFML. QuantOwl служит исходным ориентиром для переноса методов на интерфейс Polars. [Оглавление AFML](https://www.wiley.com/en-ca/advances-in-financial-machine-learning-p-9781119482109) · [QuantOwl](https://github.com/landtml/quantowl)

## bars

Стандартные и информационные бары по сделкам, AFML §2.3. Типичный вход `ticks` содержит `timestamp`, положительную `price` и неотрицательный `volume`. Для одинаковых временных меток сначала расположите сделки в биржевом порядке. Результат содержит метку закрытия и `open`, `high`, `low`, `close`, `volume`, `dollar_value`, `ticks`. При `timestamp_col=None` событийные бары используют позицию закрывающей сделки. Последний незавершённый бар отбрасывается. [`bars.py`](../src/quantfalcon/bars.py)

- `time_bars(ticks, freq='1m', *, timestamp_col='timestamp', price_col='price', volume_col='volume')` агрегирует по интервалам Polars `(start, end]` с меткой `end`. Возвращает строки по завершённым непустым интервалам. `volume_col=None` отключает чтение объёма.
- `tick_bars(ticks, threshold, *, timestamp_col='timestamp', price_col='price', volume_col='volume')` закрывает бар при достижении `threshold` строк. Для данных Binance `aggTrades` одна строка соответствует агрегированной сделке.
- `volume_bars(ticks, threshold, *, timestamp_col='timestamp', price_col='price', volume_col='volume')` закрывает бар при достижении объёма `threshold` в единицах `volume`.
- `dollar_bars(ticks, threshold, *, timestamp_col='timestamp', price_col='price', volume_col='volume')` закрывает бар при достижении оборота `sum(price * volume)` в валюте котировки. Весь объём закрывающей сделки входит в бар.
- `imbalance_bars(ticks, kind='tick', *, init_T=100, span_bars=20, span_ticks=1000, b0=1.0, timestamp_col='timestamp', price_col='price', volume_col='volume')` отслеживает дисбаланс со знаком tick rule. `kind` выбирает `tick`, `volume` или `dollar`. `init_T` задаёт стартовый размер, `span_bars` и `span_ticks` управляют сглаживанием ожиданий, `b0` задаёт первый знак.
- `run_bars(ticks, kind='tick', *, init_T=100, span_bars=20, span_ticks=1000, b0=1.0, timestamp_col='timestamp', price_col='price', volume_col='volume')` использует накопление покупок и продаж по отдельности. Закрытие определяется преобладающей стороной и её ожидаемым объёмом или числом сделок. Параметры имеют те же единицы, что у `imbalance_bars`.

```python
from quantfalcon.bars import dollar_bars

bars = dollar_bars(ticks, threshold=250_000)
close = bars.select("timestamp", "close")
```

## cusum

Симметричный фильтр событий, AFML §2.5.2. [`cusum.py`](../src/quantfalcon/cusum.py)

- `cusum_filter(data, threshold, *, is_returns=False, value_col='value', timestamp_col='timestamp')` накапливает положительные и отрицательные приращения и сбрасывает соответствующую сумму при пересечении порога. При `is_returns=False` берёт первые разности входа. Для логарифмических доходностей подайте `log(price)` с `is_returns=False` или готовые приращения с `is_returns=True`. `threshold` задаётся в единицах приращений. Возвращает временные метки как Polars `Series` для `DataFrame` со столбцом времени и массив целочисленных позиций для позиционного ввода.

```python
from quantfalcon.cusum import cusum_filter

events_at = cusum_filter([0.0, 0.02, 0.025, 0.0], 0.01)
```

## labeling

Метки на основе будущего движения цены, AFML гл. 3. Сохраняйте границы `timestamp` и `t1` для контроля перекрытий при обучении. Признаки привязывайте к началу события, а его метку используйте после завершения. [`labeling.py`](../src/quantfalcon/labeling.py)

- `get_daily_vol(close, span=100, *, time_col='timestamp', price_col='close')` оценивает экспоненциально взвешенную волатильность простых доходностей за календарный день. Возвращает `time_col` и `daily_vol` в порядке входа. Начальные значения, которым предшествует недостаточно истории, имеют пропуски.
- `add_vertical_barrier(t_events, close, num_days=0, *, time_col='timestamp')` находит первую доступную метку закрытия на момент `event + num_days` или позже. Возвращает `time_col` и `vertical_barrier_time`.
- `get_events(close, t_events, pt_sl, target, min_ret, vertical_barrier_times=None, side=None, *, time_col='timestamp', price_col='close', target_col='trgt', side_col='side', vertical_col='vertical_barrier_time')` разметит первое касание тройного барьера. `pt_sl` содержит множители цели для take profit и stop loss, ноль отключает соответствующий горизонтальный барьер. `target` и `side` — таблицы с ключом `time_col`. `min_ret` фильтрует события по величине цели. Выход содержит `time_col`, `t1`, `trgt`, `side`, `barrier`. Горизонтальные сравнения строгие. При совпадении горизонтальных касаний приоритет получает stop loss.
- `get_bins(events, close, meta=False, *, time_col='timestamp', price_col='close')` вычисляет простую доходность между началом и концом события. Возвращает `time_col`, `ret`, `bin`. При `meta=False` метка кодирует направление. При `meta=True` `ret` умножается на `side` и положительному результату соответствует `bin=1`. События без доступного конца исключаются.
- `meta_labels(events, close, side, *, time_col='timestamp', price_col='close', side_col='side')` добавляет к событиям сторону внешней модели и возвращает `time_col`, `ret`, `bin` по схеме метаразметки. `DataFrame` сопоставляется по времени, `Series` и массив по позиции.
- `drop_labels(events, min_pct=0.05)` удаляет самую редкую метку `bin`, пока частоты достигают порога или остаются два класса. Возвращает отфильтрованные строки.
- `trend_scanning_labels(close, window_sizes, t_threshold=1.96, *, time_col='timestamp', price_col='close')` перебирает будущие окна, строит линейную регрессию логарифма цены и отбирает наклон с наибольшим абсолютным t-значением. Возвращает временную таблицу с `t1`, `t_value`, `window` и `bin`. Значимость ниже `t_threshold` соответствует нейтральной метке. Используйте как альтернативное определение цели. [Лопес де Прадо, *Machine Learning for Asset Managers*](https://www.cambridge.org/core/books/machine-learning-for-asset-managers/6D9211305EA2E425D33A9F38D0AE3545)

```python
import polars as pl
from quantfalcon.cusum import cusum_filter
from quantfalcon.labeling import add_vertical_barrier, get_bins, get_daily_vol, get_events

log_close = close.with_columns(pl.col("close").log().alias("log_close"))
events_at = cusum_filter(log_close, 0.01, value_col="log_close")
target = get_daily_vol(close).rename({"daily_vol": "trgt"}).drop_nulls()
vertical = add_vertical_barrier(events_at, close, num_days=1)
events = get_events(close, events_at, (1.0, 1.0), target, 0.001, vertical)
labels = get_bins(events.drop("side"), close)
```

## weights

Конкурентность меток, уникальность и взвешивание, AFML гл. 4. `index` задаёт отсортированную уникальную сетку баров. `t1` — `DataFrame` со столбцами `timestamp` и `t1`. Интервалы конкурентности включают обе границы. Для расчёта весов внутри CV ограничивайте набор событий соответствующей обучающей частью. [`weights.py`](../src/quantfalcon/weights.py)

- `num_co_events(index, t1)` возвращает `timestamp`, `c_t` с числом одновременно активных меток в каждом баре.
- `average_uniqueness(index, t1, c_t)` возвращает `timestamp`, `avg_u` со средним `1 / c_t` по интервалу каждой метки. `c_t` должен быть положительным внутри активных интервалов.
- `indicator_matrix(index, t1)` формирует плотную таблицу `timestamp` и `label_i` для каждого события. Память растёт с произведением числа баров на число событий.
- `sample_average_uniqueness(index_matrix, draws=None)` возвращает среднюю уникальность по указанным позициям столбцов, включая повторы. `None` берёт все метки.
- `sequential_bootstrap(index_matrix, n_samples=None, seed=None)` возвращает целочисленные позиции выбранных меток. На каждом шаге вероятность пропорциональна уникальности при добавлении кандидата. `None` для `n_samples` означает исходное число меток.
- `sample_weight_by_return(index, t1, close)` распределяет логарифмические доходности по конкурентным событиям и возвращает `timestamp`, `w`. Абсолютные веса нормированы к числу меток. `close` содержит `timestamp` и `close` на той же сетке.
- `time_decay(weights, c_last=1.0)` строит кусочно-линейные коэффициенты затухания по накопленному весу, нулю соответствует полное затухание самых ранних наблюдений. `c_last=1` даёт постоянный множитель, отрицательный `c_last` даёт начальный участок нулей. `DataFrame` должен содержать время и один столбец весов. Результат сохраняет тип ввода.

```python
from quantfalcon.weights import average_uniqueness, num_co_events

intervals = events.select("timestamp", "t1").drop_nulls()
grid = close["timestamp"]
concurrency = num_co_events(grid, intervals)
uniqueness = average_uniqueness(grid, intervals, concurrency)
```

## frac_diff

Дробное дифференцирование с биномиальными весами оператора `(1 - B)^d`, AFML гл. 5. Для таблиц задавайте `columns`, чтобы сохранить остальные поля. Подбирайте `d` на истории обучения и применяйте выбранное значение к последующим наблюдениям с достаточным контекстом. [`frac_diff.py`](../src/quantfalcon/frac_diff.py)

- `get_weights(d, size)` возвращает `size` коэффициентов в порядке лагов от 0 до `size - 1`.
- `get_weights_ffd(d, thres=1e-5)` возвращает веса до первого коэффициента, модуль которого меньше `thres`.
- `frac_diff_ffd(series, d, thres=1e-5, *, columns=None)` применяет окно фиксированной ширины. Возвращает результат того же табличного типа или массив. Для начальных строк с недостаточной историей результат отсутствует.
- `frac_diff(series, d, thres=0.01, *, columns=None)` использует расширяющееся окно. `thres` регулирует допустимую потерю суммарного веса на начальных наблюдениях.
- `MinDResult(d, pvalue, corr)` хранит подобранный порядок, p-value теста и корреляцию между преобразованным и исходным рядом.
- `find_min_d(series, adf_pvalue=0.05, *, adf_test=None, d_grid=None, thres=0.01, column=None)` возвращает `MinDResult` для наименьшего `d` из сетки, проходящего ADF. Передайте обязательный для расчёта `adf_test(values) -> p_value`, например `lambda values: adfuller(values)[1]` из statsmodels. `column` выбирает ряд из таблицы. Если подходящего `d` в сетке нет, все поля результата равны `None`.

```python
from quantfalcon.frac_diff import frac_diff_ffd

features = frac_diff_ffd(close, d=0.4, thres=1e-3, columns=["close"])
```

## cross_validation

Компоненты purging и embargo из AFML §7.4. Для таблицы признаков передайте отсортированный уникальный `timestamp` и соответствующий `t1`. Для позиционного режима `t1` задаёт конец каждого события целочисленной позицией. Purging исключает пересечения интервалов обучения и теста, включая касание границ. Embargo исключает наблюдения после тестового блока. Разбиения используют интервалы меток, поэтому для последней хронологической проверки отдельно отложите holdout. [`cross_validation.py`](../src/quantfalcon/cross_validation.py)

- `PurgedKFold(n_splits=5, t1=None, embargo_pct=0.0, timestamp_col='timestamp', t1_end_col='t1')` настраивает непрерывные фолды. `embargo_pct` задаёт долю полной длины выборки. `timestamp_col=None` выбирает позиционную шкалу.
  - `get_n_splits(X=None, y=None, groups=None)` возвращает число фолдов.
  - `split(X, y=None, groups=None, t1=None)` возвращает итератор пар массивов позиций `(train, test)`. Переданный здесь `t1` заменяет интервалы конструктора.

```python
from quantfalcon.cross_validation import PurgedKFold

training = labels.join(events.select("timestamp", "t1"), on="timestamp")
training = training.join(close.cast({"timestamp": training.schema["timestamp"]}), on="timestamp")
training = training.sort("timestamp")
intervals = training.select("timestamp", "t1")
X = training.select("timestamp", "close")
y = training["bin"]
cv = PurgedKFold(n_splits=3, t1=intervals, embargo_pct=0.01)
train_rows, test_rows = next(cv.split(X))
```

В примере CV `X` содержит цену как иллюстративный признак на началах событий, а `intervals` выровнена по `X`. При объединении приводите временные ключи к одному типу Polars, включая единицу измерения `ms`, `us` или `ns`.

## cpcv

Комбинаторная перекрёстная проверка с purging, AFML гл. 7 и §12.4. Каждый сплит проверяет `n_test_groups` из `n_groups` последовательных групп. Несколько вневыборочных траекторий собираются из предсказаний для всех комбинаций. Расчёт P&L на траектории выполняется после объединения предсказаний. [`cpcv.py`](../src/quantfalcon/cpcv.py)

- `make_t1(index, horizon, *, timestamp_col='timestamp', end_col='t1')` возвращает начало и конец фиксированного горизонта по позициям. На хвосте конец ограничивается последней строкой. Для полного горизонта отфильтруйте хвост отдельно.
- `CombinatorialPurgedCV(n_groups, n_test_groups, embargo_pct=0.0, t1=None, embargo_anchor='label_end', min_train_size=1, timestamp_col='timestamp', end_col='t1')` задаёт разбиения. `embargo_anchor='label_end'` отсчитывает embargo от конца тестовых меток, `'test_end'` — от конца тестового блока. `min_train_size` задаёт минимальный допустимый объём обучения после исключений. Передавайте `t1`, чтобы учесть реальные интервалы меток.
  - `get_n_splits(X=None, y=None, groups=None)` возвращает число симуляций `C(n_groups, n_test_groups)`.
  - `get_n_paths()` возвращает число траекторий `C(n_groups - 1, n_test_groups - 1)`.
  - `split(X, y=None, groups=None, t1=None)` возвращает итератор пар позиционных train/test индексов.
  - `build_paths(X, t1=None)` возвращает `CPCVPaths`. Геометрия траекторий определяется группами.
- `CPCVPaths(is_test, paths, path_folds, index, n_sims, n_paths)` содержит маску тестов по симуляциям, матрицу `paths` с ID симуляции для каждой строки траектории, расположение фолдов и исходную шкалу.
  - `combine(pred)` собирает значения массива с первыми осями `(наблюдение, симуляция)` в массив `(наблюдение, траектория, ...)`.
  - `to_frame(pred)` формирует `DataFrame` со шкалой `index` и столбцами предсказаний траекторий из двумерного `pred`.

```python
from quantfalcon.cpcv import CombinatorialPurgedCV

cpcv = CombinatorialPurgedCV(6, 2, t1=intervals, embargo_pct=0.01)
splits = list(cpcv.split(X))
path_map = cpcv.build_paths(X)
```

## ensemble

Bagging с последовательным bootstrap по перекрывающимся событиям, AFML гл. 4 и 6. При работе с `DataFrame` служебная временная метка используется для выравнивания. Для последовательного режима передавайте `t1` даже внутри CV. OOB-оценка опирается на строки, отсутствовавшие в соответствующих bags. Для проверки хронологических эффектов используйте purged CV. [`ensemble.py`](../src/quantfalcon/ensemble.py)

- `SequentialBootstrapBagging(base_factory, n_estimators=10, sequential=True, max_samples=None, seed=0, oob_score=False, timestamp_col='timestamp')` собирает классификаторы. Фабрика возвращает новый оцениватель при каждом вызове. `max_samples` задаёт число выборок на bag, а `sequential=False` включает обычный bootstrap. `oob_score=True` сохраняет OOB-оценку.
  - `fit(X, y, t1=None, sample_weight=None)` обучает ансамбль и возвращает `self`. `y` и веса могут быть массивами, `Series` или одноцелевыми таблицами с временным ключом.
  - `predict_proba(X)` возвращает массив средних вероятностей в порядке `classes_`, если базовые оцениватели поддерживают вероятности.
  - `predict(X)` возвращает классы из средних вероятностей или голосования.
  - `score(X, y, sample_weight=None)` возвращает долю верных классификаций с учётом весов.
  - `get_params(deep=True)` возвращает параметры конструктора для совместимого интерфейса оценивателя.
  - `set_params(**params)` обновляет параметры и возвращает `self`.

```python
from sklearn.tree import DecisionTreeClassifier
from quantfalcon.ensemble import SequentialBootstrapBagging

bag = SequentialBootstrapBagging(lambda: DecisionTreeClassifier(max_depth=3, random_state=7))
bag.fit(X, y, t1=intervals)
```

## feature_importance

Важность признаков и ортогонализация, AFML гл. 8. Для MDA и SFI передавайте оценку и разбиения, подходящие временным меткам задачи. Выберите признаки до преобразования в числовую матрицу. PCA для валидации обучается внутри каждого обучающего фолда. [`feature_importance.py`](../src/quantfalcon/feature_importance.py)

- `Estimator` описывает интерфейс `fit(X, y, sample_weight=None)` и `predict(X)` для оценок по меткам. Для `scoring='neg_log_loss'` оцениватель должен предоставлять `predict_proba(X)` и `classes_` в порядке вероятностных столбцов.
- `mdi_from_matrix(imp, names=None)` принимает матрицу `(деревья, признаки)` и возвращает нормированную MDI по признакам. `names` задаёт названия и порядок колонок. Нулевые и пропущенные оценки исключаются из среднего по признаку. Конечные `mean` в сумме равны единице. Книга рекомендует один рассматриваемый признак на разбиение для MDI. В scikit-learn настройка `max_features=1` задаёт размер случайного поднабора при поиске разбиения. Листинг 8.2. [RandomForestClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html)
- `mda(model_factory, X, y, cv, sample_weight=None, scoring='accuracy', n_repeats=1, seed=0, *, fold_sample_weight=None, relative=False)` обучает свежий экземпляр внутри фолда и отдельно перемешивает каждый наблюдаемый признак на тестовых строках. По умолчанию важность равна `score_base - score_permuted`. С `scoring='neg_log_loss', relative=True` она равна `(loss_permuted - loss_base) / loss_permuted`, как в листинге 8.3. Функция усредняет перестановки внутри фолда, затем одинаково взвешивает фолды. Отрицательный MDA означает, что перестановка в среднем улучшила тестовую оценку.
- `sfi(model_factory, X, y, cv, sample_weight=None, scoring='accuracy', *, fold_sample_weight=None)` обучает свежий оцениватель на одном признаке за раз. `mean` показывает абсолютную тестовую оценку модели на этом признаке. Полноразмерная модель обучается на тех же фолдах для ориентира. При отрицательном log loss лучше значение ближе к нулю. Листинг 8.4.

MDA и SFI возвращают `(baseline, importance)`. `baseline` — массив оценок полноразмерной модели в порядке `cv.split(X)`. `importance` — таблица Polars `feature`, `mean`, `std`. `std` — стандартная ошибка среднего по фолдам для MDA и SFI или по деревьям для MDI. При одной доступной оценке она имеет значение `NaN`. Перекрывающиеся фолды и зависимые деревья ограничивают статистическую интерпретацию этой ошибки.

`scoring` принимает `accuracy`, `neg_log_loss` или функцию `(y_true, y_pred, sample_weight) -> float`, где больший результат лучше. Для отрицательного log loss вероятности отсутствующих в обучающем фолде классов считаются нулевыми, а вероятность истинного класса ограничивается интервалом `[eps, 1-eps]` перед логарифмированием. `sample_weight` задаёт один массив по всем событиям. Для событий с общими интервалами передайте вместо него `fold_sample_weight(train_rows, test_rows) -> (w_train, w_test)`. Веса проверяются в порядке строк. `None` для одной стороны означает равный вес. Нулевая сумма тестовых весов даёт предупреждение и `NaN` для встроенного скоринга. Рассчитайте тренировочные веса только по тренировочным событиям, чтобы метки теста не влияли на обучение.

MDI описывает разбиения уже обученного ансамбля. MDA показывает зависимость текущей модели от признака при наличии остальных столбцов, а SFI оценивает самостоятельную предсказательную силу. Взаимозаменяемые признаки могут разделить важность MDI и снизить индивидуальный MDA. SFI не учитывает взаимодействие признаков. Сравнивайте ранги и устойчивость внутри одного метода и разбиения. При исследовании коррелирующих колонок применяйте PCA, обученную внутри train-фолда, или отдельный анализ групп признаков.

- `OrthogonalFeatures(variance_threshold=0.95)` хранит обученное стандартное масштабирование и PCA. `variance_threshold` задаёт требуемую объяснённую дисперсию.
  - `fit(X, y=None)` оценивает параметры на `X` и возвращает `self`.
  - `transform(X)` применяет сохранённое преобразование к тем же признакам в согласованном порядке.
  - `fit_transform(X, y=None)` обучает и преобразует одну переданную выборку.
- `orthogonal_features(X, variance_threshold=0.95)` возвращает `(projection, eigenvalues, eigenvectors)` за один вызов. Для входа Polars все три результата — таблицы, для NumPy проекция остаётся массивом.

```python
from quantfalcon.feature_importance import OrthogonalFeatures

pca = OrthogonalFeatures(variance_threshold=0.95).fit(train_features)
test_projection = pca.transform(test_features)
```

## fit

- `fit_model(model, X, y, sample_weight=None)` обучает переданный объект и возвращает `None`. В обычный оцениватель веса передаются напрямую, в scikit-learn `Pipeline` — последнему шагу как `<step>__sample_weight`. Адаптер соответствует идее `MyPipeline` из AFML §9.4. [`fit.py`](../src/quantfalcon/fit.py)

```python
from quantfalcon.fit import fit_model

fit_model(model, train_features, y_train, sample_weight=train_weights)
```

## tuning

Подбор гиперпараметров на общих purged CV-фолдах, AFML гл. 9. `model_factory(**params)` создаёт независимый оцениватель на фолд. `timestamp_col` исключается из признаков и служит для выравнивания табличных входов. Для `scoring=None` используется accuracy. Результат задаёт параметры для следующего обучения. [`tuning.py`](../src/quantfalcon/tuning.py)

- `SearchResult(best_params, best_score, results)` хранит параметры и средний балл победителя, а также таблицу кандидатов с `mean_score` и `std_score`.
- `cv_score(model_factory, params, X, y, cv, sample_weight=None, scoring=None, *, timestamp_col='timestamp')` возвращает среднее и стандартное отклонение оценок по фолдам с `ddof=0`.
- `grid_search(model_factory, param_grid, X, y, cv, sample_weight=None, scoring=None, *, timestamp_col='timestamp')` перебирает декартово произведение списков `param_grid` и возвращает `SearchResult`.
- `randomized_search(model_factory, param_distributions, n_iter, X, y, cv, sample_weight=None, scoring=None, seed=0, *, timestamp_col='timestamp')` равновероятно выбирает значения из списков с возвращением. `n_iter` задаёт число комбинаций, `seed` — воспроизводимость.

```python
from sklearn.tree import DecisionTreeClassifier
from quantfalcon.tuning import grid_search

result = grid_search(DecisionTreeClassifier, {"max_depth": [2, 4], "random_state": [7]}, X, y, cv)
```

## bet_sizing

Вероятности, прогнозы и размер позиции, AFML гл. 10. Числовые векторные функции принимают массивы или `Series`, а для табличных интервалов служат явные ключи. [`bet_sizing.py`](../src/quantfalcon/bet_sizing.py)

- `prob_bet_size(prob, side=None, num_classes=2)` преобразует вероятности через нормальное распределение в сигнал `[-1, 1]`. Базовая вероятность равна `1 / num_classes`. `side` умножает сигнал на сторону прогноза.
- `sigmoid_bet_size(w, x)` возвращает `x / sqrt(w + x**2)` для прогноза относительно текущей цены. Поддерживает скаляр и вектор.
- `calibrate_sigmoid_width(x, m_star)` вычисляет `w`, при котором положительному `x` соответствует целевой размер `0 < m_star < 1`.
- `target_position(w, forecast, market_price, max_position)` масштабирует сигмоиду до `max_position` единиц и округляет к нулю.
- `limit_price(target, current, forecast, w, max_position)` возвращает средний порог цены для перехода между целочисленными позициями. При отсутствии заявки или достижении предельной позиции возвращает `NaN`.
- `average_active_signals(signals, t1, index=None, *, timestamp_col='timestamp', signal_col='signal', end_col='t1')` усредняет сигналы по активным интервалам `[start, end)` и возвращает таблицу времён и сигнала. `index` задаёт шкалу, если нужна собственная.
- `discretize_signal(signal, step)` округляет сигнал до ближайшей ступени размера `step` и ограничивает итог диапазоном `[-1, 1]`.

```python
from quantfalcon.bet_sizing import discretize_signal, prob_bet_size

size = discretize_signal(prob_bet_size([0.60, 0.75], side=[1, -1]), step=0.1)
```

## pbo

Вероятность переобучения бэктеста (PBO) по комбинаторно-симметричной проверке CSCV, AFML §11.6. Соберите матрицу выровненных периодических доходностей всех вариантов. Один столбец представляет один вариант, одна строка — один и тот же период для всех вариантов. [`pbo.py`](../src/quantfalcon/pbo.py) · [Bailey et al., *The Probability of Backtest Overfitting*](https://escholarship.org/uc/item/4w1110bb)

- `probability_of_backtest_overfitting(performance_matrix, n_partitions=16, performance=None, *, timestamp_col=None)` разбивает матрицу на чётное число равных блоков и ранжирует победителя IS на каждой симметричной OOS-части. Число периодов должно делиться на `n_partitions`. Нужны как минимум два варианта и две строки в блоке. `performance` принимает матрицу блока и возвращает по оценке на столбец. По умолчанию используется коэффициент Шарпа. `timestamp_col` для `DataFrame` исключается из числовой матрицы. Результат — `PBOResult`.
- `PBOResult(pbo, logits, n_combinations)` хранит долю разбиений с `logit <= 0`, массив логитов относительного ранга и число комбинаций.

```python
from quantfalcon.pbo import probability_of_backtest_overfitting

pbo = probability_of_backtest_overfitting(aligned_returns, n_partitions=4)
```

## stats

Статистики бэктеста, AFML гл. 14. Для PSR, DSR и MinTRL передавайте Sharpe в единицах одного периода, а `skew` и `kurtosis` оценивайте по периодическим доходностям. `kurtosis=3` означает эксцесс ноль. [`stats.py`](../src/quantfalcon/stats.py) · [Bailey и López de Prado, *The Deflated Sharpe Ratio*](https://doi.org/10.3905/jpm.2014.40.5.094)

- `sharpe_ratio(returns, periods_per_year=252.0, *, annualize=True)` возвращает среднее, делённое на выборочное стандартное отклонение. При `annualize=True` применяет множитель `sqrt(periods_per_year)`. Используйте частоту, соответствующую календарному ряду P&L.
- `probabilistic_sharpe_ratio(sr_hat, sr_benchmark, n_obs, skew=0.0, kurtosis=3.0)` оценивает вероятность превышения заданного Sharpe с поправкой на длину ряда и его высшие моменты.
- `expected_max_sharpe(n_trials, var_sr)` приближает ожидаемый максимум Sharpe по числу независимых нормально распределённых оценок с дисперсией `var_sr`.
- `deflated_sharpe(sr_hat, n_trials, var_sr, n_obs, skew=0.0, kurtosis=3.0)` вычисляет PSR относительно ожидаемого максимума и возвращает `DeflatedSharpeResult`.
- `DeflatedSharpeResult(dsr, sr_hat, sr_star, n_trials, n_obs, skew, kurt)` хранит DSR, наблюдаемый Sharpe, скорректированный порог и использованные входы.
- `deflated_sharpe_ratio(sr_hat, n_trials, var_sr, n_obs, skew=0.0, kurtosis=3.0)` возвращает вероятность DSR как число.
- `min_track_record_length(sr_hat, sr_benchmark, skew=0.0, kurtosis=3.0, prob=0.95)` вычисляет необходимое число наблюдений при заданной вероятности `prob`.
- `hhi_concentration(returns)` вычисляет нормированный индекс Херфиндаля на долях величин ряда. При недостатке данных индекс не определён.
- `ReturnConcentration(positive, negative, time)` хранит концентрацию неотрицательных доходностей, отрицательных доходностей и числа наблюдений по периодам.
- `bet_timing(positions, *, timestamp_col='timestamp', position_col='position')` возвращает моменты закрытия или смены знака позиции. Последняя метка включается и для открытой позиции.
- `holding_period(positions, *, timestamp_col='timestamp', position_col='position')` возвращает взвешенную закрытым объёмом длительность позиции в днях. Учитывает частичное закрытие. Без закрытий возвращает `NaN`.
- `return_concentration(returns, freq=None, *, timestamp_col='timestamp', return_col='return')` возвращает `ReturnConcentration`. `freq` задаёт ширину календарного интервала для временной концентрации.
- `drawdown_time_under_water(pnl, dollars=False, *, timestamp_col='timestamp', pnl_col='pnl')` возвращает пару таблиц с глубиной просадки `dd` и временем восстановления `tuw` в годах по 365,25 дня. Для относительной просадки подайте положительную кривую капитала. При `dollars=True` глубина измеряется в денежных единицах. Финальная незакрытая просадка входит в `dd`.

```python
from quantfalcon.stats import probabilistic_sharpe_ratio, sharpe_ratio

sr = sharpe_ratio(periodic_returns, annualize=False)
psr = probabilistic_sharpe_ratio(sr, 0.0, len(periodic_returns), skew=0.1, kurtosis=4.0)
```

## trials

Реестр вариантов исследования для PBO и DSR. Все ряды конечны и имеют одинаковую длину для сравнений. Выравнивание позиционное, поэтому одинаковая календарная шкала обеспечивается до регистрации. Храните все варианты отбора, чтобы число попыток отражало проведённый поиск. [`trials.py`](../src/quantfalcon/trials.py)

- `PolarsSeriesLike` описывает вход с атрибутом `dtype` и методами `null_count()` и `to_numpy()`.
- `TrialRecord(name, params, returns)` хранит уникальное имя в рамках реестра, параметры и неизменяемую копию одномерных доходностей `float64`.
  - `params_dict()` возвращает копию словаря параметров.
  - `to_dict()` возвращает JSON-совместимый словарь версии 1.
  - `from_dict(data)` проверяет словарь и восстанавливает запись.
- `TrialRegistry()` создаёт упорядоченный реестр.
  - Свойство `n_trials` возвращает число попыток. Свойство `records` возвращает снимок записей кортежем.
  - `record(name, params, returns)` сохраняет запись и возвращает `TrialRecord`. Имя должно быть уникальным.
  - `performance_matrix()` возвращает NumPy-матрицу `(периоды, варианты)`. `performance_frame()` возвращает те же значения таблицей с названиями попыток.
  - `pbo(n_partitions=16)` возвращает `PBOResult` для зарегистрированных доходностей.
  - `deflated_sharpe(n_obs=None)` возвращает DSR лучшего по Sharpe варианта. По умолчанию `n_obs` берётся из длины его ряда.
  - `to_dict()` и `to_json()` сериализуют реестр в словарь или JSON. `from_dict(data)` и `from_json(text)` восстанавливают реестр с проверкой записи и имён.

```python
from quantfalcon.trials import TrialRegistry

trials = TrialRegistry()
trials.record("rule_a", {"window": 5}, aligned_returns["rule_a"])
trials.record("rule_b", {"window": 15}, aligned_returns["rule_b"])
pbo = trials.pbo(n_partitions=4)
```

## trading_rules

Испытание правил выхода на синтетических траекториях дискретного процесса Орнштейна — Уленбека, AFML §13.5. Входные цены должны относиться к регулярной сетке. Горизонт и период полураспада измеряются в шагах этой сетки. Результат сетки описывает смоделированные выходы до торговых издержек. [`trading_rules.py`](../src/quantfalcon/trading_rules.py)

- `OUFit(phi, sigma, half_life, n_obs)` хранит коэффициент AR(1), выборочное стандартное отклонение инноваций, период полураспада и число пар наблюдений. При `phi >= 1` период равен бесконечности, при `phi <= 0` он равен `NaN`.
- `ou_half_life(phi)` вычисляет `-log(2) / log(phi)` для `0 < phi < 1`.
- `ou_phi(half_life)` возвращает коэффициент `2**(-1 / half_life)` для положительного периода в шагах.
- `fit_ou(prices, forecast, *, method='covariance')` оценивает `OUFit` по одному ряду из трёх или более цен и уровню равновесия `forecast`. Метод `covariance` использует ковариационную формулу из AFML (13.7), `fixed` — регрессию отклонений от прогноза через начало координат, как в QuantOwl.
- `otr_grid(forecast, half_life, sigma=1.0, profit_taking=None, stop_loss=None, n_iter=100_000, max_hp=100, seed=0, start=0.0)` проверяет пары барьеров в единицах `sigma`. По умолчанию каждая ось содержит 21 уровень от 0 до 10. У каждой пары свой воспроизводимый поток случайных чисел. Выход наступает после первого строгого пересечения или `max_hp + 1` обновлений согласно примеру AFML 13.2. Таблица содержит `pt`, `sl`, `mean`, `std`, `sharpe`. `mean` и `std` измеряются в единицах цены, `sharpe` — их отношение без годовой нормализации.

```python
from quantfalcon.trading_rules import otr_grid

rules = otr_grid(0.5, 5, profit_taking=[1.0, 2.0], stop_loss=[1.0], n_iter=2_000, seed=7)
```

## strategy_risk

Риск стратегии в модели независимых ставок с двумя исходами, AFML гл. 15. `pt > 0` — прибыль, `sl < 0` — убыток, `p` — вероятность прибыльной ставки, `freq` — число ставок в год. [`strategy_risk.py`](../src/quantfalcon/strategy_risk.py)

- `binomial_sharpe(p, freq, pt=1.0, sl=-1.0)` вычисляет годовой Sharpe двухточечного распределения.
- `implied_precision(sl, pt, freq, target_sharpe)` решает уравнение для требуемой доли выигрышей при фиксированных исходах и частоте.
- `implied_frequency(sl, pt, p, target_sharpe)` возвращает положительную годовую частоту, достигающую целевого Sharpe, либо `NaN` при несовместимых входах.
- `probability_of_failure(returns, freq, target_sharpe)` оценивает долю выигрышей и средние исходы по ряду, затем вероятность недостижения целевого Sharpe. Реализация сохраняет масштаб `p * (1 - p)` нормального распределения из примера AFML 15.5.
- `mixture_returns(mu1, mu2, sigma1, sigma2, prob1, n_obs, seed=None)` генерирует перемешанную смесь двух нормальных распределений как `Series('return')`. Первая компонента даёт `round(n_obs * prob1)` элементов.

```python
from quantfalcon.strategy_risk import implied_precision

hit_rate_target = implied_precision(-0.02, 0.03, freq=100, target_sharpe=1.0)
```

## hrp

Hierarchical Risk Parity, AFML гл. 16. Для `DataFrame` имена активов задаются колонками матрицы и опциональным столбцом `asset` с именами строк. Для массива порядок активов позиционный. Подготавливайте конечные симметричные матрицы и положительные дисперсии. [`hrp.py`](../src/quantfalcon/hrp.py) · [López de Prado, *Building Diversified Portfolios that Outperform Out of Sample*](https://doi.org/10.3905/jpm.2016.42.4.059)

- `correlation_distance(corr, *, asset_col='asset')` возвращает матрицу `sqrt((1 - corr) / 2)` с тем же представлением осей.
- `distance_of_distances(dist, *, asset_col='asset')` возвращает евклидово расстояние между профилями расстояний из столбцов `dist`.
- `quasi_diagonalize(link)` возвращает порядок активов по листьям SciPy linkage.
- `hrp_weights(cov, corr=None, method='single', cluster_on='distance', *, asset_col='asset')` строит дерево, переупорядочивает активы и распределяет капитал рекурсивным делением с учётом дисперсии кластеров. `cluster_on='distance_of_distances'` использует второе преобразование расстояний. Возвращает веса с суммой 1, для `DataFrame` — столбцы имени актива и `hrp_weight`.

```python
import numpy as np
from quantfalcon.hrp import hrp_weights

allocation = hrp_weights(np.array([[0.04, 0.01], [0.01, 0.09]]))
```

## onc

Упрощённый Optimal Number of Clusters. Кластеризация выполняется для разных `k`, а максимальный средний silhouette по корреляционным расстояниям выбирает число кластеров. [`onc.py`](../src/quantfalcon/onc.py) · [Лопес де Прадо, *Machine Learning for Asset Managers*](https://www.cambridge.org/core/books/machine-learning-for-asset-managers/6D9211305EA2E425D33A9F38D0AE3545)

- `onc(corr, max_k=None, n_init=10, seed=0, *, asset_col='asset')` принимает симметричную корреляционную матрицу с единичной диагональю и минимум тремя переменными. `max_k` ограничивает число кластеров сверху, `n_init` задаёт число запусков k-means. Возвращает `ONCResult`.
- `ONCResult(labels, n_clusters, silhouette, scores, assets=None)` хранит метку каждого актива, выбранное число кластеров, итоговый средний silhouette, оценки по кандидатам и имена активов.
  - `to_frame(asset_col='asset', label_col='cluster')` возвращает назначения кластеров таблицей.
- `silhouette_scores(dist, labels)` возвращает оценку для каждого наблюдения по симметричной матрице неотрицательных расстояний и меткам кластеров.

```python
from quantfalcon.onc import onc

clusters = onc(correlation_matrix, max_k=3, seed=7).to_frame()
```

## structural_breaks

Тесты сдвигов и взрывной динамики, AFML гл. 17. Передавайте упорядоченный числовой ряд, сохраняя временное соответствие отдельно. `constant` выбирает детерминированные компоненты ADF (`nc`, `c`, `ct`, `ctt`). `lag` или `lags` задаёт число лагов первых разностей. Критический порог подбирается для конкретной модели и схемы проверки. [`structural_breaks.py`](../src/quantfalcon/structural_breaks.py)

- `cusum_test(series, exog=None)` строит CUSUM Брауна, Дёрбина и Эванса по рекурсивным остаткам. `exog` задаёт матрицу внешних регрессоров. Результат — `CusumResult`.
- `CusumResult(statistic, z, residuals, sigma, initial_size)` хранит ряд статистики, нормализованную шкалу, остатки, их оценку масштаба и размер начального окна.
- `csw_critical_value(lag, b=4.6)` возвращает порог `sqrt(b + log(lag))` для положительного разрыва `lag` между сравниваемыми наблюдениями.
- `chu_stinchcombe_white(series, reference=None, b=4.6)` вычисляет CUSUM на уровнях. Для `reference` задайте опорную позицию или оставьте автоматический выбор. Возвращает `CSWResult`.
- `CSWResult(statistic, critical, reject, reference)` хранит статистику, критические значения, признаки отклонения и опорные позиции.
- `adf_stat(series, lag, constant='c')` возвращает ADF t-статистику для одного окна.
- `sadf(series, min_length, lags=1, constant='c')` для каждого конца окна берёт максимум ADF по допустимым началам. `min_length` ограничивает минимальное окно.
- `sadf_null_quantiles(n_obs, min_length, lags=1, constant='c', quantiles=(0.9, 0.95, 0.99), n_sim=1000, seed=None)` симулирует критические значения при случайном блуждании. Возвращает две таблицы с поточечными квантилями по `end` и квантилями максимума по всей траектории.
- `qadf(series, min_length, lag, q=0.95, constant='c', v=None)` вычисляет квантиль `q` ADF по окнам. При `v` возвращает также разницу верхнего и нижнего квантилей `q ± v`.
- `cadf(series, min_length, lag, q=0.95, constant='c')` усредняет ADF по окнам со значением не ниже квантиля `q`.
- `smt(series, min_length, kind='poly1', phi=0.0)` строит статистику суб- и супермартингального теста. `kind` выбирает `poly1` (квадратичный тренд уровней), `poly2` (квадратичный тренд логарифма уровней), `exp` (линейный тренд логарифма уровней) или `power` (логарифм уровней от логарифма времени). `phi` регулирует штраф за длину окна.
- `chow_dfc(series, tau)` возвращает статистику Дики — Фуллера для одной доли предполагаемого сдвига `tau`.
- `sdfc(series, tau0=0.15)` перебирает положения сдвига и возвращает `SDFCResult` для максимальной статистики. `tau0` ограничивает крайние доли ряда.
- `SDFCResult(statistic, break_index, breaks, dfc)` хранит максимум, позицию сдвига, проверенные позиции и их статистики.

```python
from quantfalcon.structural_breaks import sadf, sadf_null_quantiles

explosiveness = sadf(log_prices, min_length=24, lags=1)
pointwise, maximum = sadf_null_quantiles(len(log_prices), 24, n_sim=100, seed=7)
```

## entropy

Дискретные признаки и оценки энтропии, AFML гл. 18. Передавайте последовательности символов без пропусков. Для квантильного кодирования в CV задавайте обучающий `reference`, чтобы границы корзин не зависели от тестовой выборки. [`entropy.py`](../src/quantfalcon/entropy.py)

- `plug_in_entropy(message, word_length=1)` оценивает энтропию по эмпирическим частотам перекрывающихся слов, в битах на символ.
- `lempel_ziv_parse(message)` строит словарь неповторяющихся фраз Лемпеля — Зива и возвращает список кортежей исходных символов.
- `lempel_ziv_entropy(message)` возвращает нормированную по размеру словаря оценку в стиле LZ78, дополнение к разбору фраз из AFML.
- `kontoyiannis_entropy(message, window=None)` оценивает энтропию в битах на символ по длинам совпадений, с растущим или фиксированным прошлым окном.
- `encode_binary(returns)` кодирует положительную доходность единицей и отрицательную нулём. Нулевые наблюдения пропускаются, поэтому длина может измениться.
- `encode_quantile(returns, n_bins, reference=None)` присваивает коды квантильных корзин по границам `reference` или самого ряда.
- `encode_sigma(returns, sigma)` присваивает коды корзин фиксированной ширины `sigma` в единицах доходности.

```python
from quantfalcon.entropy import encode_binary, plug_in_entropy

bits_per_symbol = plug_in_entropy(encode_binary(periodic_returns), word_length=2)
```

## microstructure

Спред, волатильность, влияние заявок и дисбаланс объёма, AFML гл. 19. Пары рядов сопоставляются позиционно. Выберите объём в одинаковых единицах и учитывайте, что оценённые регрессией коэффициенты меняются при смене масштаба. [`microstructure.py`](../src/quantfalcon/microstructure.py)

- `tick_rule(prices)` возвращает `+1` для роста цены и `-1` для снижения. При равной цене переносит предыдущий знак.
- `roll_measure(prices)` оценивает полный эффективный спред по отрицательной последовательной ковариации изменений цен.
- `becker_parkinson_volatility(high, low, sl=1)` возвращает ряд оценок волатильности по максимумам и минимумам. `sl` задаёт длину сглаживания.
- `corwin_schultz_spread(high, low, sl=1)` возвращает ряд оценок спреда как долю цены по максимумам и минимумам последовательных баров.
- `kyle_lambda(prices, signed_volume)` оценивает наклон OLS без свободного члена для изменения цены от подписанного объёма. `kyle_lambda_tstat(prices, signed_volume)` возвращает пару из наклона и t-статистики.
- `amihud_illiquidity(returns, dollar_volume, method='regression')` возвращает оценку неликвидности через регрессию абсолютной доходности на денежный оборот. Вариант `method='ratio'` использует среднее отношение.
- `hasbrouck_lambda(bar_close, signed_root_dollar_volume)` оценивает наклон для изменения логарифма цены от подписанного корня оборота. `hasbrouck_lambda_tstat(bar_close, signed_root_dollar_volume)` также возвращает t-статистику.
- `signed_root_dollar_volume(prices, volumes, signs, bar_ids)` суммирует `sign * sqrt(price * volume)` по целочисленным ID баров и возвращает массив агрегатов.
- `bulk_volume_classification(prices, volume, sigma=None)` возвращает массив долей покупок по CDF нормального распределения. Без `sigma` масштаб оценивается по предыдущим изменениям цены, а при недостаточной истории доля равна `0.5`.
- `vpin(prices, volume, bucket_volume, n_window, sigma=None)` делит объём пропорционально по равным корзинам и возвращает скользящий нормированный абсолютный дисбаланс. `n_window` измеряется в корзинах. Последняя незавершённая корзина отбрасывается.

```python
from quantfalcon.microstructure import roll_measure, vpin

spread = roll_measure(bars["close"])
imbalance = vpin(ticks["price"], ticks["volume"], bucket_volume=20, n_window=30)
```

## monte_carlo

Опыт с последовательным bootstrap, AFML §4.5.4 и примеры 4.7–4.9. Генератор для каждой попытки зависит от общего seed и `trial_id`, поэтому порядок результатов детерминирован при фиксированном seed. При нескольких процессах определяйте функции на уровне модуля и ставьте вызов под `if __name__ == '__main__':`. [`monte_carlo.py`](../src/quantfalcon/monte_carlo.py)

- `run_trials(func, n_iter, seed=0, num_threads=1, **kwargs)` вызывает `func(rng, **kwargs)` для каждой попытки. `func` возвращает словарь одинаковых именованных скалярных метрик. Результат — `DataFrame` с `trial_id`, `seed` и метриками.
- `random_t1(n_obs, n_bars, max_h, seed=None)` генерирует начала среди `n_bars` позиций и целочисленные горизонты от `1` до `max_h - 1`. Возвращает `start`, `t1`. Для повторного начала сохраняется последний сгенерированный горизонт. `seed` принимает также `np.random.Generator`.
- `bootstrap_uniqueness_trial(rng, n_obs, n_bars, max_h)` выполняет один эксперимент и возвращает `std_u` для обычного bootstrap и `seq_u` для последовательного.
- `bootstrap_uniqueness_mc(n_obs=10, n_bars=100, max_h=5, n_iter=10000, seed=0, num_threads=1)` запускает серию экспериментов и возвращает итоговую таблицу с обеими оценками на попытку.

```python
from quantfalcon.monte_carlo import bootstrap_uniqueness_mc

result = bootstrap_uniqueness_mc(n_iter=100, seed=7)
```

## parallel

Разбиение независимых операций по строкам, AFML гл. 20. При активации нескольких процессов `func` размещается на уровне модуля, а точка входа программы защищается `if __name__ == '__main__':`. Для расчётов с памятью о предыдущем наблюдении предусмотрите контекст на границах или используйте целый ряд. [`parallel.py`](../src/quantfalcon/parallel.py)

- `lin_parts(num_atoms, num_threads)` возвращает границы примерно равных непрерывных частей для линейной стоимости работы.
- `nested_parts(num_atoms, num_threads, upper_triangle=False)` возвращает границы частей с примерно равной стоимостью квадратичной работы. `upper_triangle` меняет направление треугольника.
- `mp_polars_obj(func, atoms, num_threads=1, linear=True, **kwargs)` вызывает `func(molecule=chunk, **kwargs)` и объединяет таблицы или ряды в исходном порядке частей. `num_threads` здесь означает число процессов, значение `<= 0` выбирает доступное число CPU. Для `Series` из части должен вернуться один элемент на исходную строку. `linear=False` выбирает `nested_parts`.

```python
import polars as pl
from quantfalcon.parallel import mp_polars_obj


def square(*, molecule):
    return molecule * molecule


if __name__ == "__main__":
    squared = mp_polars_obj(square, pl.Series("x", [1, 2, 3, 4]), num_threads=2)
```

## jit

Декораторы численных ядер на Numba. Оба возвращают скомпилированный callable с кэшем и снятием GIL. Для первой специализации аргументов требуется компиляция. Определяйте функции в `.py`-файле, чтобы Numba могла найти исходник и разместить кэш. [`jit.py`](../src/quantfalcon/jit.py) · [Руководство Numba](https://numba.readthedocs.io/en/stable/user/jit.html)

- `jit(func)` компилирует NumPy-совместимый код в режиме `nopython`.
- `pjit(func)` дополнительно разрешает параллельную оптимизацию Numba, например циклы `prange` по независимым итерациям.

```python
import numpy as np
from quantfalcon.jit import jit


@jit
def squared_sum(values):
    return (values ** 2).sum()


assert squared_sum(np.array([1.0, 2.0])) == 5.0
```

## utils

Утилиты согласования временных меток Polars. [`utils.py`](../src/quantfalcon/utils.py)

- `as_datetime_series(index)` преобразует совместимый `Object` с `datetime` в Polars `Datetime`. Нормализует совместимые aware-метки в UTC при разных зонах. Неподдерживаемые типы или смесь aware и naive возвращаются как исходный ряд.
- `index_tz(index)` возвращает имя зоны `Datetime` после попытки нормализации, иначе `None`.
- `tz_mismatch_message(a, b, a_name, b_name)` возвращает пояснение при смешении aware и naive, иначе `None`. Имена используются в сообщении.

```python
from quantfalcon.utils import index_tz

timezone = index_tz(close["timestamp"])
```

## visualization

Фигуры Plotly показывают уже рассчитанные результаты. Модуль загружает Plotly при создании графика. Результат функции можно вывести через `fig.show()` или сохранить `fig.write_html(path)`. [`visualization.py`](../src/quantfalcon/visualization.py) · [Plotly для Python](https://plotly.com/python/)

- `format_value(value)` форматирует скаляр для HTML-отчёта.
- `html_table(title, rows)` строит HTML-таблицу из пар `(название, значение)` и экранирует пользовательский текст.
- `pbo_distribution(result, *, title=None)` рисует распределение CSCV логитов и показывает значение `PBOResult.pbo`.
- `deflated_sharpe_comparison(results, *, title=None)` сравнивает наблюдаемый `sr_hat` и скорректированный порог `sr_star` из одного или нескольких `DeflatedSharpeResult`.
- `monte_carlo_histogram(frame, columns=('std_u', 'seq_u'), *, title=None)` накладывает гистограммы выбранных числовых колонок Monte Carlo.
- `bar_frequency_plot(bars, *, span=20, time_col='timestamp', title=None)` показывает число баров и рекурсивное EW-среднее по дням UTC. Промежуточные дни без баров получают ноль. AFML, рис. 2.1.
- `triple_barrier_plot(close, event, pt_sl=(1.0, 1.0), *, vertical_time=None, time_col='timestamp', price_col='close', title=None)` отображает одно завершённое событие. Передайте одну строку `get_events`, фактические множители PT и SL и, при наличии, исходную вертикальную границу. AFML, рис. 3.1.
- `fractional_order_plot(diagnostics, *, adf_col='pvalue', critical_value=None, chosen=None, title=None)` рисует ADF и корреляцию с исходным рядом по сетке `d`. Вход содержит `d`, `corr` и выбранный столбец ADF. Для `pvalue` рисуется порог 0,05, для τ-статистики передайте подходящее значение в её единицах. `chosen` принимает `MinDResult`. AFML, рис. 5.5.
- `cpcv_path_plot(paths, *, title=None)` строит тепловую карту матрицы `CPCVPaths.path_folds`. Ячейка показывает симуляцию, которая поставляет тестовую группу для данной траектории. AFML, рис. 12.2.
- `equity_drawdown_plot(curve, *, time_col='timestamp', title=None)` показывает `equity`, опциональную `baseline_equity` и просадку. Входной `drawdown` содержит неотрицательные доли, на графике они откладываются вниз.
- `drawdown_histograms(drawdowns, time_under_water, *, dollars=False, title=None)` строит две гистограммы по таблицам `dd` и `tuw` из `drawdown_time_under_water`. `dollars` задаёт единицы глубины, длительность выражена в годах. AFML, рис. 14.1.
- `mdi_plot(importance, *, title=None)` показывает нормированные доли MDI и линию равного распределения `1 / p`, где `p` — число признаков. `importance` содержит `feature`, `mean`, `std` из `mdi_from_matrix`.
- `mda_plot(importance, *, title=None, relative=False)` показывает падение оценки после перестановки с нулевой линией. Передайте `relative=True`, если MDA рассчитан с `relative=True`, чтобы ось и подсказки выражали доли в процентах. Знаки входных оценок сохраняются.
- `sfi_plot(importance, *, title=None, baseline=None)` показывает абсолютные тестовые оценки одномерных моделей. `baseline` — необязательный полноразмерный ориентир в тех же единицах, например средний `sfi_neg_log_loss` по фолдам.

Горизонтальные отрезки MDI, MDA и SFI показывают `±std` в масштабе соответствующего графика. Если ошибка неизвестна, отрезок опускается. Для отсутствующей оценки сохраняется подпись признака.

```python
from quantfalcon.visualization import pbo_distribution

fig = pbo_distribution(pbo)
fig.write_html("pbo.html")
```

## binance

Подготовка публичных файлов Binance Spot. [`binance.py`](../src/quantfalcon/binance.py) · [Официальная спецификация Binance](https://github.com/binance/binance-public-data#spot)

- `extract_spot_archive(archive, output_dir, *, checksum=None) -> Path` проверяет SHA‑256 ZIP при наличии контрольной суммы и извлекает единичный CSV в файл с именем ZIP и расширением `.csv`. `checksum` принимает строку с hex SHA‑256 или путь к опубликованному файлу `.CHECKSUM`. Готовый CSV атомарно заменяет существующий файл после успешного извлечения.
- `scan_spot_trades(paths, *, kind='aggTrades') -> pl.LazyFrame` лениво читает CSV без заголовков. `paths` принимает один путь или последовательность путей. `kind` выбирает `aggTrades` либо `trades`. Выход содержит `timestamp` в UTC и микросекундах, `trade_id`, `price`, `volume` в базовой валюте и `is_buyer_maker`. Временные значения вне поддерживаемых диапазонов представлены пропуском. Для полной хронологии сортируйте по времени и ID. Пересекающиеся архивы сохраняют повторяющиеся строки до проверки вызывающим кодом.

```python
from quantfalcon.binance import extract_spot_archive, scan_spot_trades

csv = extract_spot_archive("LTCUSDT-aggTrades-2025-01-01.zip", "csv", checksum="LTCUSDT-aggTrades-2025-01-01.zip.CHECKSUM")
trades = scan_spot_trades(csv)
```

## research

Исследование одного спотового инструмента на завершённых стоимостных барах. Соединяет методы из глав 2–5, 7, 8, 12 и 14 с заданным протоколом исполнения. [`research.py`](../src/quantfalcon/research.py) · [Пошаговое исследование Binance](BINANCE.md)

- `ResearchConfig(holdout_start, calibration_days=7, bars_per_day=50, cusum_threshold=0.003, frac_d=0.4, frac_cutoff=0.001, vol_span=50, horizon_days=1.0, profit_take=1.0, stop_loss=1.0, n_groups=4, n_test_groups=2, embargo_pct=0.01, probability_threshold=0.5, fee_bps=10.0, slippage_bps=2.0, seed=42, jobs=1, criterion='gini', max_features='sqrt')` задаёт неизменяемые параметры эксперимента. `holdout_start` требует часового пояса, `calibration_days` измеряется в календарных днях UTC, `bars_per_day` задаёт целевую частоту баров, `cusum_threshold` измеряется в логарифмических приращениях. `frac_d` и `frac_cutoff` задают порядок и порог весов FFD, `vol_span` — ширину экспоненциального окна `get_daily_vol`, `horizon_days` — длительность по 24 часа, `profit_take` и `stop_loss` — множители волатильности. `n_groups`, `n_test_groups` и `embargo_pct` задают CPCV, `probability_threshold` — минимальную вероятность для принятия сигнала. Издержки `fee_bps` и `slippage_bps` указаны на сторону, `seed` фиксирует случайность леса, `jobs` задаёт число его потоков. `criterion` определяет критерий разбиения, `max_features` задаёт размер случайного поднабора столбцов. В примере Binance выбраны `entropy` и один признак.
- `ResearchResult(bar_threshold, calibration_end, bars, train_events, holdout_events, path_map, cpcv_probabilities, cpcv_equity, holdout_equity, holdout_trades, metrics)` хранит порог денежного оборота и конец калибровки, OHLCV, обучающие и отложенные события, матрицу `CPCVPaths`, оценки по путям, ряд капитала для каждого пути и holdout и записанные исполнения. Таблицы событий содержат время сигнала `timestamp`, `entry_time`, `t1`, тип барьера, признаки и метку `bin`. `holdout_events` содержит `probability`, `holdout_trades` добавляет цены закрытий и `net_return`. Кривые содержат `equity`, `position`, `net_return`, `drawdown`. `cpcv_equity` добавляет `path`, `holdout_equity` — `baseline_equity`. `metrics` содержит сравнение траекторий и первичного правила с итоговой доходностью, максимальной просадкой, годовой оценкой дневного Sharpe и числом UTC-дней и сделок.
- `run_research(trades, config) -> ResearchResult` принимает Polars `DataFrame` или `LazyFrame` со столбцами `timestamp` (`Datetime` UTC), уникальным `trade_id`, `price` и `volume`. Фиксирует порог на калибровочной истории, вычисляет признаки по закрытым барам, обучает модель внутри CPCV и на всей истории до holdout для отложенной оценки. Исполнение использует закрытие следующего бара и одну активную длинную позицию. Требует `quantfalcon[research]` и достаточную историю для прогрева, обеих меток и непустого holdout.
- `ResearchFeatureImportance(mdi, mda, sfi, baselines)` хранит три Polars-таблицы `feature`, `mean`, `std` и результаты полноразмерной модели по фолдам. `baselines` содержит `fold` с нулевой нумерацией, `train_size`, `test_size`, `mda_neg_log_loss` и `sfi_neg_log_loss`.
- `research_feature_importance(result, config, *, n_splits=4, n_repeats=5) -> ResearchFeatureImportance` рассчитывает важность признаков `log_return`, `momentum`, `daily_vol` и `ffd` из сквозного исследования. Передайте параметры того же прогона. Для MDI функция воспроизводит окончательный forest по всем событиям с `t1 < holdout_start`. MDA и SFI используют одни и те же четыре `PurgedKFold` по умолчанию с эмбарго из `config`. Веса атрибуции рассчитываются отдельно на обеих сторонах каждого фолда. MDA нормируется по log loss перестановки, SFI сравнивает модели с одним столбцом. Нужна история с достаточным количеством событий после purging и эмбарго.

```python
from datetime import datetime, timezone
from quantfalcon.binance import scan_spot_trades
from quantfalcon.research import ResearchConfig, research_feature_importance, run_research
from quantfalcon.visualization import mda_plot

config = ResearchConfig(
    datetime(2025, 1, 8, tzinfo=timezone.utc), calibration_days=3, bars_per_day=100,
    horizon_days=0.25, frac_cutoff=0.01, criterion="entropy", max_features=1,
)
result = run_research(scan_spot_trades(paths_to_daily_csvs), config)
importance = research_feature_importance(result, config)
mda_plot(importance.mda, relative=True).write_html("mda.html")
print(result.metrics)
```
