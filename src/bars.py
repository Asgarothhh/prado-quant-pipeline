from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass

import math

@dataclass(frozen=True, slots=True)
class Trade:
    """Одна исполненная сделка.

    Атрибуты:
        timestamp: Время исполнения. Допускаются любые монотонно неубывающие
            числовые показания таймера; обычно используются секунды с начала эпохи.
            Единица измерения ``interval`` в :func:`time_bars` должна совпадать с этой единицей.
        price: Цена исполнения. Должна быть строго положительной.
        size: Исполненный объём. Должен быть строго положительным.
    """

    timestamp: float
    price: float
    size: float


@dataclass(frozen=True, slots=True)
class Bar:
    """OHLCV-бар, агрегированный из непрерывной последовательности сделок.

    ``start_time`` и ``end_time`` — это временные метки первой и последней сделки,
    вошедшей в бар, для любого типа баров. Для :func:`time_bars` это означает, что
    бар охватывает подмножество своего временного интервала: границы интервала
    используются для определения того, *где* разбиваются бары, а не для выравнивания
    или дополнения временных меток.

    Атрибуты:
        start_time: Временная метка первой сделки в баре.
        end_time: Временная метка последней сделки в баре.
        open: Цена первой сделки.
        high: Максимальная цена сделки.
        low: Минимальная цена сделки.
        close: Цена последней сделки.
        volume: Сумма объёмов сделок.
        notional: Сумма ``price * size`` по всем сделкам.
        trade_count: Количество сделок в баре.
        vwap: ``notional / volume``, зажатое в диапазон ``[low, high]``. Ограничение
            диапазона сдвигает значение максимум на один-два младших бита: при суммировании
            ``price * size`` и последующем делении ошибка округления может вывести
            результат за пределы диапазона, даже если все сделки в баре прошли по одной
            цене, тогда как последующий код вправе опираться на строгое выполнение
            условия ``low <= vwap <= high``.
    """

    start_time: float
    end_time: float
    open: float
    high: float
    low: float
    close: float
    volume: float
    notional: float
    trade_count: int
    vwap: float


def dollar_bars(
    trades: Iterable[Trade],
    dollars_per_bar: float, 
    *,
    multiplier: float = 50.0,
    include_partial: bool = False
) -> list[Bar]:
    """Формирует бар каждые ``dollars_per_bar`` единиц стоимостного объёма (``price * size``).

    Завершённый бар имеет ``notional >= dollars_per_bar``, превышая порог не более
    чем на стоимостный объём сделки, которая этот порог сработала. Поскольку порог
    задаётся в денежном выражении, а не в количестве единиц, частота сэмплирования
    не смещается при изменении уровня цен и устойчива к сплитам и другим
    переопределениям количества.

    Аргументы:
        trades: Сделки, отсортированные по неубывающей временной метке.
        dollars_per_bar: Порог стоимостного объёма, по достижении которого бар закрывается.
        include_partial: Возвращать ли незавершённый хвостовой бар, даже если его
            стоимостный объём меньше ``dollars_per_bar``.

    Возвращает:
        Бары в хронологическом порядке. Пустой список, если ``trades`` пуст.

    Исключения:
        TypeError: Если ``dollars_per_bar`` не является вещественным числом или сделка
            не является объектом Trade.
        ValueError: Если ``dollars_per_bar`` не строго положительно или сделки некорректны.
    """

    if not math.isfinite(dollars_per_bar) or dollars_per_bar <= 0:
        raise ValueError("dollars_per_bar must be finite and positive")

    if not math.isfinite(multiplier) or multiplier <= 0:
        raise ValueError("multiplier must be finite and positive")

    threshold = float(dollars_per_bar)
    bars: list[Bar] = []

    start_time = end_time = None
    open_price = high = low = close = None

    volume = 0.0
    notional = 0.0
    price_volume_notional = 0.0
    trade_count = 0
    previous_timestamp = None

    def close_bar() -> Bar:
        return Bar(
            start_time=start_time,
            end_time=end_time,
            open=open_price,
            high=high,
            low=low,
            close=close,
            volume=volume,
            notional=notional,
            trade_count=trade_count,
            vwap=price_volume_notional / volume,
        )

    for index, trade in enumerate(trades):

        if not isinstance(trade, Trade):
            raise TypeError(f"Invalid trade at index {index}")

        timestamp = float(trade.timestamp)
        price = float(trade.price)
        size = float(trade.size)

        if not all(map(math.isfinite, (timestamp, price, size))):
            raise ValueError(f"Non-finite trade data at index {index}")

        if price <= 0 or size <= 0:
            raise ValueError(f"Invalid price or size at index {index}")

        if (
            previous_timestamp is not None
            and timestamp < previous_timestamp
        ):
            raise ValueError("Trades must be sorted by timestamp")

        previous_timestamp = timestamp

        dollar_value = price * size * multiplier
        price_volume_value = price * size

        if not math.isfinite(dollar_value):
            raise OverflowError("Trade dollar value overflow")

        if trade_count == 0:
            start_time = timestamp
            open_price = price
            high = price
            low = price
        else:
            high = max(high, price)
            low = min(low, price)

        end_time = timestamp
        close = price

        volume += size
        notional += dollar_value
        price_volume_notional += price_volume_value
        trade_count += 1

        if not all(map(math.isfinite, (
            volume, notional, price_volume_notional
        ))):
            raise OverflowError("Bar aggregation overflow")

        if notional >= threshold:
            bars.append(close_bar())

            start_time = end_time = None
            open_price = high = low = close = None

            volume = 0.0
            notional = 0.0
            price_volume_notional = 0.0
            trade_count = 0

    if include_partial and trade_count > 0:
        bars.append(close_bar())

    return bars
