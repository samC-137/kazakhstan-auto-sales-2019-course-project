"""Очистка CSV и исследование рынка Казахстана за январь–сентябрь 2019 года."""

import argparse
import json
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import StrMethodFormatter


MERCUR = "Меркур Авто"
DROP = [
    "Наименование дилерского центра", "Форма расчета", "Сегмент",
    "Сегментация Eng", "Локализация производства", "Тип клиента", "Модификация",
]
RENAME = {
    "Компания": "company", "Бренд": "brand", "Модель": "model",
    "Год выпуска": "model_year", "Страна-производитель": "country_code",
    "Вид топлива": "fuel_type", "Объём двиг, л,": "engine_l",
    "Коробка передач": "transmission", "Тип привода": "drive_type",
    "Регион": "region", "Количество": "quantity", "Цена, USD": "unit_price_usd",
    "Продажа, USD": "sales_usd", "Область": "province",
    "Сегментация 2013": "segment_2013", "Класс 2013": "class_2013",
}
CATEGORIES = ["fuel_type", "transmission", "drive_type", "segment_2013", "class_2013"]
MONTHS = {
    month: i for i, month in enumerate(
        "январь февраль март апрель май июнь июль август сентябрь октябрь ноябрь декабрь".split(), 1
    )
}
COUNTRIES = {
    "германия": "DEU", "сша": "USA", "австрия": "AUT", "республика казахстан": "KAZ",
    "российская федерация": "RUS", "корея": "KOR", "япония": "JPN",
    "таиланд": "THA", "китай": "CHN", "uk": "GBR", "узбекистан": "UZB",
    "венгрия": "HUN", "турция": "TUR", "испания": "ESP", "нидерланды": "NLD",
    "польша": "POL", "швеция": "SWE", "белоруссия": "BLR", "бельгия": "BEL",
}
COMPANIES = {
    "mercur auto": MERCUR, "mercur autos": MERCUR, "меркур авто": MERCUR,
    "каспиан моторс": "Caspian Motors", "автокапитал": "Autokapital",
    "mmc rus": "ММС Рус", "ravon motors kazakstan": "Равон Моторс Казахстан",
    "hino motors": "Хино Моторс Казахстан",
}
FUELS = {"бензин": "F", "дизель": "D", "электро": "E", "электричество": "E", "гибрид": "HYB"}
DRIVES = {
    "передний": "FWD", "переднийпривод": "FWD", "fwd": "FWD", "ff": "FWD",
    "передний(ff)": "FWD", "задний": "RWD", "rwd": "RWD",
    "quattro": "4WD", "полный": "4WD", "полныйпривод": "4WD", "awd": "4WD",
    "4wd": "4WD", "4x4": "4WD", "4motion": "4WD",
    "2wd": "2WD", "4x2": "2WD", "4x2.2": "2WD",
}
MANUAL = r"(?:[1-9]\d*)?(?:m/?t|m)"
AUTO = r"(?:[1-9]\d*)?(?:a/?t|a|amt|cvt(?:\(.*\))?|dct|dsg)|s-tronic|tiptronic|steptronic|powershifts6|[79]g-tronic|pdk|8-speedat|8attiptronics|[78]at\(?pdk\)?|редуктор"


def numbers(series):
    """Поддерживает десятичную запятую и пробелы в разрядах."""
    normalized = series.astype("string").str.replace(r"\s+", "", regex=True).str.replace(",", ".")
    return pd.to_numeric(normalized, errors="coerce")


def clean_sales(raw, deduplicate=True):
    # Сравниваем все исходные поля, пока доступны дилер, клиент и модификация.
    source = raw.dropna(how="all")
    stats = {
        "raw_rows": len(raw), "raw_columns": len(raw.columns),
        "raw_dtypes": raw.dtypes.astype(str).to_dict(),
        "raw_missing": raw.isna().sum().to_dict(),
        "blank_rows": len(raw) - len(source), "exact_duplicates": int(source.duplicated().sum()),
        "raw_company_labels": int(raw["Компания"].nunique()),
    }
    if deduplicate:
        source = source.drop_duplicates()
    dealer_name = source["Наименование дилерского центра"].astype("string")
    dealer_mercur = dealer_name.str.contains(r"mercur auto|меркур авто", case=False, na=False)
    domestic = ~source["Регион"].astype("string").str.casefold().eq("экспорт").fillna(False)
    company_mercur = source["Компания"].astype("string").str.strip().str.casefold().map(COMPANIES).eq(MERCUR)
    other_company = source.loc[dealer_mercur & domestic & ~company_mercur]
    dealer_units = numbers(other_company["Количество"])
    dealer_month = other_company["Месяц"].astype("string").str.strip().str.casefold().map(MONTHS)
    stats["mercur_dealer_other_company_units"] = int(dealer_units.sum())
    stats["mercur_dealer_other_company_units_by_month"] = dealer_units.groupby(dealer_month).sum().astype(int).to_dict()
    df = source.drop(columns=DROP).rename(columns=RENAME).copy()
    for column in df.select_dtypes(include=["object", "string"]):
        df[column] = df[column].astype("string").str.replace(r"\s+", " ", regex=True).str.strip()
        df[column] = df[column].replace({"": pd.NA, "#Н/Д": pd.NA})

    year = numbers(df.pop("Год"))
    month = df.pop("Месяц").str.casefold().map(MONTHS)
    df.insert(0, "sale_date", pd.to_datetime({"year": year, "month": month, "day": 1}) + pd.offsets.MonthEnd())
    df["model_year"] = numbers(df["model_year"]).astype("Int64")
    company = df["company"].str.casefold().map(COMPANIES)
    df["company"] = company.fillna(df["company"])
    original_country = df["country_code"]
    df["country_code"] = original_country.str.casefold().map(COUNTRIES)
    if (original_country.notna() & df["country_code"].isna()).any():
        raise ValueError("В файле есть страна без кода ALPHA-3")
    for column in ["region", "province"]:
        df[column] = df[column].str.replace(r"^г\.\s*", "Г. ", regex=True).str.title()

    fuel = df["fuel_type"].str.casefold()
    engine = df["engine_l"].str.casefold()
    gearbox = df["transmission"].str.casefold()
    renault = df["brand"].eq("Renault") & df["model"].isin(["Duster", "Sandero"])
    shifted = renault & fuel.isin(["2", "1,6"]) & engine.isin(["mt", "at", "0"])
    # В этих строках литраж записан в топливе, а коробка — в литраже.
    gearbox = gearbox.mask(shifted, engine)
    engine = engine.mask(shifted, fuel)
    fuel = fuel.mask(shifted, "бензин")
    uaz_fuel = df["brand"].eq("UAZ") & df["model"].eq("3741") & fuel.eq("0").fillna(False)
    fuel = fuel.mask(uaz_fuel, "бензин")

    ipace = df["brand"].eq("Jaguar") & df["model"].str.casefold().eq("i-pace")
    fuel = fuel.mask(ipace, "электро")
    df["fuel_type"] = fuel.map(FUELS)
    liters = numbers(engine.str.extract(r"^(\d+(?:[.,]\d+)?)", expand=False))
    niva = df["brand"].eq("Chevrolet") & df["model"].eq("Niva") & liters.gt(2).fillna(False)
    polo = df["brand"].eq("Volkswagen") & df["model"].eq("Polo") & liters.eq(8.7).fillna(False)
    nmr = df["brand"].eq("Isuzu") & df["model"].eq("NMR") & liters.eq(8.7).fillna(False)
    electric = df["fuel_type"].eq("E")
    df["engine_l"] = liters.mask(niva | polo | nmr).mask(niva, 1.7).mask(polo, 1.6).mask(nmr, 3.0)
    df["engine_l"] = df["engine_l"].mask(df["engine_l"].le(0), pd.NA).mask(electric, 0.0)
    drive = df["drive_type"].str.casefold().str.replace("х", "x").str.replace(" ", "")
    df["drive_type"] = drive.map(DRIVES)
    gearbox = (
        gearbox.str.replace(r"мех\.?|мкпп?", "mt", regex=True)
        .str.replace(r"акпп?", "at", regex=True)
        .str.replace("ступ", "speed", regex=False)
        .str.translate(str.maketrans("амт", "amt"))
        .str.replace(" ", "")
    )
    cayenne = df["brand"].eq("Porsche") & df["model"].eq("Cayenne")
    manual = gearbox.str.fullmatch(MANUAL, na=False)
    automatic = gearbox.str.fullmatch(AUTO, na=False) | (cayenne & gearbox.eq("8").fillna(False)) | electric
    df["transmission"] = pd.Series(pd.NA, index=df.index, dtype="string")
    df.loc[manual, "transmission"] = "Механика"
    df.loc[automatic, "transmission"] = "Автомат"

    for column in ["quantity", "unit_price_usd", "sales_usd"]:
        df[column] = numbers(df[column])
    missing_quantity = df["quantity"].isna()
    invalid = missing_quantity & df["sales_usd"].eq(0)
    df = df.loc[~invalid].copy()
    df["quantity"] = df["quantity"].astype("Int64")
    for column in CATEGORIES:
        df[column] = df[column].astype("category")

    stats.update({
        "clean_rows": len(df), "rows_missing_quantity_zero_sales": int(invalid.sum()),
        "company_labels": int(df["company"].nunique()), "renault_shift_rows": int(shifted.sum()),
        "uaz_fuel_rows": int(uaz_fuel.sum()), "niva_fixes": int(niva.sum()),
        "polo_fixes": int(polo.sum()), "nmr_fixes": int(nmr.sum()),
        "ipace_rows": int(ipace.sum()), "electric_rows": int(electric.sum()),
        "clean_missing": df.isna().sum().to_dict(),
        "remaining_identical_rows": int(df.duplicated().sum()),
    })
    return df, stats


def validate_sales(df):
    required = ["sale_date", "company", "brand", "model", "region", "quantity", "unit_price_usd", "sales_usd"]
    if df[required].isna().any().any():
        raise ValueError("Не заполнены обязательные поля продажи")
    if not df["sale_date"].dt.is_month_end.all():
        raise ValueError("Дата продажи должна соответствовать концу месяца")
    if df["unit_price_usd"].le(0).any() or df["quantity"].eq(0).any():
        raise ValueError("Обнаружена неположительная цена или нулевое количество")
    # Небольшое расхождение возможно из-за округления исходной суммы.
    difference = (df["unit_price_usd"] * df["quantity"] - df["sales_usd"]).abs()
    tolerance = 0.01 + (df["unit_price_usd"] * df["quantity"]).abs() * 1e-7
    if difference.gt(tolerance).any():
        raise ValueError("Сумма продажи не согласуется с ценой и количеством")


def totals(frame):
    units = int(frame["quantity"].sum())
    sales = float(frame["sales_usd"].sum())
    return {
        "units": units, "sales_usd": sales,
        "usd_per_unit": sales / units if units else None,
    }


def breakdown(market, keys):
    """Одни и те же знаменатели для долей и структуры во всех разрезах."""
    mercur = market.loc[market["company"].eq(MERCUR)]
    market_agg = market.groupby(keys, observed=True, dropna=False).agg(
        market_units=("quantity", "sum"), market_usd=("sales_usd", "sum"),
    )
    mercur_agg = mercur.groupby(keys, observed=True, dropna=False).agg(
        mercur_units=("quantity", "sum"), mercur_usd=("sales_usd", "sum"),
    )
    table = market_agg.join(mercur_agg, how="left").fillna({"mercur_units": 0, "mercur_usd": 0})
    table["share_units_pct"] = 100 * table["mercur_units"] / table["market_units"]
    table["market_mix_pct"] = 100 * table["market_units"] / market["quantity"].sum()
    table["mercur_mix_pct"] = 100 * table["mercur_units"] / mercur["quantity"].sum()
    return table.sort_values("market_units", ascending=False)


def make_charts(market, tables, output):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False})
    blue, orange = "#246397", "#b95524"
    positive = market.loc[market["quantity"].gt(0)]
    cutoff = float(positive["unit_price_usd"].quantile(0.99))

    fig, axes = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
    prices = positive.loc[positive["unit_price_usd"].le(cutoff)]
    axes[0, 0].hist(prices["unit_price_usd"], bins=22, weights=prices["quantity"], color=blue)
    axes[0, 0].set(title="Цены до 99-го перцентиля строк", xlabel="USD за автомобиль", ylabel="Автомобили")
    engines = positive.loc[positive["engine_l"].gt(0)]
    axes[0, 1].hist(engines["engine_l"], bins=range(15), weights=engines["quantity"], color=blue)
    axes[0, 1].set(title="Объём двигателя внутреннего сгорания", xlabel="Литры", ylabel="Автомобили")
    years = positive.groupby("model_year")["quantity"].sum()
    axes[1, 0].bar(years.index.astype(str), years, color=blue)
    axes[1, 0].tick_params(axis="x", labelrotation=35)
    axes[1, 0].set(title="Год выпуска", ylabel="Автомобили")
    axes[1, 1].scatter(engines["engine_l"], engines["unit_price_usd"], s=8, alpha=0.14, color=blue)
    axes[1, 1].set(title="Связь цены и объёма двигателя", xlabel="Литры", ylabel="USD за автомобиль")
    for ax in axes.flat:
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    fig.savefig(output / "market_distributions.png", dpi=165)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3), layout="constrained")
    monthly = tables["monthly"].sort_index()
    labels = ["Янв", "Фев", "Мар", "Апр", "Май", "Июн", "Июл", "Авг", "Сен"]
    dates = [labels[date.month - 1] if 1 <= date.month <= 9 else date.strftime("%m") for date in monthly.index]
    axes[0].plot(dates, monthly["market_units"], marker="o", color=blue)
    axes[0].set(title="Рынок Казахстана", ylabel="Чистые продажи, авто")
    axes[1].plot(dates, monthly["share_units_pct"], marker="o", color=orange)
    axes[1].set(title="Доля «Меркур Авто»", ylabel="% в автомобилях")
    for ax in axes:
        ax.grid(axis="y", alpha=0.24)
    fig.savefig(output / "monthly.png", dpi=165)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    for name, title, ax in zip(["brand", "region"], ["Бренды", "Регионы"], axes):
        top = tables[name].head(8).sort_values("market_units")
        ax.barh(top.index, top["market_units"], color=blue)
        ax.set(title=title, xlabel="Чистые продажи, авто")
    fig.savefig(output / "market_leaders.png", dpi=165)
    plt.close(fig)


def analyze_sales(df, with_duplicates, stats, output):
    # Экспорт хранится в CSV, а знаменатель доли описывает внутренний рынок.
    market = df.loc[df["region"].ne("Экспорт")]
    mercur = market.loc[market["company"].eq(MERCUR)]
    original_market = with_duplicates.loc[with_duplicates["region"].ne("Экспорт")]
    original_mercur = original_market.loc[original_market["company"].eq(MERCUR)]
    rankings = breakdown(market, ["company"])
    tables = {
        "monthly": breakdown(market, ["sale_date"]).sort_index(),
        "company": rankings,
        **{key: breakdown(market, [key]) for key in [
            "brand", "region", "segment_2013", "class_2013", "fuel_type", "transmission",
        ]},
        "model": breakdown(market, ["brand", "model"]),
    }
    for key, table in tables.items():
        table.to_csv(output / f"{key}.csv")
    unusual = market.loc[market["quantity"].lt(0) | market["quantity"].ge(20)]
    unusual.to_csv(output / "large_orders_and_returns.csv", index=False)
    sold = market.loc[market["quantity"].gt(0)]
    known_engine = sold.loc[sold["engine_l"].gt(0)]
    stats.update({
        "export": totals(df.loc[df["region"].eq("Экспорт")]),
        "market": totals(market), "mercur": totals(mercur),
        "market_with_duplicates": totals(original_market), "mercur_with_duplicates": totals(original_mercur),
        "market_rank_units": int(rankings["market_units"].rank(method="min", ascending=False).loc[MERCUR]),
        "market_rank_usd": int(rankings["market_usd"].rank(method="min", ascending=False).loc[MERCUR]),
        "large_order_rows": int(market["quantity"].ge(20).sum()),
        "large_order_units": int(market.loc[market["quantity"].ge(20), "quantity"].sum()),
        "return_rows": int(market["quantity"].lt(0).sum()),
        "engine_price_spearman": float(known_engine[["engine_l", "unit_price_usd"]].rank().corr().iloc[0, 1]),
        "engine_price_spearman_n": len(known_engine),
        "price_row_percentiles": sold["unit_price_usd"].quantile([0.25, 0.5, 0.75, 0.99]).to_dict(),
    })
    (output / "summary.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    make_charts(market, tables, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?", default=Path(__file__).with_name("autokz2019.csv"))
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("autokz2019_clean.csv"))
    parser.add_argument("--eda", type=Path, default=Path(__file__).with_name("eda"))
    args = parser.parse_args()
    raw = pd.read_csv(args.source, sep=";", decimal=",", encoding="utf-8-sig", skip_blank_lines=False)
    clean, stats = clean_sales(raw)
    original, _ = clean_sales(raw, deduplicate=False)
    validate_sales(clean)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.eda.mkdir(parents=True, exist_ok=True)
    clean.to_csv(args.output, index=False, date_format="%Y-%m-%d", encoding="utf-8-sig")
    analyze_sales(clean, original, stats, args.eda)


if __name__ == "__main__":
    main()
