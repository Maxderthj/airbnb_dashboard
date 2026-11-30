# /// script
# dependencies = [
#     "altair==6.3.0",
#     "marimo>=0.26.0",
#     "numpy==2.5.5",
#     "openpyxl==3.1.5",
#     "pandas==3.1.1",
#     "pingouin==0.7.0",
# ]
# ///

import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import pandas as pd
    import altair as alt
    import numpy as np
    import pingouin as pg

    return alt, mo, np, pd, pg


@app.cell
def _(pd):
    base_url = "https://docs.google.com/spreadsheets/d/"
    doc_id = "1ecopK6oyyb4d_7-QLrCr8YlgFrCetHU7-VQfnYej7JY/"
    format_doc = "export/format=excel"

    url = base_url + doc_id + format_doc

    excel_file = pd.ExcelFile(url)
    return (excel_file,)


@app.cell
def _(excel_file, pd):
    dfs = []

    for sheet in excel_file.sheet_names:
        _df = excel_file.parse(sheet)
        _df["city"] = sheet.split("_")[0]
        _df["type_of_day"] = sheet.split("_")[1]
        dfs.append(_df)

    df = pd.concat(dfs, ignore_index=True)
    return (df,)


@app.cell
def _(mo):
    mo.md("""
    # Group 4 · Airbnb and gentrification: what do the prices tell?

    **Erla Hoxha · Max Mausolf · Ruchit Santosh Sanap**

    Short-term rentals are often blamed for pushing residents out of city centres. We used
    the prices of about 51,700 Airbnb offers in ten European cities to check what the data
    can say about this debate, and what it cannot.
    """)
    return


@app.cell
def _(df, mo):
    #Part 1 
    #the two controls of the dashboard, definition is done in this cell then on the other cell their .value is read so everything updates when they change

    day_choice= mo.ui.radio(
        options={"Weekdays": "weekdays", "Weekends": "weekends"},
        value= "Weekdays",
        label="Offers for",
        inline=True,
    )

    _city_options= {"All ten cities": "all"}
    for _city in sorted(df["city"].unique()):
        _city_options[_city.title()]= _city
    city_choice = mo.ui.dropdown(
        options= _city_options,
        value="All ten cities",
        label= "City",
    )

    controls = mo.hstack([day_choice, city_choice],justify="start", gap=2, wrap=True)
    return city_choice, controls, day_choice


@app.cell
def _(city_choice, day_choice, df):
    # the data has no listing ID so the same flat probably appears twice so one day at a time avoids counting it twice

    df_selected=df[df["type_of_day"]==day_choice.value]
    if city_choice.value !="all":
        df_selected=df_selected[df_selected["city"]==city_choice.value]
    df_selected=df_selected.reset_index(drop=True)
    return (df_selected,)


@app.cell
def _(df_selected, np, pd):
    #The table the models use (df_model) and the chosen predictors.

    #Dummies drop the first category which becomes the reference the coefficients are compared with.
    _rooms=pd.get_dummies(
        df_selected["room_type"],drop_first=True,dtype=int).rename(columns={"Private room": "private_room","Shared room": "shared_room"})
    _cities = pd.get_dummies(
        df_selected["city"], prefix="city", drop_first=True,dtype=int
    )

    ##Build the model table: one row per listing
    df_model = pd.concat(
        [
            #coulums which we kept
            df_selected[
                [
                    "city",
                    "room_type",
                    "realSum",
                    "dist",
                    "person_capacity",
                    "guest_satisfaction_overall",
                    "multi",
                    "biz",
                ]
            ],
            df_selected["host_is_superhost"].astype(int),
            _rooms,
            _cities,
        ],
        axis=1,
    )

    #real sum is very skewed so the models use its log. A coefficient b then
    # means about (np.exp(b) - 1) * 100 percent change in price.
    df_model["log_price"]= np.log(df_model["realSum"])

    predictors={
        "Location": ["dist"],
        "City": list(_cities.columns),
        "The listing": list(_rooms.columns)+["person_capacity","guest_satisfaction_overall"],
        "The host":["multi","biz","host_is_superhost"]
    }

    _city_reference = sorted(df_selected["city"].unique())[0].title()
    predictor_labels = {
        "dist": "Distance to the centre, per extra km",
        "private_room": "Private room (vs entire home)",
        "shared_room": "Shared room (vs entire home)",
        "person_capacity": "Capacity, per extra guest",
        "guest_satisfaction_overall": "Guest rating, per extra point (out of 100)",
        "multi": "Host with 2–4 listings (vs host with 1)",
        "biz": "Host with 5+ listings (vs host with 1)",
        "host_is_superhost": "Superhost (vs regular host)",
    }
    for _col in _cities.columns:
        predictor_labels[_col]=(
            f"{_col.removeprefix('city_').title()} (vs {_city_reference})"
        )
    return df_model, predictor_labels, predictors


@app.cell
def _(day_choice, df, np):
    all_day = df[df["type_of_day"] == day_choice.value].copy()
    all_day["private_room"] = (all_day["room_type"] == "Private room").astype(int)
    all_day["shared_room"] = (all_day["room_type"] == "Shared room").astype(int)
    all_day["host_is_superhost"] = all_day["host_is_superhost"].astype(int)
    all_day["log_price"] = np.log(all_day["realSum"])
    return (all_day,)


@app.cell
def _(all_day, alt):
    #collinearity check, correlations between the possible predictors, within each city.

    _names = {
        "dist": "Distance to centre",
        "metro_dist": "Distance to metro",
        "attr_index_norm": "Attractions nearby",
        "rest_index_norm": "Restaurants nearby",
        "person_capacity": "Guests (capacity)",
        "bedrooms": "Bedrooms",
        "private_room": "Private room", "shared_room": "Shared room",
        "guest_satisfaction_overall": "Overall rating",
        "cleanliness_rating": "Cleanliness rating",
        "host_is_superhost": "Superhost",
        "multi": "Host with 2–4 listings",
        "biz": "Host with 5+ listings",
    }
    _values = all_day[list(_names)].astype(float)
    _within = _values - _values.groupby(all_day["city"]).transform("mean")
    predictor_corr = _within.corr().rename(index=_names, columns=_names)

    ##Lower triangle only: each pair once, without the diagonal
    _order = list(_names.values())
    _pairs = predictor_corr.reset_index(names="first").melt(
        id_vars="first", var_name="second", value_name="r"
    )
    _pairs = _pairs[
        _pairs["first"].map(_order.index) > _pairs["second"].map(_order.index)
    ]

    _base = alt.Chart(_pairs).encode(
        x=alt.X(
            "second:N",
            sort=_order,
            title=None,
            scale=alt.Scale(paddingInner=0.05),
            axis=alt.Axis(
                labelAngle=-40,
                labelLimit=170,
                domain=False,
                ticks=False,
                labelColor="#52514e",
            ),
        ),
        y=alt.Y(
            "first:N",
            sort=_order,
            title=None,
            scale=alt.Scale(paddingInner=0.05),
            axis=alt.Axis(
                labelLimit=170, domain=False, ticks=False, labelColor="#52514e"
            ),
        ),
        tooltip=[
            alt.Tooltip("first:N", title="Predictor"),
            alt.Tooltip("second:N", title="and"),
            alt.Tooltip("r:Q", title="r", format=".2f"),
        ],
    )

    _cells = _base.mark_rect(cornerRadius=3).encode(
        color=alt.Color(
            "r:Q",
            scale=alt.Scale(
                domain=[-1, 0, 1],
                range=["#e34948", "#f0efec", "#2a78d6"],
                interpolate="lab",
            ),
            legend=alt.Legend(
                title="r", gradientLength=160, labelColor="#52514e", titleColor="#52514e"
            ),
        )
    )
    _labels = _base.mark_text(fontSize=11, color="#0b0b0b").encode(
        text=alt.Text("r:Q", format=".2f")
    )
    corr_chart = (_cells + _labels).properties(
        width=460,
        height=400,
        title=alt.TitleParams(
            "Correlations between the possible predictors",
            subtitle="Within each city · 1 or −1 = they move together, 0 = no relation",
            anchor="start",
            color="#0b0b0b",
            subtitleColor="#52514e",
        ),
    )
    return corr_chart, predictor_corr


@app.cell
def _(alt, df_model, np, pd):
    ## why the models use log price, the bars are counted with numpy first so each chart only carries 30 rows

    def _histogram(values, to_eur, title, subtitle, axis_title, axis_format):
        _counts, _edges = np.histogram(values, bins=30)
        _gap = (_edges[1] - _edges[0]) * 0.1  # a small gap between the bars
        _bars = pd.DataFrame(
            {
                "start": _edges[:-1] + _gap,
                "end": _edges[1:] - _gap,
                "listings": _counts,
                "from_eur": to_eur(_edges[:-1]),
                "to_eur": to_eur(_edges[1:]),
            }
        )
        return (
            alt.Chart(_bars)
            .mark_bar(color="#2a78d6", cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
            .encode(
                x=alt.X(
                    "start:Q",
                    title=axis_title,
                    scale=alt.Scale(zero=False),
                    axis=alt.Axis(
                        format=axis_format,
                        grid=False,
                        domainColor="#c3c2b7",
                        tickColor="#c3c2b7",
                        labelColor="#52514e",
                        titleColor="#52514e",
                    ),
                ),
                x2="end:Q",
                y2=alt.datum(0),  # each bar starts at 0
                y=alt.Y(
                    "listings:Q",
                    title="Listings",
                    axis=alt.Axis(
                        gridColor="#e1e0d9",
                        domain=False,
                        ticks=False,
                        labelColor="#52514e",
                        titleColor="#52514e",
                    ),
                ),
                tooltip=[
                    alt.Tooltip("from_eur:Q", title="From (EUR)", format=",.0f"),
                    alt.Tooltip("to_eur:Q", title="To (EUR)", format=",.0f"),
                    alt.Tooltip("listings:Q", title="Listings", format=","),
                ],
            )
            .properties(
                width=330,
                height=200,
                title=alt.TitleParams(
                    title,
                    subtitle=subtitle,
                    anchor="start",
                    color="#0b0b0b",
                    subtitleColor="#52514e",
                ),
            )
        )

    _price = df_model["realSum"]
    _cap = _price.quantile(0.99)
    price_chart = alt.hconcat(
        _histogram(
            _price[_price <= _cap],
            lambda _v: _v,
            "Price in EUR",
            f"The 1 % most expensive (over {_cap:,.0f} EUR, up to "
            f"{_price.max():,.0f} EUR) are not shown",
            "Price for 2 people and 2 nights (EUR)",
            ",.0f",
        ),
        _histogram(
            df_model["log_price"],
            np.exp,
            "Log price",
            "All listings",
            "log(price)",
            ".1f",
        ),
        spacing=32,
    )
    return (price_chart,)


@app.cell
def _(
    city_choice,
    corr_chart,
    day_choice,
    df_model,
    mo,
    predictor_corr,
    predictors,
    price_chart,
):
    #the charts and text
    def _corr(first, second):
        return f"r = {predictor_corr.loc[first, second]:.2f}".replace("-", "−")

    _price = df_model["realSum"]
    _where = (
        "all ten cities" if city_choice.value == "all" else city_choice.value.title()
    )
    _day = "weekday" if day_choice.value == "weekdays" else "weekend"

    _skew_text = mo.md(
        f"""
        Most stays cost between **{_price.quantile(0.25):,.0f} and
        {_price.quantile(0.75):,.0f} EUR**, but a few cost up to
        **{_price.max():,.0f} EUR**: the price is very skewed (skewness
        {_price.skew():.1f}, where 0 would be symmetric). Its log is almost symmetric
        (skewness {df_model["log_price"].skew():.1f}), so the models use
        `log_price = np.log(realSum)` and each coefficient reads as a
        **change in percent**.
        """
    )

    _choice_text = mo.md(
        f"""
        Two predictors that move together fight over the same effect and make the
        coefficients unstable, so we keep **one of each**:
        - **Location:** we keep the *distance to the centre*, because it moves with all three others. Attractions nearby
          ({_corr("Attractions nearby", "Distance to centre")}), restaurants nearby
          ({_corr("Restaurants nearby", "Distance to centre")}) and the distance to
          the metro ({_corr("Distance to metro", "Distance to centre")}) move with it,
          and attractions and restaurants move together
          ({_corr("Restaurants nearby", "Attractions nearby")}).
        - **Size:** we keep the number of *guests*; *bedrooms* moves with it
          ({_corr("Bedrooms", "Guests (capacity)")}).
        - **Rating:** we keep the *overall rating*; *cleanliness* moves with it
          ({_corr("Cleanliness rating", "Overall rating")}).
        - **Host:** *superhost* and the two host types stay in; superhost overlaps
          only a little with the rating ({_corr("Superhost", "Overall rating")}).
        - The two host
              types answer the same question, a host cannot be both
              ({_corr("Host with 2–4 listings", "Host with 5+ listings")}).
        """
    )

    _reference_lines = [
        "- *Private room* and *shared room* → an entire home or apartment",
        "- *Host with 2–4* and *5+ listings* → a host with one listing",
        "- *Superhost* → a host who is not a superhost",
    ]
    if predictors["City"]:
        _first_city = sorted(df_model["city"].unique())[0].title()
        _reference_lines.append(f"- *Each city* → {_first_city}")
    _reference_text = mo.md(
        "**What the dummies are compared with**:\n\n" + "\n".join(_reference_lines)
    )

    part1_view = mo.vstack(
        [
            mo.md(f"Data: **{len(df_model):,} {_day} offers** in {_where}."),
            mo.md("### Prices are very skewed, so we model the log price"),
            price_chart,
            _skew_text,
            mo.md("### Some predictors measure the same thing, so we keep one of each. The selection was based on all ten cities."),
            corr_chart,
            _choice_text,
            _reference_text,
        ]
    )
    return (part1_view,)


@app.cell
def _(df_model, pg, predictors):
    ##
    # PART 2: REGRESSION MODELS
    predictors_model1 = predictors["Location"] + predictors["City"]
    predictors_model2 = predictors_model1 + predictors["The listing"]
    predictors_model3 = predictors_model2 + predictors["The host"]

    # Model 1: distance, plus the city when all ten cities are selected
    model1 = pg.linear_regression(df_model[predictors_model1], df_model["log_price"])

    # Model 2: plus the listing (room type, guests, rating)
    model2 = pg.linear_regression(df_model[predictors_model2], df_model["log_price"])

    # Model 3: plus the host (number of listings, superhost)
    model3 = pg.linear_regression(df_model[predictors_model3], df_model["log_price"])

    # only to show how much the city alone explains (not possible with one city)
    if predictors["City"]:
        model_city = pg.linear_regression(
            df_model[predictors["City"]], df_model["log_price"]
        )
    else:
        model_city = None
    return model1, model2, model3, model_city, predictors_model3


@app.cell
def _(model3, np, predictor_labels):
    ## effects
    # effect of each predictor of model 3 in percent: (exp(coef) - 1) * 100

    effects = model3[
        (model3["names"] != "Intercept") & ~model3["names"].str.startswith("city_")
    ].reset_index(drop=True)

    effects["percentage_effect"] = (np.exp(effects["coef"]) - 1)* 100
    effects["low"] = (np.exp(effects["CI2.5"]) - 1) * 100
    effects["high"] = (np.exp(effects["CI97.5"]) - 1) * 100

    effects["label"] = effects["names"].map(predictor_labels)


    # clear only if the whole 95 % interval is on one side of 0
    effects["direction"] = "no clear difference"
    effects.loc[effects["low"] > 0, "direction"] = "more expensive"
    effects.loc[effects["high"] < 0, "direction"] = "cheaper"
    return (effects,)


@app.cell
def _(alt, effects, pd):
    # visualize model 3 percentage effect 
    ## partially written by AI


    _colors = alt.Scale(
        domain=["more expensive", "no clear difference", "cheaper"],
        range=["#2a78d6", "#a8a79f", "#e34948"],
    )

    _order = effects.sort_values("percentage_effect", ascending=False)["label"].tolist()

    _y = alt.Y("label:N", sort=_order, title=None, axis=None)
    _x_axis = alt.Axis(
        labelExpr="datum.value == 0 ? '0' : format(datum.value, '+.0f')",
        tickCount=6,
        gridColor="#e1e0d9",
        domain=False,
        ticks=False,
        labelColor="#52514e",
        titleColor="#52514e",
    )
    _tooltip = [
        alt.Tooltip("label:N", title="Predictor"),
        alt.Tooltip("percentage_effect:Q", title="Change in price (%)", format="+.1f"),
        alt.Tooltip("low:Q", title="95 % interval from (%)", format="+.1f"),
        alt.Tooltip("high:Q", title="95 % interval to (%)", format="+.1f"),
    ]

    _bars = (
        alt.Chart(effects)
        .mark_bar(height=14, cornerRadiusEnd=4)
        .encode(
            x=alt.X(
                "percentage_effect:Q",
                title="Change in price, everything else equal (%)",
                scale=alt.Scale(padding=50),
                axis=_x_axis,
            ),
            y=_y,
            color=alt.Color(
                "direction:N",
                scale=_colors,
                legend=alt.Legend(title=None, orient="top", labelColor="#52514e"),
            ),
            tooltip=_tooltip,
        )
    )
    _interval = (
        alt.Chart(effects)
        .mark_rule(color="#0b0b0b", strokeWidth=1.5)
        .encode(x="low:Q", x2="high:Q", y=_y, tooltip=_tooltip)
    )
    _zero = (
        alt.Chart(pd.DataFrame({"zero": [0]}))
        .mark_rule(color="#8a8983")
        .encode(x="zero:Q")
    )
    _text = effects.assign(
        text=effects["percentage_effect"].map(
            lambda _v: f"{_v:+.1f} %".replace("-0.0", "0.0").replace("+0.0", "0.0")
        )
    )
    _labels_right = (
        alt.Chart(_text[_text["percentage_effect"] >= 0])
        .mark_text(align="left", baseline="middle", dx=6, color="#0b0b0b")
        .encode(x="high:Q", y=_y, text="text:N")
    )
    _labels_left = (
        alt.Chart(_text[_text["percentage_effect"] < 0])
        .mark_text(align="right", baseline="middle", dx=-6, color="#0b0b0b")
        .encode(x="low:Q", y=_y, text="text:N")
    )
    # the name of the predictor stands above its bar, so it also fits on a phone
    _names = (
        alt.Chart(effects)
        .mark_text(align="left", baseline="bottom", dy=-9, color="#0b0b0b")
        .encode(x=alt.value(0), y=_y, text="label:N")
    )
    effects_chart = (
        _zero + _bars + _interval + _labels_right + _labels_left + _names
    ).properties(width="container", height=50 * len(effects))
    return (effects_chart,)


@app.cell
def _(mo):
    ## partially written by AI
    # verdict: fixed numbers, checked against model 3 (weekday offers, all ten cities)
    mo.vstack(
        [
            mo.md("## Our verdict"),
            mo.callout(
            mo.md(
                "**What explains the price?** Our model explains **62 %** of the price "
                "differences. The **city** (28 %) and the **listing itself** (27 %) "
                "matter most, the distance adds 6 %, the type of host less than 1 %. "
            ),
            kind="info",
        ),
            mo.callout(
                mo.md(
                    "**Supported: central locations cost more.** In **all ten cities** the "
                    "price falls with the distance from the centre, on average by about 5 % per km."
                ),
                kind="success",
            ),
            mo.callout(
                mo.md(
                    "**Partly supported: professional hosts charge more.** Hosts with five "
                    "or more listings charge about **12 % more** on average than hosts with one listing. But the "
                    "difference is clear in only **6 of 10 cities** on weekdays (8 of 10 on "
                    "weekends)."
                ),
                kind="warn",
            ),
            mo.callout(
            mo.md(
                "**Not supported: professional hosts as the main reason for high prices.** "
                "The type of host explains less than 1 % of the price differences. The city and the "
                "listing itself matter far more."
            ),
            kind="danger",
        ),
            mo.callout(
                mo.md(
                    "**What the data cannot tell.** These are prices for a two-night stay of "
                    "two guests, not rents, from one point in time and without any "
                    "information about residents. So we **cannot show rising rents or "
                    "displacement**. The models show connections, not causes."
                ),
                kind="neutral",
            ),
            mo.md(
                "*Average over all ten cities, weekday offers.*"
            ),
        ],
        gap=0.75,
    )
    return


@app.cell
def _(controls, mo):
    ##
    mo.vstack([
        mo.md(
            "## Explore the numbers\n\n"
            "Tabs 1 and 2 follow both filters, tab 3 follows only the day."
        ),
        controls,
    ])
    return


@app.cell
def _(effects_chart, mo, model1, model2, model3, np):
    _model1 = model1.loc[model1["names"] != "Intercept", ["names", "coef", "pval", "r2", "adj_r2"]]
    _model1["percentage"] = (np.exp(_model1["coef"]) - 1)* 100
    _model1 = round(_model1, 4)

    _model2 = model2.loc[model2["names"] != "Intercept", ["names", "coef", "pval", "r2", "adj_r2"]]
    _model2["percentage"] = (np.exp(_model2["coef"]) - 1)* 100
    _model2 = round(_model2, 4)

    _model3 = model3.loc[model3["names"] != "Intercept", ["names", "coef", "pval", "r2", "adj_r2"]]
    _model3["percentage"] = (np.exp(_model3["coef"]) - 1)* 100
    _model3 = round(_model3, 4)

    section1 = mo.vstack(
        [
            mo.md(
                "## 1 · What makes a stay more expensive?\n\n"
                "Each bar compares two offers that are the same in everything else. "
                "The black line is the 95 % interval. "
                "The cities are included in the model, but not in this plot."
            ),
            effects_chart,
            mo.accordion({"Coefficients of the three models": mo.accordion({"Model 1": _model1, "Model 2": _model2, "Model 3": _model3})})
        ]
    )
    return (section1,)


@app.cell
def _(alt, mo, np, pd):
    ## partially written by AI
    # used from lecture notebook and adapted
    def residual_plots(model, X, y):
        coefs = model.set_index("names")["coef"]
        predicted = coefs["Intercept"] + (X[coefs.index[1:]] * coefs.iloc[1:]).sum(axis=1)
        resid_df = pd.DataFrame({"predicted": predicted, "residual": y - predicted})
        resid_sample = resid_df.sample(min(3000, len(resid_df)), random_state=42)

        resid_hist = (
            alt.Chart(resid_sample)
            .mark_bar(color="#2a78d6")
            .encode(
                x=alt.X("residual", bin=alt.Bin(maxbins=40), title="residual (log price)"),
                y=alt.Y("count()", title="number of listings (sample)"),
            )
            .properties(title="Residuals", width=260, height=230)
        )
        resid_points = (
            alt.Chart(resid_sample)
            .mark_circle(color="#2a78d6", opacity=0.2, size=10)
            .encode(
                x=alt.X("predicted", title="predicted log price", scale=alt.Scale(zero=False)),
                y=alt.Y("residual", title="residual (log price)"),
            )
            .properties(title="Residuals vs predicted", width=260, height=230)
        )

        zero_line_points = alt.Chart().mark_rule(color="#e34948").encode(y=alt.datum(0))
        zero_line_hist = alt.Chart().mark_rule(color="#e34948").encode(x=alt.datum(0))


        mean_resid = resid_df["residual"].mean()
        centered_text = f"Yes: the mean of the residuals is {abs(mean_resid):.3f}" if abs(mean_resid) < 0.01 else f"No: the mean of the residuals is {abs(mean_resid):.3f}"

        skew = resid_df["residual"].skew()
        _symmetric = "No" if skew > 1 else "Almost"

        typical_error = (np.exp(resid_df["residual"]) - 1).abs().median()


        _by_tenth = resid_df["residual"].groupby(pd.qcut(resid_df["predicted"], 10, labels=False)).mean()

        _no_pattern = "Not completely" if _by_tenth.abs().max() > 0.1 else "Almost"

        residual_text = mo.md(f"""
        - **Centred on 0?** {centered_text}.
        - **Roughly symmetric?** {_symmetric}: the skewness is {skew:.1f} (0 = symmetric). Some listings cost far more than the model predicts.
        - **Without a pattern?** {_no_pattern}: in ten equal groups, from the lowest to the highest predictions, the mean residual lies between {_by_tenth.min():+.2f} and {_by_tenth.max():+.2f} (0 = no pattern).
        - **How far off is the model?** For half of the listings, the real price is within {typical_error:.0%} of the prediction.
        """)



        return mo.vstack([mo.hstack([resid_hist + zero_line_hist, resid_points + zero_line_points], wrap=True, gap=2, justify="start"), residual_text])

    return (residual_plots,)


@app.cell
def _(df_model, mo, model3, predictors_model3, residual_plots):
    #residual_view = residual_plots(model3, df_model[predictors_model3], df_model["log_price"])

    residual_view = mo.vstack([
        mo.md(
            "## 4 · How well does the model fit?\n\n"
            "A residual is the real log price minus the predicted log price."
        ),
        residual_plots(model3, df_model[predictors_model3], df_model["log_price"]),
    ])
    return (residual_view,)


@app.cell
def _(mo, model_comparison, part1_view):
    ## partially written by AI
    method_view = mo.accordion({
        "Data and predictors": part1_view,
        "Model comparison (R² and adjusted R²)": model_comparison.round(3)
    })
    return (method_view,)


@app.cell
def _(model1, model2, model3, pd):
    # MODEL COMPARISON: R² AND ADJUSTED R²

    model_comparison = pd.DataFrame({
        "Model": [
            "Model 1: Location",
            "Model 2: + listing characteristics",
            "Model 3: + host characteristics"
        ],
        "R²": [
            model1["r2"].iloc[0],
            model2["r2"].iloc[0],
            model3["r2"].iloc[0]
        ],
        "Adjusted R²": [
            model1["adj_r2"].iloc[0],
            model2["adj_r2"].iloc[0],
            model3["adj_r2"].iloc[0]
        ]
    })
    return (model_comparison,)


@app.cell
def _(model1, model2, model3, model_city, pd):
    ## partially written by AI
    if model_city is not None:
        _steps = {"City": model_city, "+ distance to the centre": model1}
    else:
        _steps = {"Distance to the centre": model1}

    _steps["+ the listing"] = model2
    _steps["+ the host"] = model3

    r2_steps = pd.DataFrame({"step" : list(_steps), "r2" : [_m["r2"].iloc[0] for _m in _steps.values()]})

    r2_steps["gain"] = r2_steps["r2"].diff() * 100
    return (r2_steps,)


@app.cell
def _(alt, r2_steps):
    ## partially written by AI
    _base = alt.Chart(r2_steps).encode(
        x=alt.X(
            "r2:Q",
            title="Explained differences in log price (R²)",
            scale=alt.Scale(domain=[0, 1]),
            axis=alt.Axis(format="%", tickCount=5, gridColor="#e1e0d9", domain=False, ticks=False),
        ),
        y=alt.Y("step:N", sort=None, title=None, axis=alt.Axis(labelLimit=200, domain=False, ticks=False, labelPadding=8)),
    )
    r2_chart = (
        _base.mark_bar(color="#2a78d6", height=20)
        + _base.mark_text(align="left", dx=6).encode(text=alt.Text("r2:Q", format=".0%"))
    ).properties(width="container", height=45 * len(r2_steps))
    return (r2_chart,)


@app.cell
def _(mo, r2_chart, r2_steps):
    ## partially written by AI
    _gain = r2_steps.set_index("step")["gain"]

    section2 = mo.vstack([
        mo.md(
            "## 2 · How much of the price can we explain?\n\n"
            f"The full model explains roughly **{r2_steps['r2'].iloc[-1]:.0%}** of the differences in "
            "price. The listing itself (room type, guests, rating) adds "
            f"**{_gain['+ the listing']:.0f} %** and the host "
            f"**{_gain['+ the host']:.1f} %**. "
            "Each bar adds one group of predictors to the bar above."
        ),
        r2_chart,
    ])
    return (section2,)


@app.cell
def _(all_day, np, pd, pg, predictors_model3):
    ## partially written by AI
    # city comparison for dist and biz

    pred_without_city = [_pred for _pred in predictors_model3 if not _pred.startswith("city_")]

    _dfs = []

    for _city in sorted(all_day["city"].unique()):
        _group = all_day[all_day["city"] == _city]
        _model3_city = pg.linear_regression(_group[pred_without_city], _group["log_price"])
        _model3_city["city"] = _city.title()
        _dfs.append(_model3_city[_model3_city["names"].isin(["dist", "biz"])])

    models_city = pd.concat(_dfs).reset_index(drop=True)
    models_city["percentage_effect"] = (np.exp(models_city["coef"]) - 1) * 100
    models_city["low"] = (np.exp(models_city["CI2.5"]) - 1) * 100
    models_city["high"] = (np.exp(models_city["CI97.5"]) - 1) * 100

    # clear only if the whole 95 % interval is on one side of 0
    models_city["direction"] = "no clear difference"
    models_city.loc[models_city["low"] > 0, "direction"] = "more expensive"
    models_city.loc[models_city["high"] < 0, "direction"] = "cheaper"
    return (models_city,)


@app.cell
def _(alt, models_city):
    ##partially written by AI
    # one dot per city with its 95 % interval
    def _city_chart(name, title, subtitle):
        data = models_city[models_city["names"] == name]
        order = data.sort_values("percentage_effect", ascending=False)["city"].tolist()

        base = alt.Chart(data).encode(
            y=alt.Y(
                "city:N",
                sort=order,
                title=None,
                axis=alt.Axis(domain=False, ticks=False, labelPadding=8),
            ),
            color=alt.Color(
                "direction:N",
                scale=alt.Scale(
                    domain=["more expensive", "no clear difference", "cheaper"],
                    range=["#2a78d6", "#a8a79f", "#e34948"],
                ),
                legend=alt.Legend(title=None, orient="top"),
            ),
            tooltip=[
                alt.Tooltip("city:N", title="City"),
                alt.Tooltip("percentage_effect:Q", title="Change in price (%)", format="+.1f"),
                alt.Tooltip("low:Q", title="95 % interval from (%)", format="+.1f"),
                alt.Tooltip("high:Q", title="95 % interval to (%)", format="+.1f"),
            ],
        )
        line = base.mark_rule(strokeWidth=2).encode(
            x=alt.X(
                "low:Q",
                title="Change in price (%)",
                axis=alt.Axis(tickCount=5, grid=True),
            ),
            x2="high:Q",
        )
        dot = base.mark_point(
            filled=True, size=110, opacity=1, stroke="#ffffff", strokeWidth=2
        ).encode(x="percentage_effect:Q")
        zero = alt.Chart().mark_rule(color="#8a8983").encode(x=alt.datum(0))

        return (zero + line + dot).properties(
            width=230,
            height=270,
            title=alt.TitleParams(title, subtitle=subtitle, anchor="start"),
        )

    dist_chart = _city_chart("dist", "Distance from the centre", "per extra km")
    biz_chart = _city_chart(
        "biz", "Hosts with 5+ listings", "compared with hosts with one listing"
    )
    return biz_chart, dist_chart


@app.cell
def _(biz_chart, dist_chart, mo, models_city):
    ## partially written by AI
    _dist = models_city[models_city["names"] == "dist"]
    _biz = models_city[models_city["names"] == "biz"]
    _falls = (_dist["direction"] == "cheaper").sum()
    _more = _biz[_biz["direction"] == "more expensive"]["city"].tolist()

    section3 = mo.vstack([
        mo.md(
            "## 3 · Do the patterns fit the gentrification debate?\n\n"
            "One model per city, so the city filter has no effect here. The line is the 95 % "
            "interval: if it crosses 0, there is no clear difference."
        ),
        mo.hstack([dist_chart, biz_chart], wrap=True, gap=2, justify="start"),
        mo.md(
            f"- **Central locations:** the price falls with the distance from the centre in "
            f"**{_falls} of {len(_dist)} cities**.\n"
            f"- **Professional hosts:** they charge clearly more in **{len(_more)} of "
            f"{len(_biz)} cities** ({', '.join(_more)})."
        ),
    ])
    return (section3,)


@app.cell
def _(mo):
    ## partially written by AI
    # remembers the open tab, because the tabs are rebuilt when a filter changes
    get_tab, set_tab = mo.state("1 · Prices")
    return get_tab, set_tab


@app.cell
def _(
    get_tab,
    method_view,
    mo,
    residual_view,
    section1,
    section2,
    section3,
    set_tab,
):
    ##partially written by AI
    tabs = mo.ui.tabs(
        {
            "1 · Prices": section1,
            "2 · Explained": section2,
            "3 · Debate": section3,
            "4 · Residuals": residual_view,
            "Method": method_view,
        },
        value=get_tab(),
        on_change=set_tab,
    )
    tabs
    return


if __name__ == "__main__":
    app.run()
